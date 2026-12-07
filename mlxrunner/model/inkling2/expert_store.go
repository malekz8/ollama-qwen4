package inkling2

import (
	"errors"
	"fmt"
	"os"
	"slices"
	"sync"
	"sync/atomic"
	"time"

	"github.com/ollama/ollama/fs/safetensors"
	"github.com/ollama/ollama/mlx"
)

// expertParts is the number of byte ranges of one expert: codes, scales and
// biases (affine) or global scale (NVFP4) of the gate/up bank, then of the
// down bank, then the expert-covering LoRA adapter's narrow and wide slices
// (lora_experts.go; zero bytes without such an adapter). The LoRA parts are
// read from the adapter's sidecar with the expert, so an expert's slot always
// holds its LoRA slice too.
const expertParts = 8

// expertBaseParts are the parts of the expert's own weights.
const expertBaseParts = 6

// expertFile is a blob opened once for positional reads. On macOS the file
// is opened with F_NOCACHE so expert reads leave no second copy in the file
// cache.
type expertFile struct {
	path string
	f    *os.File
}

func openExpertFile(path string) (*expertFile, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	if err := disableFileCache(f); err != nil {
		f.Close()
		return nil, fmt.Errorf("disable file cache for %s: %w", path, err)
	}
	return &expertFile{path: path, f: f}, nil
}

// expertTensor is one stored bank tensor, expert axis first, so one expert is
// one contiguous range of stride bytes. A zero stride is an absent part.
type expertTensor struct {
	file   *expertFile
	offset int64
	stride int64
	// step is the file distance between experts when it is not stride (a
	// part of a larger per-expert record).
	step  int64
	dtype mlx.DType
	dims  []int // per-expert shape ([] for a per-expert scalar)
}

// at is the file offset of an expert's bytes.
func (t expertTensor) at(expert int) int64 {
	step := t.step
	if step == 0 {
		step = t.stride
	}
	return t.offset + int64(expert)*step
}

func (t expertTensor) read(expert int, dst []byte) error {
	if int64(len(dst)) != t.stride {
		return fmt.Errorf("expert read buffer has %d bytes, want %d", len(dst), t.stride)
	}
	if t.stride == 0 {
		return nil
	}
	_, err := t.file.f.ReadAt(dst, t.at(expert))
	return err
}

type expertBankSource struct {
	// biases holds the per-expert global scale of an NVFP4 bank.
	codes, scales, biases expertTensor
	bits, groupSize       int
	nvfp4                 bool
}

func (b expertBankSource) tensors() [3]expertTensor {
	return [3]expertTensor{b.codes, b.scales, b.biases}
}

type expertLayerSource struct {
	gateUp, down expertBankSource
	// loraNarrow and loraWide are the expert LoRA slices (absent: zero stride).
	loraNarrow, loraWide expertTensor
}

func (l expertLayerSource) tensors() [expertParts]expertTensor {
	g, d := l.gateUp.tensors(), l.down.tensors()
	return [expertParts]expertTensor{g[0], g[1], g[2], d[0], d[1], d[2], l.loraNarrow, l.loraWide}
}

// loraBytes is the part of bytes that belongs to the expert LoRA slices.
func (l expertLayerSource) loraBytes() int64 {
	return l.loraNarrow.stride + l.loraWide.stride
}

// bytes is one expert's size in both banks.
func (l expertLayerSource) bytes() int64 {
	var n int64
	for _, t := range l.tensors() {
		n += t.stride
	}
	return n
}

// expertStore reads single experts of every MoE layer from the blob files.
type expertStore struct {
	experts int
	layers  []expertLayerSource
	files   []*expertFile
	names   []string

	// Readers take on-demand reads (high) before prefetch reads (low), and
	// run at most lowMax prefetch reads at once, so an on-demand read always
	// finds a reader soon.
	qmu        sync.Mutex
	qcond      *sync.Cond
	high       []expertReadJob
	low        []*expertLowJob
	lowRunning int
	lowMax     int
	closed     bool
	workers    sync.WaitGroup
	closeOnce  sync.Once

	bytesRead atomic.Int64
	reads     atomic.Int64

	// readDelay (tests) is added to every read, to model a slow disk.
	readDelay time.Duration
	// active (tests) counts reads of each (layer, expert) in progress;
	// duplicates counts reads that started while another read of the same
	// expert was running.
	trackActive bool
	activeMu    sync.Mutex
	active      map[[2]int]int
	duplicates  int

	// chunkBytes > 0 splits each on-demand read into jobs of about that
	// many bytes that all readers share (OLLAMA_INKLING_READ_CHUNK_KB), so
	// one missing expert reads at the SSD's queue depth instead of one
	// reader's. Prefetch reads stay whole.
	chunkBytes int64
}

type expertReadJob struct {
	layer, expert int
	dst           [expertParts][]byte
	done          func(error)
	// chunk is set on one piece of a chunked on-demand read.
	chunk *expertChunk
}

// expertSegment is a byte range of one part of an expert.
type expertSegment struct {
	part   int
	off, n int64
}

// expertChunk is one job of a chunked read: a few segments, read in order.
type expertChunk struct {
	segments []expertSegment
	group    *expertChunkGroup
}

// expertChunkGroup completes a chunked read when its last job finishes.
type expertChunkGroup struct {
	left atomic.Int32
	mu   sync.Mutex
	err  error
	done func(error)
}

// expertLowJob is a prefetch read. start runs on the reader right before
// the read and returns false when the job was cancelled or taken over
// meanwhile; then the read is skipped and done is not called.
type expertLowJob struct {
	expertReadJob
	start func() bool
}

func expertBankName(layer int, bank string) string {
	return fmt.Sprintf("%slayers.%d.mlp.experts.%s.weight", oqPrefix, layer, bank)
}

// openExpertStore opens the expert banks of every layer. blobs maps tensor
// names (as stored in the blobs: "X.weight", "X.weight.scale",
// "X.weight.bias") to the file that holds them; companions may live in the
// weight's blob.
func openExpertStore(c textConfig, blobs map[string]string, readers int) (*expertStore, error) {
	s := &expertStore{experts: c.Experts, layers: make([]expertLayerSource, c.NumLayers)}
	opened := map[string]*expertFile{}
	headers := map[string]*safetensors.TensorExtractor{}
	defer func() {
		for _, h := range headers {
			h.Close()
		}
	}()
	tensor := func(name string, fallback string) (expertTensor, error) {
		path, ok := blobs[name]
		if !ok {
			path, ok = blobs[fallback]
		}
		if !ok {
			return expertTensor{}, fmt.Errorf("Inkling2 expert tensor %q has no blob", name)
		}
		h, ok := headers[path]
		if !ok {
			var err error
			if h, err = safetensors.OpenForExtraction(path); err != nil {
				return expertTensor{}, fmt.Errorf("open %s: %w", path, err)
			}
			headers[path] = h
		}
		td, err := h.GetTensor(name)
		if err != nil {
			return expertTensor{}, fmt.Errorf("Inkling2 expert tensor %q: %w", name, err)
		}
		var dtype mlx.DType
		if err := dtype.UnmarshalJSON([]byte(`"` + td.Dtype + `"`)); err != nil {
			return expertTensor{}, fmt.Errorf("Inkling2 expert tensor %q dtype %s: %w", name, td.Dtype, err)
		}
		// Banks are [experts, rows, columns]; NVFP4 global scales are [experts].
		if (len(td.Shape) != 3 && len(td.Shape) != 1) || int(td.Shape[0]) != c.Experts {
			return expertTensor{}, fmt.Errorf("Inkling2 expert tensor %q has shape %v, want %d experts first", name, td.Shape, c.Experts)
		}
		f, ok := opened[path]
		if !ok {
			if f, err = openExpertFile(path); err != nil {
				return expertTensor{}, err
			}
			opened[path] = f
			s.files = append(s.files, f)
		}
		dims := []int{}
		for _, d := range td.Shape[1:] {
			dims = append(dims, int(d))
		}
		return expertTensor{
			file: f, offset: td.Offset(), stride: td.Size / int64(c.Experts), dtype: dtype, dims: dims,
		}, nil
	}
	// nvfp4Bank checks an oQ NVFP4 bank: U32 words of eight E2M1 codes, a U8
	// (E4M3) scale per 16 input columns and an FP32 global scale per expert.
	nvfp4Bank := func(base string, codes, scales expertTensor, globalName string, rows, in int) (expertBankSource, error) {
		global, err := tensor(globalName, globalName)
		if err != nil {
			return expertBankSource{}, err
		}
		s.names = append(s.names, base, base+".scale", globalName)
		switch {
		case in%16 != 0 || !slices.Equal(codes.dims, []int{rows, in / 8}) || codes.dtype != mlx.DTypeUint32:
			return expertBankSource{}, fmt.Errorf("Inkling2 NVFP4 expert bank %q: %v %v, want U32 [%d, %d]", base, codes.dtype, codes.dims, rows, in/8)
		case !slices.Equal(scales.dims, []int{rows, in / 16}) || scales.dtype != mlx.DTypeUint8:
			return expertBankSource{}, fmt.Errorf("Inkling2 NVFP4 expert bank %q scales %v %v, want U8 [%d, %d]", base, scales.dtype, scales.dims, rows, in/16)
		case len(global.dims) != 0 || global.dtype != mlx.DTypeFloat32:
			return expertBankSource{}, fmt.Errorf("Inkling2 NVFP4 expert bank %q global scale %v %v, want F32 per expert", base, global.dtype, global.dims)
		}
		return expertBankSource{codes: codes, scales: scales, biases: global, bits: 4, groupSize: 16, nvfp4: true}, nil
	}
	bank := func(layer int, name string, rows, in int) (expertBankSource, error) {
		base := expertBankName(layer, name)
		codes, err := tensor(base, base)
		if err != nil {
			return expertBankSource{}, err
		}
		scales, err := tensor(base+".scale", base)
		if err != nil {
			return expertBankSource{}, err
		}
		if global := oqGlobalScaleName(base); blobs[global] != "" {
			return nvfp4Bank(base, codes, scales, global, rows, in)
		}
		biases, err := tensor(base+".bias", base)
		if err != nil {
			return expertBankSource{}, err
		}
		s.names = append(s.names, base, base+".scale", base+".bias")
		if len(codes.dims) != 2 || len(scales.dims) != 2 || len(biases.dims) != 2 {
			return expertBankSource{}, fmt.Errorf("Inkling2 expert bank %q parts are not [experts, rows, columns]", base)
		}
		groups := scales.dims[1]
		switch {
		case codes.dtype != mlx.DTypeUint32 || codes.dims[0] != rows || codes.dims[1]*32%in != 0:
			return expertBankSource{}, fmt.Errorf("Inkling2 expert bank %q: %v %v, want U32 [%d, packed %d columns]", base, codes.dtype, codes.dims, rows, in)
		case !slices.Equal(scales.dims, biases.dims) || scales.dims[0] != rows || groups <= 0 || in%groups != 0 || scales.dtype != biases.dtype:
			return expertBankSource{}, fmt.Errorf("Inkling2 expert bank %q scales %v %v and biases %v %v do not match", base, scales.dtype, scales.dims, biases.dtype, biases.dims)
		}
		src := expertBankSource{codes: codes, scales: scales, biases: biases, bits: codes.dims[1] * 32 / in, groupSize: in / groups}
		if !slices.Contains(oqAffineBits, src.bits) || !slices.Contains([]int{32, 64, 128}, src.groupSize) {
			return expertBankSource{}, fmt.Errorf("Inkling2 expert bank %q has unsupported affine %d-bit group size %d", base, src.bits, src.groupSize)
		}
		return src, nil
	}
	for i := range c.NumLayers {
		gateUp, err := bank(i, "w13", 2*c.ExpertWidth, c.HiddenSize)
		if err != nil {
			s.Close()
			return nil, err
		}
		down, err := bank(i, "w2", c.HiddenSize, c.ExpertWidth)
		if err != nil {
			s.Close()
			return nil, err
		}
		s.layers[i] = expertLayerSource{gateUp: gateUp, down: down}
	}
	s.startReaders(readers)
	return s, nil
}

func (s *expertStore) startReaders(readers int) {
	readers = max(1, readers)
	s.qcond = sync.NewCond(&s.qmu)
	// At most three prefetch reads at once (four readers: as before); more
	// readers serve chunked on-demand reads.
	s.lowMax = max(1, min(3, readers-1))
	for range readers {
		s.workers.Add(1)
		go s.worker()
	}
}

func (s *expertStore) worker() {
	defer s.workers.Done()
	for {
		s.qmu.Lock()
		for !s.closed && len(s.high) == 0 && (len(s.low) == 0 || s.lowRunning >= s.lowMax) {
			s.qcond.Wait()
		}
		if len(s.high) != 0 {
			job := s.high[0]
			s.high[0] = expertReadJob{}
			s.high = s.high[1:]
			s.qmu.Unlock()
			if job.chunk != nil {
				s.readChunk(job)
				continue
			}
			job.done(s.read(job.layer, job.expert, job.dst))
			continue
		}
		if s.closed {
			s.qmu.Unlock()
			return
		}
		job := s.low[0]
		s.low[0] = nil
		s.low = s.low[1:]
		s.lowRunning++
		s.qmu.Unlock()
		if job.start() {
			job.done(s.read(job.layer, job.expert, job.dst))
		}
		s.qmu.Lock()
		s.lowRunning--
		s.qmu.Unlock()
		s.qcond.Signal()
	}
}

// read fills the six parts of one expert.
func (s *expertStore) read(layer, expert int, dst [expertParts][]byte) error {
	if s.trackActive {
		key := [2]int{layer, expert}
		s.activeMu.Lock()
		if s.active == nil {
			s.active = map[[2]int]int{}
		}
		if s.active[key] > 0 {
			s.duplicates++
		}
		s.active[key]++
		s.activeMu.Unlock()
		defer func() {
			s.activeMu.Lock()
			s.active[key]--
			s.activeMu.Unlock()
		}()
	}
	if s.readDelay > 0 {
		time.Sleep(s.readDelay)
	}
	var n int64
	for i, t := range s.layers[layer].tensors() {
		if err := t.read(expert, dst[i]); err != nil {
			return fmt.Errorf("read layer %d expert %d from %s: %w", layer, expert, t.file.path, err)
		}
		n += t.stride
	}
	s.bytesRead.Add(n)
	s.reads.Add(1)
	return nil
}

// submit queues an on-demand read; done runs on a reader goroutine.
func (s *expertStore) submit(layer, expert int, dst [expertParts][]byte, done func(error)) {
	var chunks [][]expertSegment
	if s.chunkBytes > 0 {
		chunks = s.chunks(layer)
	}
	s.qmu.Lock()
	if s.closed {
		s.qmu.Unlock()
		done(errStoreClosed)
		return
	}
	if len(chunks) < 2 {
		s.high = append(s.high, expertReadJob{layer: layer, expert: expert, dst: dst, done: done})
		s.qmu.Unlock()
		s.qcond.Signal()
		return
	}
	g := &expertChunkGroup{done: done}
	g.left.Store(int32(len(chunks)))
	if s.trackActive {
		s.track(layer, expert, 1)
	}
	for _, segs := range chunks {
		s.high = append(s.high, expertReadJob{layer: layer, expert: expert, dst: dst, chunk: &expertChunk{segments: segs, group: g}})
	}
	s.qmu.Unlock()
	s.qcond.Broadcast()
}

// chunks splits one expert of layer into jobs of about chunkBytes: large
// parts in pieces, small parts packed together.
func (s *expertStore) chunks(layer int) [][]expertSegment {
	var out [][]expertSegment
	var cur []expertSegment
	var size int64
	for i, t := range s.layers[layer].tensors() {
		for off := int64(0); off < t.stride; {
			n := min(t.stride-off, s.chunkBytes-size)
			cur = append(cur, expertSegment{part: i, off: off, n: n})
			size += n
			off += n
			if size >= s.chunkBytes {
				out = append(out, cur)
				cur, size = nil, 0
			}
		}
	}
	if len(cur) != 0 {
		out = append(out, cur)
	}
	return out
}

// readChunk reads one job of a chunked read; the last job of its group
// counts the expert and calls done.
func (s *expertStore) readChunk(job expertReadJob) {
	c := job.chunk
	if s.readDelay > 0 {
		time.Sleep(s.readDelay)
	}
	tensors := s.layers[job.layer].tensors()
	var err error
	for _, seg := range c.segments {
		t := tensors[seg.part]
		dst := job.dst[seg.part][seg.off : seg.off+seg.n]
		if _, e := t.file.f.ReadAt(dst, t.at(job.expert)+seg.off); e != nil {
			err = fmt.Errorf("read layer %d expert %d from %s: %w", job.layer, job.expert, t.file.path, e)
			break
		}
	}
	g := c.group
	if err != nil {
		g.mu.Lock()
		g.err = errors.Join(g.err, err)
		g.mu.Unlock()
	}
	if g.left.Add(-1) != 0 {
		return
	}
	if s.trackActive {
		s.track(job.layer, job.expert, -1)
	}
	if g.err == nil {
		s.bytesRead.Add(s.layers[job.layer].bytes())
		s.reads.Add(1)
	}
	g.done(g.err)
}

// track counts reads of one expert in progress (tests).
func (s *expertStore) track(layer, expert, d int) {
	key := [2]int{layer, expert}
	s.activeMu.Lock()
	defer s.activeMu.Unlock()
	if s.active == nil {
		s.active = map[[2]int]int{}
	}
	if d > 0 && s.active[key] > 0 {
		s.duplicates++
	}
	s.active[key] += d
}

var errStoreClosed = errors.New("Inkling2 expert store is closed")

// submitLow queues a prefetch read behind every on-demand read.
func (s *expertStore) submitLow(job *expertLowJob) {
	s.qmu.Lock()
	if s.closed {
		s.qmu.Unlock()
		if job.start() {
			job.done(errStoreClosed)
		}
		return
	}
	s.low = append(s.low, job)
	s.qmu.Unlock()
	s.qcond.Signal()
}

// removeLow drops a queued prefetch read; it reports whether the job was
// still queued (a reader may have taken it meanwhile).
func (s *expertStore) removeLow(job *expertLowJob) bool {
	s.qmu.Lock()
	defer s.qmu.Unlock()
	for i, j := range s.low {
		if j == job {
			s.low = slices.Delete(s.low, i, i+1)
			return true
		}
	}
	return false
}

// readAll reads experts in parallel and waits for all of them.
func (s *expertStore) readAll(layer int, experts []int, dsts [][expertParts][]byte) error {
	var wg sync.WaitGroup
	errs := make([]error, len(experts))
	for i, e := range experts {
		wg.Add(1)
		s.submit(layer, e, dsts[i], func(err error) {
			errs[i] = err
			wg.Done()
		})
	}
	wg.Wait()
	return errors.Join(errs...)
}

// split cuts buf into the six parts of one expert of a layer.
func (s *expertStore) split(layer int, buf []byte) (parts [expertParts][]byte) {
	var at int64
	for i, t := range s.layers[layer].tensors() {
		parts[i] = buf[at : at+t.stride : at+t.stride]
		at += t.stride
	}
	return parts
}

// Close finishes the queued on-demand reads, drops the queued prefetch
// reads and closes the files.
func (s *expertStore) Close() {
	s.closeOnce.Do(func() {
		if s.qcond != nil {
			s.qmu.Lock()
			s.closed = true
			low := s.low
			s.low = nil
			s.qmu.Unlock()
			s.qcond.Broadcast()
			for _, job := range low {
				if job.start() {
					job.done(errStoreClosed)
				}
			}
			s.workers.Wait()
		}
		for _, f := range s.files {
			f.f.Close()
		}
	})
}
