package qwen4_exp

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
	"github.com/ollama/ollama/mlxrunner/model"
)

// expertParts is the number of slot arrays of one MoE layer: codes, scales
// and biases of the fused gate|up bank, then of the down bank.
const expertParts = 6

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
// one contiguous range of stride bytes.
type expertTensor struct {
	name   string
	file   *expertFile
	offset int64
	stride int64
	dtype  mlx.DType
	dims   []int // per-expert shape
}

// expertPiece is one stored tensor's share of a slot part: an expert's bytes
// of t land at byte at of the expert's part. The fused gate|up part holds
// the gate bank at 0 and the up bank at the gate's stride, the layout
// loadSplitGateUp builds by concatenating along the output rows.
type expertPiece struct {
	part int
	at   int64
	t    expertTensor
}

// expertPart is one slot array's per-expert layout.
type expertPart struct {
	stride int64
	dtype  mlx.DType
	dims   []int
}

type expertBankSource struct {
	bits, groupSize int
}

type expertLayerSource struct {
	gateUp, down expertBankSource
	parts        [expertParts]expertPart
	pieces       []expertPiece
}

// bytes is one expert's size in both banks.
func (l expertLayerSource) bytes() int64 {
	var n int64
	for _, p := range l.parts {
		n += p.stride
	}
	return n
}

// expertStore reads single experts of every routed MoE layer from the blob
// files.
type expertStore struct {
	experts int
	layers  []expertLayerSource
	files   []*expertFile
	// names are the blob tensor names the store serves; the loader skips them.
	names []string

	// Readers take on-demand reads (high) before prefetch reads (low), and
	// run at most lowMax prefetch reads at once, so an on-demand read always
	// finds a reader soon. Low reads are the router look-ahead's
	// (expert_prefetch.go).
	qmu        sync.Mutex
	qcond      *sync.Cond
	high       []expertReadJob
	highBuf    []expertReadJob // backing slice reused when high drains
	low        []*expertLowJob
	lowBuf     []*expertLowJob // backing slice reused when low drains
	lowRunning int
	lowMax     int
	closed     bool
	workers    sync.WaitGroup
	closeOnce  sync.Once

	bytesRead atomic.Int64
	reads     atomic.Int64

	// readDelay (tests) is added to every read, to model a slow disk.
	readDelay time.Duration

	// chunkBytes > 0 splits each on-demand read into jobs of about that
	// many bytes that all readers share (OLLAMA_QWEN4_READ_CHUNK_KB), so one
	// missing expert reads at the SSD's queue depth instead of one reader's.
	chunkBytes     int64
	chunkCacheFor  int64
	precompChunks  [][][]expertSegment
}

type expertReadJob struct {
	layer, expert int
	dst           [expertParts][]byte
	done          func(error)
	// chunk is set on one piece of a chunked on-demand read.
	chunk *expertChunk
}

// expertSegment is a byte range of one piece of an expert.
type expertSegment struct {
	piece  int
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

// expertStoreShape is what the store checks the banks against.
type expertStoreShape struct {
	layers, experts, hidden, intermediate int
	// Model quantization defaults, for banks without per-tensor metadata.
	group, bits int
	mode        string
}

// expertBankBases lists the blob names a layer's routed bank may have: the
// mlx-lm export's switch_mlp banks, then the publisher's experts banks.
func expertBankBases(layer int, bank string) []string {
	return []string{
		fmt.Sprintf("model.layers.%d.mlp.switch_mlp.%s.weight", layer, bank),
		fmt.Sprintf("model.language_model.layers.%d.mlp.experts.%s.weight", layer, bank),
	}
}

// openExpertStore opens the routed expert banks of the main layers. blobs
// maps blob tensor names ("X.weight"; its ".scale" and ".bias" companions
// live in the same blob) to files; quant is the per-tensor quantization
// keyed by normalized names. The MTP head's experts are not served here.
func openExpertStore(shape expertStoreShape, blobs map[string]string, quant map[string]*model.TensorQuantInfo, readers int) (*expertStore, error) {
	s := &expertStore{experts: shape.experts, layers: make([]expertLayerSource, shape.layers)}
	opened := map[string]*expertFile{}
	headers := map[string]*safetensors.TensorExtractor{}
	defer func() {
		for _, h := range headers {
			h.Close()
		}
	}()
	tensor := func(name, blobName string) (expertTensor, error) {
		path, ok := blobs[blobName]
		if !ok {
			return expertTensor{}, fmt.Errorf("Qwen expert tensor %q has no blob", name)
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
			return expertTensor{}, fmt.Errorf("Qwen expert tensor %q: %w", name, err)
		}
		var dtype mlx.DType
		if err := dtype.UnmarshalJSON([]byte(`"` + td.Dtype + `"`)); err != nil {
			return expertTensor{}, fmt.Errorf("Qwen expert tensor %q dtype %s: %w", name, td.Dtype, err)
		}
		if len(td.Shape) != 3 || int(td.Shape[0]) != shape.experts {
			return expertTensor{}, fmt.Errorf("Qwen expert tensor %q has shape %v, want [%d, rows, columns]", name, td.Shape, shape.experts)
		}
		f, ok := opened[path]
		if !ok {
			if f, err = openExpertFile(path); err != nil {
				return expertTensor{}, err
			}
			opened[path] = f
			s.files = append(s.files, f)
		}
		return expertTensor{
			name: name, file: f, offset: td.Offset(), stride: td.Size / int64(shape.experts), dtype: dtype,
			dims: []int{int(td.Shape[1]), int(td.Shape[2])},
		}, nil
	}
	type rawBank struct {
		src                   expertBankSource
		codes, scales, biases expertTensor
	}
	// bank opens one affine bank [experts, rows, in] with its companions.
	// Bits and group come from the per-tensor metadata (5-bit cannot be
	// inferred from shapes, and 8-bit g64 / 4-bit g128 are ambiguous) and
	// are then checked against the shapes.
	bank := func(layer int, name string, rows, in int) (rawBank, bool, error) {
		var base string
		for _, b := range expertBankBases(layer, name) {
			if _, ok := blobs[b]; ok {
				base = b
				break
			}
		}
		if base == "" {
			return rawBank{}, false, nil
		}
		group, bits, mode := model.ResolveLinearQuantParams(shape.group, shape.bits, shape.mode, quant, normalizeMLXName(base), nil, nil)
		if mode != "affine" {
			return rawBank{}, true, fmt.Errorf("Qwen expert bank %q uses mode %q; the SSD expert cache reads affine banks only (set %s=resident)", base, mode, envExpertMode)
		}
		codes, err := tensor(base, base)
		if err != nil {
			return rawBank{}, true, err
		}
		scales, err := tensor(base+".scale", base)
		if err != nil {
			return rawBank{}, true, err
		}
		biases, err := tensor(base+".bias", base)
		if err != nil {
			return rawBank{}, true, err
		}
		s.names = append(s.names, base, base+".scale", base+".bias")
		switch {
		case bits <= 0 || group <= 0 || in%group != 0 || in*bits%32 != 0:
			return rawBank{}, true, fmt.Errorf("Qwen expert bank %q: affine %d-bit group %d does not divide %d columns", base, bits, group, in)
		case codes.dtype != mlx.DTypeUint32 || !slices.Equal(codes.dims, []int{rows, in * bits / 32}):
			return rawBank{}, true, fmt.Errorf("Qwen expert bank %q: %v %v, want U32 [%d, %d] for %d-bit", base, codes.dtype, codes.dims, rows, in*bits/32, bits)
		case !slices.Equal(scales.dims, []int{rows, in / group}) || !slices.Equal(biases.dims, scales.dims) || scales.dtype != biases.dtype:
			return rawBank{}, true, fmt.Errorf("Qwen expert bank %q scales %v %v and biases %v %v, want [%d, %d] for group %d", base, scales.dtype, scales.dims, biases.dtype, biases.dims, rows, in/group, group)
		}
		return rawBank{src: expertBankSource{bits: bits, groupSize: group}, codes: codes, scales: scales, biases: biases}, true, nil
	}
	fail := func(err error) (*expertStore, error) {
		s.Close()
		return nil, err
	}
	for i := range shape.layers {
		l := &s.layers[i]
		add := func(part int, at int64, t expertTensor) {
			l.pieces = append(l.pieces, expertPiece{part: part, at: at, t: t})
		}
		fused, ok, err := bank(i, "gate_up_proj", 2*shape.intermediate, shape.hidden)
		if err != nil {
			return fail(err)
		}
		if ok {
			l.gateUp = fused.src
			for p, t := range []expertTensor{fused.codes, fused.scales, fused.biases} {
				add(p, 0, t)
				l.parts[p] = expertPart{stride: t.stride, dtype: t.dtype, dims: t.dims}
			}
		} else {
			gate, ok, err := bank(i, "gate_proj", shape.intermediate, shape.hidden)
			if err == nil && !ok {
				err = fmt.Errorf("Qwen layer %d has no routed gate/up expert bank", i)
			}
			if err != nil {
				return fail(err)
			}
			up, ok, err := bank(i, "up_proj", shape.intermediate, shape.hidden)
			if err == nil && !ok {
				err = fmt.Errorf("Qwen layer %d has a gate bank but no up bank", i)
			}
			if err != nil {
				return fail(err)
			}
			if gate.src != up.src || gate.scales.dtype != up.scales.dtype {
				return fail(fmt.Errorf("Qwen layer %d: gate and up banks use different quantization", i))
			}
			l.gateUp = gate.src
			for p, pair := range [][2]expertTensor{{gate.codes, up.codes}, {gate.scales, up.scales}, {gate.biases, up.biases}} {
				g, u := pair[0], pair[1]
				add(p, 0, g)
				add(p, g.stride, u)
				l.parts[p] = expertPart{stride: g.stride + u.stride, dtype: g.dtype, dims: []int{2 * g.dims[0], g.dims[1]}}
			}
		}
		down, ok, err := bank(i, "down_proj", shape.hidden, shape.intermediate)
		if err == nil && !ok {
			err = fmt.Errorf("Qwen layer %d has no routed down expert bank", i)
		}
		if err != nil {
			return fail(err)
		}
		l.down = down.src
		for p, t := range []expertTensor{down.codes, down.scales, down.biases} {
			add(3+p, 0, t)
			l.parts[3+p] = expertPart{stride: t.stride, dtype: t.dtype, dims: t.dims}
		}
	}
	s.startReaders(readers)
	return s, nil
}

func (s *expertStore) startReaders(readers int) {
	readers = max(1, readers)
	s.qcond = sync.NewCond(&s.qmu)
	if readers >= 8 {
		s.lowMax = min(12, readers-2)
	} else {
		s.lowMax = max(1, min(3, readers-1))
	}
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
			if len(s.high) == 0 {
				s.high = s.highBuf[:0]
			}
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
		if len(s.low) == 0 {
			s.low = s.lowBuf[:0]
		}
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

// pieceDst is the destination of one piece of an expert.
func pieceDst(p expertPiece, dst [expertParts][]byte) []byte {
	return dst[p.part][p.at : p.at+p.t.stride]
}

// read fills the six parts of one expert.
func (s *expertStore) read(layer, expert int, dst [expertParts][]byte) error {
	if s.readDelay > 0 {
		time.Sleep(s.readDelay)
	}
	l := s.layers[layer]
	for i, part := range l.parts {
		if int64(len(dst[i])) != part.stride {
			return fmt.Errorf("expert read buffer part %d has %d bytes, want %d", i, len(dst[i]), part.stride)
		}
	}
	for _, p := range l.pieces {
		if _, err := p.t.file.f.ReadAt(pieceDst(p, dst), p.t.offset+int64(expert)*p.t.stride); err != nil {
			return fmt.Errorf("read layer %d expert %d from %s: %w", layer, expert, p.t.file.path, err)
		}
	}
	s.bytesRead.Add(l.bytes())
	s.reads.Add(1)
	return nil
}

var errStoreClosed = errors.New("Qwen expert store is closed")

// submit queues an on-demand read; done runs on a reader goroutine.
func (s *expertStore) submit(layer, expert int, dst [expertParts][]byte, done func(error)) {
	s.qmu.Lock()
	if s.closed {
		s.qmu.Unlock()
		done(errStoreClosed)
		return
	}
	var chunks [][]expertSegment
	if s.chunkBytes > 0 {
		if s.chunkCacheFor != s.chunkBytes || len(s.precompChunks) != len(s.layers) {
			s.precompChunks = make([][][]expertSegment, len(s.layers))
			for l := range s.layers {
				s.precompChunks[l] = s.chunks(l)
			}
			s.chunkCacheFor = s.chunkBytes
		}
		chunks = s.precompChunks[layer]
	}
	if len(chunks) < 2 {
		s.high = append(s.high, expertReadJob{layer: layer, expert: expert, dst: dst, done: done})
		if cap(s.high) > cap(s.highBuf) {
			s.highBuf = s.high[:0]
		}
		s.qmu.Unlock()
		s.qcond.Signal()
		return
	}
	g := &expertChunkGroup{done: done}
	g.left.Store(int32(len(chunks)))
	for _, segs := range chunks {
		s.high = append(s.high, expertReadJob{layer: layer, expert: expert, dst: dst, chunk: &expertChunk{segments: segs, group: g}})
	}
	if cap(s.high) > cap(s.highBuf) {
		s.highBuf = s.high[:0]
	}
	s.qmu.Unlock()
	s.qcond.Broadcast()
}

// chunks splits one expert of layer into jobs of about chunkBytes: large
// pieces in parts, small pieces packed together.
func (s *expertStore) chunks(layer int) [][]expertSegment {
	var out [][]expertSegment
	var cur []expertSegment
	var size int64
	for i, p := range s.layers[layer].pieces {
		for off := int64(0); off < p.t.stride; {
			n := min(p.t.stride-off, s.chunkBytes-size)
			cur = append(cur, expertSegment{piece: i, off: off, n: n})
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
	pieces := s.layers[job.layer].pieces
	var err error
	for _, seg := range c.segments {
		p := pieces[seg.piece]
		dst := pieceDst(p, job.dst)[seg.off : seg.off+seg.n]
		if _, e := p.t.file.f.ReadAt(dst, p.t.offset+int64(job.expert)*p.t.stride+seg.off); e != nil {
			err = fmt.Errorf("read layer %d expert %d from %s: %w", job.layer, job.expert, p.t.file.path, e)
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
	if g.err == nil {
		s.bytesRead.Add(s.layers[job.layer].bytes())
		s.reads.Add(1)
	}
	g.done(g.err)
}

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
	if cap(s.low) > cap(s.lowBuf) {
		s.lowBuf = s.low[:0]
	}
	s.qmu.Unlock()
	s.qcond.Signal()
}

// removeLow takes a queued prefetch read out of the queue (a no-op when a
// reader took it already; its start then reports the cancellation).
func (s *expertStore) removeLow(job *expertLowJob) {
	s.qmu.Lock()
	if i := slices.Index(s.low, job); i >= 0 {
		s.low = slices.Delete(s.low, i, i+1)
	}
	s.qmu.Unlock()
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
	for i, p := range s.layers[layer].parts {
		parts[i] = buf[at : at+p.stride : at+p.stride]
		at += p.stride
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
