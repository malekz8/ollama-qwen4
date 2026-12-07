package inkling2

import (
	"bufio"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"math"
	"os"
	"path/filepath"
	"slices"
	"time"
)

// The expert LoRA sidecar is the per-expert factors of an expert adapter in
// BF16, laid out for one read per installed expert:
//
//	"INKLORA1" | u64 header length | JSON header | zero padding to DataOffset (4 KiB aligned)
//	for each covered layer (header Layers order), for each expert:
//	    record = narrow units (rank × width each) | wide units (rank × hidden each)
//
// Units follow expertLoRALayout: A factors as PEFT stores them (rank × in), B
// factors transposed (rank × out) with the scale alpha/r folded in, each
// rounded to BF16 (round to nearest even, as MLX casts). The file sits next to
// the adapter as .inkling-expert-lora-<key>.bf16; the key covers the
// safetensors size, mtime and header, the scale and the w1/w3 mapping, so a
// changed adapter or setting builds a new sidecar (written to a temporary
// name, streamed a few experts at a time, then renamed; older sidecars of the
// adapter are removed).

const (
	loraSidecarMagic   = "INKLORA1"
	loraSidecarVersion = 1
	loraSidecarAlign   = 4096
	// loraSidecarChunk is the experts read per factor at once while building.
	loraSidecarChunk = 16
)

type loraSidecarHeader struct {
	Version     int      `json:"version"`
	Key         string   `json:"key"`
	Rank        int      `json:"rank"`
	Hidden      int      `json:"hidden"`
	Width       int      `json:"width"`
	Experts     int      `json:"experts"`
	Scale       float32  `json:"scale"`
	SwapW1W3    bool     `json:"swap_w1_w3"`
	Layers      []int    `json:"layers"`
	Narrow      []string `json:"narrow"`
	Wide        []string `json:"wide"`
	RecordBytes int64    `json:"record_bytes"`
	DataOffset  int64    `json:"data_offset"`
}

type loraSidecar struct {
	path   string
	header loraSidecarHeader
}

func (sc *loraSidecar) layout() *expertLoRALayout {
	h := sc.header
	var pe [loraFactors]bool
	for _, n := range append(slices.Clone(h.Narrow), h.Wide...) {
		pe[slices.Index(loraFactorNames[:], n)] = true
	}
	return newExpertLoRALayout(h.Rank, h.Hidden, h.Width, h.Experts, pe)
}

// size is the sidecar's file size.
func (h loraSidecarHeader) size() int64 {
	return h.DataOffset + int64(len(h.Layers))*int64(h.Experts)*h.RecordBytes
}

// loraSidecarKey identifies the plan's source and settings.
func loraSidecarKey(p *expertLoRAPlan) (string, error) {
	st, err := os.Stat(p.stPath)
	if err != nil {
		return "", err
	}
	f, err := os.Open(p.stPath)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	fmt.Fprintf(h, "v%d size %d mtime %d scale %g swap %v rank %d\n", loraSidecarVersion, st.Size(), st.ModTime().UnixNano(), p.scale, p.swap, p.layout.rank)
	if _, err := io.CopyN(h, f, p.stStart); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil))[:16], nil
}

func (p *expertLoRAPlan) sidecarHeader(key string) loraSidecarHeader {
	lay := p.layout
	names := func(set []int) []string {
		out := make([]string, len(set))
		for i, f := range set {
			out[i] = loraFactorNames[f]
		}
		return out
	}
	h := loraSidecarHeader{
		Version: loraSidecarVersion, Key: key, Rank: lay.rank, Hidden: lay.hidden, Width: lay.width, Experts: lay.experts,
		Scale: p.scale, SwapW1W3: p.swap, Layers: slices.Clone(p.layers), Narrow: names(lay.narrow), Wide: names(lay.wide),
		RecordBytes: lay.recordBytes(),
	}
	return h
}

// encode returns the file's head: magic, header and padding up to DataOffset
// (which it sets).
func (h *loraSidecarHeader) encode() ([]byte, error) {
	h.DataOffset = 0
	for {
		raw, err := json.Marshal(h)
		if err != nil {
			return nil, err
		}
		head := append([]byte(loraSidecarMagic), binary.LittleEndian.AppendUint64(nil, uint64(len(raw)))...)
		head = append(head, raw...)
		need := (int64(len(head)) + loraSidecarAlign - 1) / loraSidecarAlign * loraSidecarAlign
		if h.DataOffset == need {
			return append(head, make([]byte, need-int64(len(head)))...), nil
		}
		h.DataOffset = need
	}
}

func readLoRASidecarHeader(path string) (loraSidecarHeader, error) {
	var h loraSidecarHeader
	f, err := os.Open(path)
	if err != nil {
		return h, err
	}
	defer f.Close()
	var pre [16]byte
	if _, err := io.ReadFull(f, pre[:]); err != nil {
		return h, err
	}
	if string(pre[:8]) != loraSidecarMagic {
		return h, fmt.Errorf("%s is not an expert LoRA sidecar", path)
	}
	n := binary.LittleEndian.Uint64(pre[8:])
	if n > 1<<20 {
		return h, fmt.Errorf("%s: header of %d bytes", path, n)
	}
	raw := make([]byte, n)
	if _, err := io.ReadFull(f, raw); err != nil {
		return h, err
	}
	if err := json.Unmarshal(raw, &h); err != nil {
		return h, fmt.Errorf("%s: %w", path, err)
	}
	return h, nil
}

// ensureLoRASidecar returns the plan's sidecar, building it when it is
// missing or stale.
func ensureLoRASidecar(p *expertLoRAPlan) (*loraSidecar, error) {
	key, err := loraSidecarKey(p)
	if err != nil {
		return nil, err
	}
	dir := filepath.Dir(p.stPath)
	path := filepath.Join(dir, loraExpertSidecarPfx+key+".bf16")
	want := p.sidecarHeader(key)
	if _, err := want.encode(); err != nil {
		return nil, err
	}
	if h, err := readLoRASidecarHeader(path); err == nil {
		if st, err2 := os.Stat(path); err2 == nil && st.Size() == h.size() && sidecarHeadersMatch(h, want) {
			return &loraSidecar{path: path, header: h}, nil
		}
		slog.Warn("Inkling2 expert LoRA sidecar does not match its adapter; rebuilding", "path", path)
	}
	h, err := buildLoRASidecar(p, path, want)
	if err != nil {
		return nil, err
	}
	// Older sidecars of this adapter are stale now.
	if old, _ := filepath.Glob(filepath.Join(dir, loraExpertSidecarPfx+"*.bf16")); len(old) > 0 {
		for _, o := range old {
			if o != path {
				os.Remove(o)
			}
		}
	}
	return &loraSidecar{path: path, header: h}, nil
}

func sidecarHeadersMatch(a, b loraSidecarHeader) bool {
	return a.Version == b.Version && a.Key == b.Key && a.Rank == b.Rank && a.Hidden == b.Hidden && a.Width == b.Width &&
		a.Experts == b.Experts && a.Scale == b.Scale && a.SwapW1W3 == b.SwapW1W3 && slices.Equal(a.Layers, b.Layers) &&
		slices.Equal(a.Narrow, b.Narrow) && slices.Equal(a.Wide, b.Wide) && a.RecordBytes == b.RecordBytes && a.DataOffset == b.DataOffset
}

// buildLoRASidecar streams the plan's per-expert factors into path.
func buildLoRASidecar(p *expertLoRAPlan, path string, h loraSidecarHeader) (loraSidecarHeader, error) {
	start := time.Now()
	head, err := h.encode()
	if err != nil {
		return h, err
	}
	src, err := os.Open(p.stPath)
	if err != nil {
		return h, err
	}
	defer src.Close()
	// The source is read once; keep it out of the file cache.
	_ = disableFileCache(src)
	tmp := fmt.Sprintf("%s.tmp-%d", path, os.Getpid())
	out, err := os.OpenFile(tmp, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, 0o644)
	if err != nil {
		return h, err
	}
	ok := false
	defer func() {
		if !ok {
			out.Close()
			os.Remove(tmp)
		}
	}()
	_ = disableFileCache(out)
	w := bufio.NewWriterSize(out, 4<<20)
	if _, err := w.Write(head); err != nil {
		return h, err
	}
	lay := p.layout
	order := append(slices.Clone(lay.narrow), lay.wide...)
	units := make([][]float32, len(order))
	rec := make([]byte, 0, lay.recordBytes())
	for _, layer := range p.layers {
		for e0 := 0; e0 < lay.experts; e0 += loraSidecarChunk {
			n := min(loraSidecarChunk, lay.experts-e0)
			for i, f := range order {
				size := lay.rank * lay.cols(f)
				if cap(units[i]) < n*size {
					units[i] = make([]float32, n*size)
				}
				units[i] = units[i][:n*size]
				if err := readLoRAUnits(src, p.stStart, p.factors[layer][f], f, e0, n, lay, p.scale, units[i]); err != nil {
					return h, fmt.Errorf("layer %d %s: %w", layer, loraFactorNames[f], err)
				}
			}
			for e := range n {
				rec = rec[:0]
				for i, f := range order {
					size := lay.rank * lay.cols(f)
					for _, v := range units[i][e*size : (e+1)*size] {
						rec = binary.LittleEndian.AppendUint16(rec, floatToBF16(v))
					}
				}
				if _, err := w.Write(rec); err != nil {
					return h, err
				}
			}
		}
	}
	if err := w.Flush(); err != nil {
		return h, err
	}
	if err := out.Sync(); err != nil {
		return h, err
	}
	if err := out.Close(); err != nil {
		return h, err
	}
	if err := os.Rename(tmp, path); err != nil {
		return h, err
	}
	ok = true
	slog.Info("Inkling2 built the expert LoRA sidecar", "path", path, "mb", float64(h.size())/1e6, "seconds", time.Since(start).Seconds())
	return h, nil
}

// readLoRAUnits reads factor f of experts e0..e0+n (expert 0's slice for a
// shared factor) as rank × cols units into dst: A factors as stored, B
// factors transposed and scaled.
func readLoRAUnits(f *os.File, start int64, e safetensorsEntry, factor, e0, n int, lay *expertLoRALayout, scale float32, dst []float32) error {
	size := map[string]int{"F32": 4, "F16": 2, "BF16": 2}[e.DType]
	rows, cols := e.Shape[1], e.Shape[2]
	per := rows * cols
	if e.Shape[0] == 1 {
		e0, n = 0, 1
	}
	if len(dst) < n*per {
		return fmt.Errorf("unit buffer of %d values for %d", len(dst), n*per)
	}
	if e.Offsets[1]-e.Offsets[0] != int64(e.Shape[0]*per*size) {
		return fmt.Errorf("byte range does not match shape %v", e.Shape)
	}
	buf := make([]byte, n*per*size)
	if _, err := f.ReadAt(buf, start+e.Offsets[0]+int64(e0*per*size)); err != nil {
		return err
	}
	value := func(i int) float32 {
		switch e.DType {
		case "F32":
			return math.Float32frombits(binary.LittleEndian.Uint32(buf[4*i:]))
		case "BF16":
			return math.Float32frombits(uint32(binary.LittleEndian.Uint16(buf[2*i:])) << 16)
		}
		return halfToFloat(binary.LittleEndian.Uint16(buf[2*i:]))
	}
	for x := range n {
		out := dst[x*per : (x+1)*per]
		if !loraFactorB(factor) {
			// A [rank, in] as stored.
			for i := range per {
				out[i] = value(x*per + i)
			}
			continue
		}
		// B [out, rank] -> [rank, out], scaled.
		for o := range rows {
			for r := range cols {
				out[r*rows+o] = scale * value(x*per+o*cols+r)
			}
		}
	}
	return nil
}

// readLoRAUnit reads one expert's unit of factor f (expert 0 for shared).
func readLoRAUnit(f *os.File, start int64, e safetensorsEntry, factor, expert int, lay *expertLoRALayout, scale float32) ([]float32, error) {
	dst := make([]float32, lay.rank*lay.cols(factor))
	if err := readLoRAUnits(f, start, e, factor, expert, 1, lay, scale, dst); err != nil {
		return nil, err
	}
	return dst, nil
}

// floatToBF16 rounds to the nearest BF16, ties to even (NaN stays NaN).
func floatToBF16(v float32) uint16 {
	b := math.Float32bits(v)
	if b&0x7fffffff > 0x7f800000 {
		return uint16(b>>16) | 0x40
	}
	b += 0x7fff + (b>>16)&1
	return uint16(b >> 16)
}
