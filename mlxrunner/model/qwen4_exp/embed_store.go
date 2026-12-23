package qwen4_exp

import (
	"container/list"
	"fmt"
	"log/slog"
	"os"
	"strings"
	"sync"

	"github.com/ollama/ollama/fs/safetensors"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/nn"
)

// Qwen 4's token embedding is an affine 8-bit table of 248,320 rows (540 MB),
// and a forward reads one row per token (after inkling2's embed_store.go).
// OLLAMA_QWEN4_EMBED=ssd (the default with the SSD expert cache) leaves the
// table in its blob and reads the rows a forward needs, keeping recently used
// rows in a small host LRU, so the table's RAM can go to expert slots. The
// rows are dequantized by the same MLX call as the resident table
// (nn.QuantizedEmbedding), so embeddings are bit-identical. ram loads the
// table. The output head (lm_head) stays resident: every token needs all of
// it.
const envEmbed = "OLLAMA_QWEN4_EMBED"

// embedRowCache is the number of rows kept on the host (~2.2 KB each).
const embedRowCache = 8192

func embedFromSSD() (bool, error) {
	switch v := strings.ToLower(strings.TrimSpace(os.Getenv(envEmbed))); v {
	case "", "ssd":
		return true, nil
	case "ram":
		return false, nil
	default:
		return false, fmt.Errorf("%s=%q: want ssd or ram", envEmbed, v)
	}
}

// embedBlobNames are the blob names the embedding may be stored under
// (mlx-lm text export, then the multimodal layout).
var embedBlobNames = []string{"model.embed_tokens.weight", "model.language_model.embed_tokens.weight"}

type embedPart struct {
	file   *os.File
	offset int64
	stride int64 // bytes per row
	dtype  mlx.DType
	cols   int // elements per row
}

// ssdEmbedding implements nn.EmbeddingLayer over rows read from the blob.
type ssdEmbedding struct {
	parts     [3]embedPart // codes (U32), scales, biases
	vocab     int
	groupSize int
	bits      int
	file      *os.File
	// names are the blob tensor names LoadWeights skips.
	names []string

	mu   sync.Mutex
	rows map[int32]*list.Element // row id -> LRU entry
	lru  list.List               // front: most recent; values *embedRow
	// reads counts rows read from the blob (tests).
	reads int
}

type embedRow struct {
	id    int32
	bytes [3][]byte
}

// openSSDEmbedding opens the embedding stored in blobs (blob tensor name to
// file) for a table of vocab rows of hidden columns. It returns nil, nil
// when the checkpoint has no affine-quantized embedding blob.
func openSSDEmbedding(vocab, hidden int, blobs map[string]string) (*ssdEmbedding, error) {
	var base, path string
	for _, name := range embedBlobNames {
		if p, ok := blobs[name]; ok {
			base, path = name, p
			break
		}
	}
	if path == "" {
		return nil, nil
	}
	h, err := safetensors.OpenForExtraction(path)
	if err != nil {
		return nil, fmt.Errorf("open %s: %w", path, err)
	}
	defer h.Close()
	names := []string{base, base + ".scale", base + ".bias"}
	for _, n := range names[1:] {
		if _, err := h.GetTensor(n); err != nil {
			return nil, nil // not affine-quantized: keep it resident
		}
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	if err := disableFileCache(f); err != nil {
		f.Close()
		return nil, fmt.Errorf("disable file cache for %s: %w", path, err)
	}
	e := &ssdEmbedding{vocab: vocab, file: f, names: names, rows: map[int32]*list.Element{}}
	for i, name := range names {
		td, err := h.GetTensor(name)
		if err != nil {
			e.Close()
			return nil, fmt.Errorf("Qwen embedding tensor %q: %w", name, err)
		}
		var dtype mlx.DType
		if err := dtype.UnmarshalJSON([]byte(`"` + td.Dtype + `"`)); err != nil {
			e.Close()
			return nil, fmt.Errorf("Qwen embedding tensor %q dtype %s: %w", name, td.Dtype, err)
		}
		if len(td.Shape) != 2 || int(td.Shape[0]) != vocab {
			e.Close()
			return nil, fmt.Errorf("Qwen embedding tensor %q has shape %v, want [%d, columns]", name, td.Shape, vocab)
		}
		e.parts[i] = embedPart{file: f, offset: td.Offset(), stride: td.Size / int64(vocab), dtype: dtype, cols: int(td.Shape[1])}
	}
	codes, scales := e.parts[0], e.parts[1]
	switch {
	case codes.dtype != mlx.DTypeUint32 || codes.cols*32%hidden != 0:
		e.Close()
		return nil, fmt.Errorf("Qwen embedding codes %v [%d, %d] do not pack %d columns", codes.dtype, vocab, codes.cols, hidden)
	case scales.cols <= 0 || hidden%scales.cols != 0 || e.parts[2].cols != scales.cols || e.parts[2].dtype != scales.dtype:
		e.Close()
		return nil, fmt.Errorf("Qwen embedding scales [%d] and biases [%d] do not match %d columns", scales.cols, e.parts[2].cols, hidden)
	}
	e.bits, e.groupSize = codes.cols*32/hidden, hidden/scales.cols
	return e, nil
}

// row returns one token's three row slices, from the LRU or the blob.
func (e *ssdEmbedding) row(id int32) ([3][]byte, error) {
	if id < 0 || int(id) >= e.vocab {
		return [3][]byte{}, fmt.Errorf("Qwen embedding: token %d outside the vocabulary of %d", id, e.vocab)
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if el, ok := e.rows[id]; ok {
		e.lru.MoveToFront(el)
		return el.Value.(*embedRow).bytes, nil
	}
	r := &embedRow{id: id}
	for i, p := range e.parts {
		buf := make([]byte, p.stride)
		if _, err := p.file.ReadAt(buf, p.offset+int64(id)*p.stride); err != nil {
			return [3][]byte{}, fmt.Errorf("Qwen embedding row %d: %w", id, err)
		}
		r.bytes[i] = buf
	}
	e.reads++
	e.rows[id] = e.lru.PushFront(r)
	if e.lru.Len() > embedRowCache {
		old := e.lru.Remove(e.lru.Back()).(*embedRow)
		delete(e.rows, old.id)
	}
	return r.bytes, nil
}

// Forward gathers the rows of indices, then dequantizes them exactly as
// nn.QuantizedEmbedding does for the resident table.
func (e *ssdEmbedding) Forward(indices *mlx.Array) *mlx.Array {
	shape := indices.Dims()
	ids := indices.AsType(mlx.DTypeInt32).Ints()
	if len(ids) == 1 {
		r, err := e.row(ids[0])
		if err != nil {
			panic(err)
		}
		mkShape := func(cols int) []int {
			out := make([]int, len(shape)+1)
			copy(out, shape)
			out[len(shape)] = cols
			return out
		}
		weight := mlx.FromBytes(r[0], e.parts[0].dtype, mkShape(e.parts[0].cols)...)
		scales := mlx.FromBytes(r[1], e.parts[1].dtype, mkShape(e.parts[1].cols)...)
		biases := mlx.FromBytes(r[2], e.parts[2].dtype, mkShape(e.parts[2].cols)...)
		return mlx.Dequantize(weight, scales, biases, e.groupSize, e.bits, "affine", nil)
	}
	local := make([]int32, len(ids))
	slot := map[int32]int32{}
	var unique []int32
	for i, id := range ids {
		s, ok := slot[id]
		if !ok {
			s = int32(len(unique))
			slot[id] = s
			unique = append(unique, id)
		}
		local[i] = s
	}
	var bufs [3][]byte
	for i, p := range e.parts {
		bufs[i] = make([]byte, 0, int64(len(unique))*p.stride)
	}
	for _, id := range unique {
		r, err := e.row(id)
		if err != nil {
			panic(err)
		}
		for i := range bufs {
			bufs[i] = append(bufs[i], r[i]...)
		}
	}
	var tables [3]*mlx.Array
	for i, p := range e.parts {
		tables[i] = mlx.FromBytes(bufs[i], p.dtype, len(unique), p.cols)
	}
	at := mlx.FromValues(local, shape...)
	weight := tables[0].TakeAxis(at, 0)
	scales := tables[1].TakeAxis(at, 0)
	biases := tables[2].TakeAxis(at, 0)
	return mlx.Dequantize(weight, scales, biases, e.groupSize, e.bits, "affine", nil)
}

// AsLinear is not supported: Qwen 4 has its own output head.
func (e *ssdEmbedding) AsLinear() nn.LinearLayer {
	panic("Qwen SSD embedding cannot serve as a tied output head")
}

func (e *ssdEmbedding) Close() {
	if e.file != nil {
		e.file.Close()
		e.file = nil
	}
}

// enableSSDEmbedding opens the SSD embedding when OLLAMA_QWEN4_EMBED allows
// it; LoadWeights then skips the table and uses the reader.
func (m *Model) enableSSDEmbedding(blobs map[string]string) error {
	on, err := embedFromSSD()
	if err != nil || !on {
		return err
	}
	e, err := openSSDEmbedding(int(m.VocabSize), int(m.HiddenSize), blobs)
	if err != nil || e == nil {
		return err
	}
	m.ssdEmbed = e
	slog.Info("Qwen embedding rows read from the SSD", "bits", e.bits, "group", e.groupSize, "row_cache", embedRowCache)
	return nil
}
