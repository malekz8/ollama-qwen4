package qwen4_exp

import (
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"math"
	"slices"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/ollama/ollama/fs/safetensors"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/model"
)

var errHostPLEUnsupported = errors.New("host-backed PLE requires standard NVFP4 or affine 4-bit tables")

type hostPLEShard struct {
	mapping *hostMapping

	weightStart   int64
	scaleStart    int64
	biasStart     int64 // affine only
	rowStart      int64 // first global row ID held by this shard
	rows          int
	weightColumns int     // U32 words per row
	scaleColumns  int     // scale values per row
	globalScale   float32 // MLX representation; zero means no scale was stored.
}

// hostPLETable reads Engram rows straight from the mapped blobs. The
// publisher layout is NVFP4 in equal row shards; mlx-lm exports store one
// affine table per hash head, whose sizes differ, so shards carry their own
// first row ID.
type hostPLETable struct {
	shards         []*hostPLEShard
	rows           int // rows of the first shard (equal-shard layouts)
	totalRows      int64
	rowWidth       int
	hasGlobalScale bool

	affine    bool
	groupSize int
	bits      int
	// skipped lists the blob tensor names this table serves from the host.
	skipped []string
}

// SkippedTensorNames leaves the host-backed Engram tables and, with the SSD
// expert cache, the main layers' routed expert banks and (OLLAMA_QWEN4_EMBED
// ssd) the token embedding unloaded.
func (m *Model) SkippedTensorNames() []string {
	var names []string
	for _, table := range m.hostPLE {
		names = append(names, table.skipped...)
	}
	if m.experts != nil {
		names = append(names, m.experts.store.names...)
	}
	if m.ssdEmbed != nil {
		names = append(names, m.ssdEmbed.names...)
	}
	if len(m.skippedMTP) > 0 {
		names = append(names, m.skippedMTP...)
	}
	return names
}

func openHostPLETables(root *model.Root, cfg *Config) (map[string]*hostPLETable, error) {
	headCount := (cfg.NGramSize - 1) * cfg.HeadsPerNGram
	if headCount <= 0 || cfg.PLEEmbedDim%headCount != 0 {
		return nil, nil
	}
	rowWidth := int(cfg.PLEEmbedDim / headCount)

	layers := make(map[string]manifest.Layer)
	for _, layer := range root.Manifest.TensorLayers() {
		layers[layer.Name] = layer
	}

	tables := make(map[string]*hostPLETable, len(cfg.PLELayerIDs))
	for _, id := range cfg.PLELayerIDs {
		prefix := fmt.Sprintf("model.language_model.layers.%d.ple", id-1)
		var table *hostPLETable
		var err error
		if source := fmt.Sprintf("model.layers.%d.ple", id-1); hasLayer(layers, perHeadPLETableName(source, 0)) {
			table, err = openPerHeadPLETable(layers, root.AllTensorQuant(), source, int(headCount), rowWidth)
		} else if hasLayer(layers, perHeadPLETableName(prefix, 0)) {
			table, err = openPerHeadPLETable(layers, root.AllTensorQuant(), prefix, int(headCount), rowWidth)
		} else {
			table, err = openHostPLETable(layers, root.AllTensorQuant(), prefix, int(cfg.SplitNGramParts), rowWidth)
		}
		if errors.Is(err, errHostPLEUnsupported) {
			closeHostPLETables(tables)
			return nil, nil
		}
		if err != nil {
			closeHostPLETables(tables)
			return nil, fmt.Errorf("%s: %w", prefix, err)
		}
		tables[prefix] = table
		slog.Info("enabled host-backed Qwen PLE", "layer", prefix, "shards", len(table.shards), "rows", table.totalRows, "affine", table.affine)
	}
	return tables, nil
}

func hasLayer(layers map[string]manifest.Layer, name string) bool {
	_, ok := layers[name]
	return ok
}

func openHostPLETable(layers map[string]manifest.Layer, quant map[string]*model.TensorQuantInfo, prefix string, shardCount, rowWidth int) (*hostPLETable, error) {
	table := &hostPLETable{
		shards:   make([]*hostPLEShard, shardCount),
		rowWidth: rowWidth,
	}
	for i := range shardCount {
		name := fmt.Sprintf("%s.ple_embedding.ngram_embedding.shard_%d.weight", prefix, i)
		layer, ok := layers[name]
		if !ok {
			table.close()
			return nil, fmt.Errorf("missing tensor layer %q", name)
		}
		path, err := manifest.BlobsPath(layer.Digest)
		if err != nil {
			table.close()
			return nil, fmt.Errorf("resolve %s: %w", name, err)
		}
		shard, err := openHostPLEShard(path, name, rowWidth, quant[name])
		if err != nil {
			table.close()
			return nil, fmt.Errorf("open %s: %w", name, err)
		}
		if i == 0 {
			table.rows = shard.rows
		} else if shard.rows != table.rows {
			shard.mapping.close()
			table.close()
			return nil, fmt.Errorf("shard %d has %d rows, want %d", i, shard.rows, table.rows)
		}
		shard.rowStart = int64(i) * int64(table.rows)
		table.shards[i] = shard
		table.totalRows += int64(shard.rows)
		table.hasGlobalScale = table.hasGlobalScale || shard.globalScale != 0
		table.skipped = append(table.skipped, name, name+".scale", name+".global_scale")
	}
	return table, nil
}

// openPerHeadPLETable maps the mlx-lm export's one-table-per-head layout. Head
// h's rows follow head h-1's, matching the publisher's ngram_heads_offsets
// (checked against the offsets tensor in loadPLE).
func openPerHeadPLETable(layers map[string]manifest.Layer, quant map[string]*model.TensorQuantInfo, prefix string, headCount, rowWidth int) (*hostPLETable, error) {
	table := &hostPLETable{shards: make([]*hostPLEShard, headCount), rowWidth: rowWidth, affine: true}
	for head := range headCount {
		name := perHeadPLETableName(prefix, head)
		layer, ok := layers[name]
		if !ok {
			table.close()
			return nil, fmt.Errorf("missing tensor layer %q", name)
		}
		path, err := manifest.BlobsPath(layer.Digest)
		if err != nil {
			table.close()
			return nil, fmt.Errorf("resolve %s: %w", name, err)
		}
		shard, group, bits, err := openAffinePLEShard(path, name, rowWidth, quant[name])
		if err != nil {
			table.close()
			return nil, fmt.Errorf("open %s: %w", name, err)
		}
		if head == 0 {
			table.rows, table.groupSize, table.bits = shard.rows, group, bits
		} else if group != table.groupSize || bits != table.bits {
			shard.mapping.close()
			table.close()
			return nil, fmt.Errorf("%s uses group %d bits %d, want %d/%d", name, group, bits, table.groupSize, table.bits)
		}
		shard.rowStart = table.totalRows
		table.totalRows += int64(shard.rows)
		table.shards[head] = shard
		table.skipped = append(table.skipped, name, name+".scale", name+".bias")
	}
	return table, nil
}

func openAffinePLEShard(path, name string, rowWidth int, quant *model.TensorQuantInfo) (*hostPLEShard, int, int, error) {
	if quant == nil {
		return nil, 0, 0, errHostPLEUnsupported
	}
	group, bits, mode := model.QuantizationParams(quant.QuantType)
	if quant.GroupSize > 0 {
		group = quant.GroupSize
	}
	if mode != "affine" || bits <= 0 || group <= 0 || rowWidth%group != 0 || (rowWidth*bits)%32 != 0 {
		return nil, 0, 0, errHostPLEUnsupported
	}
	extractor, err := safetensors.OpenForExtraction(path)
	if err != nil {
		return nil, 0, 0, err
	}
	defer extractor.Close()
	weight, err := extractor.GetTensor(name)
	if err != nil {
		return nil, 0, 0, err
	}
	scale, err := extractor.GetTensor(name + ".scale")
	if err != nil {
		return nil, 0, 0, err
	}
	bias, err := extractor.GetTensor(name + ".bias")
	if err != nil {
		return nil, 0, 0, err
	}
	words, groups := rowWidth*bits/32, rowWidth/group
	if weight.Dtype != "U32" || len(weight.Shape) != 2 || weight.Shape[0] <= 0 || int(weight.Shape[1]) != words {
		return nil, 0, 0, fmt.Errorf("weight has dtype=%s shape=%v, want U32 [rows,%d]", weight.Dtype, weight.Shape, words)
	}
	for _, companion := range []*safetensors.TensorData{scale, bias} {
		if companion.Dtype != "BF16" || len(companion.Shape) != 2 || companion.Shape[0] != weight.Shape[0] || int(companion.Shape[1]) != groups {
			return nil, 0, 0, fmt.Errorf("affine companion has dtype=%s shape=%v, want BF16 [%d,%d]", companion.Dtype, companion.Shape, weight.Shape[0], groups)
		}
	}
	mapping, err := openHostMapping(path)
	if err != nil {
		return nil, 0, 0, err
	}
	return &hostPLEShard{
		mapping:       mapping,
		weightStart:   weight.Offset(),
		scaleStart:    scale.Offset(),
		biasStart:     bias.Offset(),
		rows:          int(weight.Shape[0]),
		weightColumns: words,
		scaleColumns:  groups,
	}, group, bits, nil
}

func openHostPLEShard(path, name string, rowWidth int, quant *model.TensorQuantInfo) (*hostPLEShard, error) {
	// NVFP4 always uses groups of 16; prequantized imports may omit the field.
	if quant == nil || !strings.EqualFold(quant.QuantType, "nvfp4") || (quant.GroupSize != 0 && quant.GroupSize != 16) {
		return nil, errHostPLEUnsupported
	}
	extractor, err := safetensors.OpenForExtraction(path)
	if err != nil {
		return nil, err
	}
	defer extractor.Close()
	weight, err := extractor.GetTensor(name)
	if err != nil {
		return nil, err
	}
	scale, err := extractor.GetTensor(name + ".scale")
	if err != nil {
		return nil, err
	}
	if weight.Dtype != "U32" || len(weight.Shape) != 2 || weight.Shape[0] <= 0 || int64(weight.Shape[1])*8 != int64(rowWidth) {
		return nil, fmt.Errorf("weight has dtype=%s shape=%v, want U32 [rows,%d]", weight.Dtype, weight.Shape, rowWidth/8)
	}
	if scale.Dtype != "U8" || len(scale.Shape) != 2 || scale.Shape[0] != weight.Shape[0] || int64(scale.Shape[1])*16 != int64(rowWidth) {
		return nil, fmt.Errorf("scale has dtype=%s shape=%v, want U8 [%d,%d]", scale.Dtype, scale.Shape, weight.Shape[0], rowWidth/16)
	}
	globalScale, err := readHostGlobalScale(extractor, name)
	if err != nil {
		return nil, err
	}
	mapping, err := openHostMapping(path)
	if err != nil {
		return nil, err
	}

	return &hostPLEShard{
		mapping:       mapping,
		weightStart:   weight.Offset(),
		scaleStart:    scale.Offset(),
		rows:          int(weight.Shape[0]),
		weightColumns: int(weight.Shape[1]),
		scaleColumns:  int(scale.Shape[1]),
		globalScale:   globalScale,
	}, nil
}

func readHostGlobalScale(extractor *safetensors.TensorExtractor, name string) (float32, error) {
	if !slices.Contains(extractor.ListTensors(), name+".global_scale") {
		return 0, nil
	}
	entry, err := extractor.GetTensor(name + ".global_scale")
	if err != nil {
		return 0, err
	}
	scalar := true
	for _, dim := range entry.Shape {
		scalar = scalar && dim == 1
	}
	if entry.Dtype != "F32" || !scalar || entry.Size != 4 {
		return 0, fmt.Errorf("global scale has dtype=%s shape=%v, want scalar F32", entry.Dtype, entry.Shape)
	}
	var data [4]byte
	if _, err := io.ReadFull(entry.Reader(), data[:]); err != nil {
		return 0, err
	}
	value := math.Float32frombits(binary.LittleEndian.Uint32(data[:])) * mlx.Nvfp4MaxProduct
	if !(value > 0) || math.IsInf(float64(value), 0) {
		return 0, fmt.Errorf("global scale is not finite and positive")
	}
	return value, nil
}

func closeHostPLETables(tables map[string]*hostPLETable) {
	for _, table := range tables {
		table.close()
	}
}

func (t *hostPLETable) close() {
	for _, shard := range t.shards {
		if shard != nil {
			shard.mapping.close()
		}
	}
}

// shardFor returns the shard holding a global row ID and the row inside it.
func (t *hostPLETable) shardFor(id int64) (*hostPLEShard, int64) {
	i := sort.Search(len(t.shards), func(i int) bool { return t.shards[i].rowStart > id }) - 1
	shard := t.shards[i]
	return shard, id - shard.rowStart
}

// pleReadWorkers read a lookup's distinct rows in parallel.
const pleReadWorkers = 8

// pleLookupTime and pleIDTime sum the host lookups' row copies and their id
// read-backs (a GPU sync); the expert cache logs them per request.
var pleLookupTime, pleIDTime atomic.Int64

func (t *hostPLETable) lookup(globalIDs *mlx.Array) *mlx.Array {
	shape := globalIDs.Dims()
	idStart := time.Now()
	ids := globalIDs.AsType(mlx.DTypeInt32).Ints()
	pleIDTime.Add(int64(time.Since(idStart)))
	return t.lookupIDs(ids, shape)
}

func (t *hostPLETable) lookupIDs(ids []int32, shape []int) *mlx.Array {
	defer func(start time.Time) { pleLookupTime.Add(int64(time.Since(start))) }(time.Now())
	order := make([]int, len(ids))
	for i, id := range ids {
		if id < 0 || int64(id) >= t.totalRows {
			panic(fmt.Sprintf("Qwen PLE row ID %d outside [0,%d)", id, t.totalRows))
		}
		order[i] = i
	}
	sort.Slice(order, func(i, j int) bool {
		return ids[order[i]] < ids[order[j]]
	})

	// Row bytes: packed U32 words, then scales (U8 for NVFP4, BF16 for
	// affine), then BF16 biases (affine only).
	weightRow := t.shards[0].weightColumns * 4
	scaleRow := t.shards[0].scaleColumns
	biasRow := 0
	if t.affine {
		scaleRow *= 2
		biasRow = scaleRow
	}
	weights := make([]byte, len(ids)*weightRow)
	scales := make([]byte, len(ids)*scaleRow)
	biases := make([]byte, len(ids)*biasRow)
	read := func(shard *hostPLEShard, start int64, rowBytes int, row int64, dst []byte, what string) {
		if rowBytes == 0 {
			return
		}
		src, err := shard.mapping.bytes(start+row*int64(rowBytes), start+(row+1)*int64(rowBytes))
		if err != nil {
			panic(fmt.Sprintf("read Qwen PLE %s row: %v", what, err))
		}
		copy(dst, src)
	}
	// Each distinct row is read once (by its first output in id order), by
	// several workers at once: a row not in the page cache is a page fault per
	// part, and the SSD serves concurrent faults in parallel. Repeated ids then
	// copy the first output's bytes.
	var firsts []int
	previousID := int32(-1)
	for _, output := range order {
		if id := ids[output]; id != previousID {
			firsts = append(firsts, output)
			previousID = id
		}
	}
	readRow := func(output int) {
		shard, row := t.shardFor(int64(ids[output]))
		read(shard, shard.weightStart, weightRow, row, weights[output*weightRow:(output+1)*weightRow], "weight")
		read(shard, shard.scaleStart, scaleRow, row, scales[output*scaleRow:(output+1)*scaleRow], "scale")
		read(shard, shard.biasStart, biasRow, row, biases[output*biasRow:(output+1)*biasRow], "bias")
	}
	workers := min(pleReadWorkers, len(firsts))
	if workers <= 1 {
		for _, output := range firsts {
			readRow(output)
		}
	} else {
		var wg sync.WaitGroup
		next := make(chan int, len(firsts))
		for _, output := range firsts {
			next <- output
		}
		close(next)
		for range workers {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for output := range next {
					readRow(output)
				}
			}()
		}
		wg.Wait()
	}
	previousID, previousOutput := int32(-1), -1
	for _, output := range order {
		id := ids[output]
		if id == previousID {
			copy(weights[output*weightRow:(output+1)*weightRow], weights[previousOutput*weightRow:(previousOutput+1)*weightRow])
			copy(scales[output*scaleRow:(output+1)*scaleRow], scales[previousOutput*scaleRow:(previousOutput+1)*scaleRow])
			copy(biases[output*biasRow:(output+1)*biasRow], biases[previousOutput*biasRow:(previousOutput+1)*biasRow])
			continue
		}
		previousID, previousOutput = id, output
	}

	weightShape := append(append([]int(nil), shape...), t.shards[0].weightColumns)
	scaleShape := append(append([]int(nil), shape...), t.shards[0].scaleColumns)
	weight := mlx.FromBytes(weights, mlx.DTypeUint32, weightShape...)
	if t.affine {
		scale := mlx.FromBytes(scales, mlx.DTypeBFloat16, scaleShape...)
		bias := mlx.FromBytes(biases, mlx.DTypeBFloat16, scaleShape...)
		return mlx.Dequantize(weight, scale, bias, t.groupSize, t.bits, "affine", nil)
	}
	scale := mlx.FromBytes(scales, mlx.DTypeUint8, scaleShape...)
	var globalScale *mlx.Array
	if t.hasGlobalScale {
		// IDs can interleave shards, each with its own global scale. Apply the
		// selected shard's scale per row, including repeated IDs.
		values := make([]float32, len(ids))
		for i, id := range ids {
			shard, _ := t.shardFor(int64(id))
			values[i] = shard.globalScale
			if values[i] == 0 {
				values[i] = mlx.Nvfp4MaxProduct
			}
		}
		globalScale = mlx.FromValues(values, shape...)
	}
	return mlx.Dequantize(weight, scale, nil, 16, 4, "nvfp4", globalScale)
}
