package qwen4_exp

import (
	"bufio"
	"bytes"
	"cmp"
	"encoding/binary"
	"fmt"
	"log/slog"
	"math"
	"os"
	"slices"
	"strconv"
	"strings"

	"github.com/ollama/ollama/mlx"
)

// The route trace (OLLAMA_QWEN4_ROUTE_TRACE=<path>) records every slot-bank
// visit's routing, for offline cache and prefetch simulation with
// runs/qwen4/trace_sim.py (after inkling2's route_trace.go, in a smaller
// format of its own). OLLAMA_QWEN4_ROUTE_TRACE_DEPTH=D (default 3, 0-4)
// also records, for each row, the router look-ahead's top-k for the layers
// 1..D ahead: layer L+d's MLP connection Prepare and router applied to
// layer L's residual before its MLP connection (the estimate the tau
// prefetch uses at d=1). Tracing adds those router matmuls and the CPU
// copies; the model's results are unchanged. All values little endian; an
// existing file is replaced.
//
// Header (32 bytes):
//
//	0  [4]byte magic "Q4RT"
//	4  uint16  version (1)
//	6  uint16  header size (32)
//	8  uint16  record size (12 + 5*top_k*(1+depth))
//	10 uint16  top_k
//	12 uint16  experts
//	14 uint16  layers (slot-bank layers)
//	16 uint16  depth
//	18 uint16  mode (expertMode)
//	20 uint32  bytes of one expert (largest layer)
//	24 uint32  slots of layer 0 at open
//	28 uint32  reserved
//
// Record, one per (token row, visit), in execution order:
//
//	0  uint32  forward (counter since the cache opened)
//	4  uint8   layer
//	5  uint8   rows of the visit (255 = 255 or more)
//	6  uint8   row
//	7  uint8   resident bits: bit j when route j's expert was resident at
//	           routing time (after prefetch settled)
//	8  uint8   kept bits: bit j when route j ran
//	9  uint8   look-ahead depths recorded (min(depth, layers-1-layer))
//	10 [2]byte reserved
//	12 [top_k]uint8   true expert ids, heaviest first
//	   [top_k]float32 their normalized weights
//	then for d = 1..depth: the look-ahead's top-k for layer+d, ids then
//	   normalized weights in the same layout (zeros past the last layer)
const (
	envRouteTrace      = "OLLAMA_QWEN4_ROUTE_TRACE"
	envRouteTraceDepth = "OLLAMA_QWEN4_ROUTE_TRACE_DEPTH"
	routeTraceMagic    = "Q4RT"
	routeTraceHeader   = 32
)

type routeTrace struct {
	path   string
	f      *os.File
	w      *bufio.Writer
	topK   int
	depth  int
	record []byte
	order  []int
}

func routeTraceRecordSize(topK, depth int) int { return 12 + 5*topK*(1+depth) }

func routeTraceDepthFrom(getenv func(string) string) (int, error) {
	v := strings.TrimSpace(getenv(envRouteTraceDepth))
	if v == "" {
		return 3, nil
	}
	d, err := strconv.Atoi(v)
	if err != nil || d < 0 || d > 4 {
		return 0, fmt.Errorf("%s=%q: want 0-4", envRouteTraceDepth, v)
	}
	return d, nil
}

func openRouteTrace(path string, topK, experts, layers, depth int, mode expertMode, expertBytes int64, slots int) (*routeTrace, error) {
	if experts > 256 || topK > 8 || layers > 255 {
		return nil, fmt.Errorf("the trace format holds at most 256 experts, top-8 and 255 layers")
	}
	f, err := os.Create(path)
	if err != nil {
		return nil, err
	}
	var b bytes.Buffer
	b.WriteString(routeTraceMagic)
	for _, v := range []int{1, routeTraceHeader, routeTraceRecordSize(topK, depth), topK, experts, layers, depth, int(mode)} {
		binary.Write(&b, binary.LittleEndian, uint16(v))
	}
	for _, v := range []int64{expertBytes, int64(slots), 0} {
		binary.Write(&b, binary.LittleEndian, uint32(v))
	}
	if _, err := f.Write(b.Bytes()); err != nil {
		f.Close()
		return nil, err
	}
	return &routeTrace{path: path, f: f, w: bufio.NewWriterSize(f, 1<<20), topK: topK, depth: depth,
		record: make([]byte, routeTraceRecordSize(topK, depth))}, nil
}

// putRoutes writes one row's routes (ids, weights in routing order) at off,
// heaviest first and normalized; bits maps each route's flags by rank.
func (t *routeTrace) putRoutes(off int, ids []int32, w []float32, flags ...[]bool) []uint8 {
	k := t.topK
	t.order = t.order[:0]
	for j := range k {
		t.order = append(t.order, j)
	}
	slices.SortStableFunc(t.order, func(a, b int) int { return cmp.Compare(w[b], w[a]) })
	var sum float64
	for _, v := range w[:k] {
		sum += float64(v)
	}
	bits := make([]uint8, len(flags))
	for rank, j := range t.order {
		t.record[off+rank] = uint8(ids[j])
		binary.LittleEndian.PutUint32(t.record[off+k+4*rank:], math.Float32bits(float32(float64(w[j])/max(sum, 1e-30))))
		for f, flag := range flags {
			if flag[j] {
				bits[f] |= 1 << rank
			}
		}
	}
	return bits
}

// add writes one visit. look[d-1] holds the depth-d look-ahead's top-k ids
// and probabilities (rows*topK, routing order), nil past the last layer.
func (t *routeTrace) add(forward uint64, layer, rows int, ids []int32, w []float32, resident, keep []bool, lookIDs [][]int32, lookW [][]float32) {
	k := t.topK
	for row := range rows {
		clear(t.record)
		binary.LittleEndian.PutUint32(t.record[0:], uint32(forward))
		t.record[4], t.record[5], t.record[6] = uint8(layer), uint8(min(rows, 255)), uint8(min(row, 255))
		r := row * k
		bits := t.putRoutes(12, ids[r:r+k], w[r:r+k], resident[r:r+k], keep[r:r+k])
		t.record[7], t.record[8] = bits[0], bits[1]
		valid := 0
		for d := range t.depth {
			if d >= len(lookIDs) || lookIDs[d] == nil {
				continue // zeros
			}
			t.putRoutes(12+5*k*(1+d), lookIDs[d][r:r+k], lookW[d][r:r+k])
			valid++
		}
		t.record[9] = uint8(valid)
		t.w.Write(t.record)
	}
}

func (t *routeTrace) flush() {
	if err := t.w.Flush(); err != nil {
		slog.Warn("Qwen route trace", "path", t.path, "error", err)
	}
}

func (t *routeTrace) close() {
	t.flush()
	t.f.Close()
}

// traceLook builds the look-ahead top-k (ids int32, probabilities float32,
// [rows, topK]) of layers s.layer+1..s.layer+depth from the residual before
// s's MLP connection; entries past the last layer are nil.
func (c *expertCache) traceLook(s *expertSlots, residual *mlx.Array, xFlat *mlx.Array, rows int) (ids, probs []*mlx.Array) {
	t := c.trace
	if t == nil || t.depth == 0 || c.model == nil {
		return nil, nil
	}
	m := c.model
	k := c.topK
	for d := 1; d <= t.depth; d++ {
		target := s.layer + d
		if target >= len(c.layers) || target >= len(m.Layers) {
			ids, probs = append(ids, nil), append(probs, nil)
			continue
		}
		next := m.Layers[target]
		in := xFlat
		if residual != nil && next.MLPConnection != nil {
			branch, _ := next.MLPConnection.Prepare(residual, m.Config)
			in = branch.Reshape(rows, int(m.HiddenSize))
		}
		p := mlx.SoftmaxAxis(next.MoE.Gate.Forward(in).AsType(mlx.DTypeFloat32), -1, true)
		top := mlx.Argpartition(mlx.Neg(p), k-1, -1).Slice(mlx.Slice(), mlx.Slice(0, k))
		ids = append(ids, top.AsType(mlx.DTypeInt32))
		probs = append(probs, mlx.TakeAlongAxis(p, top, -1))
	}
	return ids, probs
}

// openTrace starts the route trace when OLLAMA_QWEN4_ROUTE_TRACE is set.
// A trace that cannot be opened is reported and left off.
func (c *expertCache) openTrace() {
	path := strings.TrimSpace(os.Getenv(envRouteTrace))
	if path == "" {
		return
	}
	depth, err := routeTraceDepthFrom(os.Getenv)
	if err != nil {
		slog.Warn("Qwen route trace depth", "error", err)
		depth = 3
	}
	var expertBytes int64
	for _, l := range c.store.layers {
		var n int64
		for _, p := range l.parts {
			n += p.stride
		}
		expertBytes = max(expertBytes, n)
	}
	slots := 0
	if len(c.layers) > 0 {
		slots = len(c.layers[0].slotExpert)
	}
	t, err := openRouteTrace(path, c.topK, c.experts, len(c.layers), depth, c.cfg.Mode, expertBytes, slots)
	if err != nil {
		slog.Warn("Qwen route trace disabled", "path", path, "error", err)
		return
	}
	c.trace = t
	slog.Info("Qwen route trace", "path", path, "depth", depth)
}
