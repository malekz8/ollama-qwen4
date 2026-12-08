package qwen4_exp

import (
	"bufio"
	"encoding/binary"
	"log/slog"
	"os"
	"strconv"
	"strings"
	"sync"

	"github.com/ollama/ollama/mlx"
)

// OLLAMA_QWEN4_LAYER_PROBE=<path> (analysis only) writes the intermediate
// activations of the first OLLAMA_QWEN4_LAYER_PROBE_ROWS (default 32) token
// rows the target model forwards in this process: the embedding and, per
// layer, the PLE output, the attention branch input, the mixer (DeltaNet or
// QSA) output, the residual after it, the MLP branch input, the router's
// indices and scores, the MoE output and the residual after it. Rows count
// across forwards, so a run of 1-row decode steps and a run of 4-row verify
// forwards over the same tokens can be compared stage by stage
// (runs/qwen4/layer_diff.py) to find where they first differ.
//
// Records, little endian: layer (int16, -1 for the embedding), stage
// (uint8), 0 (uint8), row (uint32), n (uint32), then n float32.
const (
	envLayerProbe     = "OLLAMA_QWEN4_LAYER_PROBE"
	envLayerProbeRows = "OLLAMA_QWEN4_LAYER_PROBE_ROWS"
)

const (
	probeEmbed uint8 = iota
	probePLE
	probeAttnPrep
	probeMixer
	probeAttnInject
	probeMLPPrep
	probeRouterIdx
	probeRouterScore
	probeMoE
	probeMLPInject
	// inside a Gated DeltaNet mixer
	probeDNQKV
	probeDNZ
	probeDNBA
	probeDNConv
	probeDNDelta
	probeDNGated
)

var layerProbe = func() *layerProbeState {
	path := strings.TrimSpace(os.Getenv(envLayerProbe))
	if path == "" {
		return nil
	}
	p, err := openLayerProbe(path, layerProbeRows(os.Getenv(envLayerProbeRows)))
	if err != nil {
		slog.Warn("Qwen layer probe", "path", path, "error", err)
	}
	return p
}()

func openLayerProbe(path string, rows int) (*layerProbeState, error) {
	f, err := os.Create(path)
	if err != nil {
		return nil, err
	}
	return &layerProbeState{f: f, w: bufio.NewWriterSize(f, 4<<20), maxRows: rows}, nil
}

func (p *layerProbeState) close() error {
	err := p.w.Flush()
	if cerr := p.f.Close(); err == nil {
		err = cerr
	}
	return err
}

type layerProbeState struct {
	mu      sync.Mutex
	f       *os.File
	w       *bufio.Writer
	maxRows int
	base    int // rows forwarded before the current forward
	rows    int // rows of the current forward
	layer   int
}

// begin starts a forward of rows token rows.
func (p *layerProbeState) begin(rows int) {
	if p == nil {
		return
	}
	p.rows, p.layer = rows, -1
}

// end finishes the forward.
func (p *layerProbeState) end() {
	if p == nil {
		return
	}
	p.base += p.rows
	p.rows = 0
	p.w.Flush()
}

func (p *layerProbeState) setLayer(i int) {
	if p != nil {
		p.layer = i
	}
}

// capture writes a [B=1, rows, ...] activation's rows inside the window.
func (p *layerProbeState) capture(stage uint8, a *mlx.Array) {
	if p == nil || a == nil || p.base >= p.maxRows || p.rows == 0 {
		return
	}
	v := a.AsType(mlx.DTypeFloat32).Reshape(p.rows, -1)
	mlx.Eval(v)
	vals := v.Floats()
	n := len(vals) / p.rows
	p.mu.Lock()
	defer p.mu.Unlock()
	for r := 0; r < p.rows && p.base+r < p.maxRows; r++ {
		binary.Write(p.w, binary.LittleEndian, struct {
			Layer      int16
			Stage, Pad uint8
			Row, N     uint32
		}{int16(p.layer), stage, 0, uint32(p.base + r), uint32(n)})
		binary.Write(p.w, binary.LittleEndian, vals[r*n:(r+1)*n])
	}
}

// defaultLayerProbeRows is the probe's token rows when
// OLLAMA_QWEN4_LAYER_PROBE_ROWS is unset or not a positive integer.
const defaultLayerProbeRows = 32

func layerProbeRows(v string) int {
	if n, err := strconv.Atoi(strings.TrimSpace(v)); err == nil && n > 0 {
		return n
	}
	return defaultLayerProbeRows
}
