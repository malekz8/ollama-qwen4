package qwen4_exp

import (
	"encoding/json"
	"fmt"
	"log/slog"
	"os"
	"strings"

	"github.com/ollama/ollama/mlx"
)

// The MTP head's routed experts are 8-bit and resident (~0.8 GB), next to a
// slot budget of ~1.9 MB per main-layer expert slot. Two settings trade them
// for main-layer slots:
//
//   - OLLAMA_QWEN4_MTP_ROUTE_STATS=<path> counts the experts the MTP head
//     routes to (each draft step reads its routing back, so it costs a sync)
//     and writes {"counts": [...]} to path after each request;
//   - OLLAMA_QWEN4_MTP_EXPERTS=<path> keeps only the experts listed in
//     {"ids": [...]}: the banks and the router keep those rows, and the head
//     routes among them. The router's top-k weights are renormalized over the
//     chosen experts, so this equals masking the other experts' logits.
//
// Only drafts change: the target verifies every token (standard acceptance
// keeps the output; lenient acceptance depends on the draft distribution, so
// its KLD must be measured again). The freed memory can go to the slot budget.
const (
	envMTPExperts    = "OLLAMA_QWEN4_MTP_EXPERTS"
	envMTPRouteStats = "OLLAMA_QWEN4_MTP_ROUTE_STATS"
)

// restrictExperts keeps experts ids (sorted, unique) of p's bank.
func (p *expertProjection) restrictExperts(ids []int32) {
	at := mlx.FromValues(ids, len(ids))
	n := p.Weight.Dim(0)
	take := func(a *mlx.Array) *mlx.Array {
		if a == nil || a.NumDims() == 0 || a.Dim(0) != n {
			return a
		}
		return a.TakeAxis(at, 0)
	}
	p.Weight, p.Scales, p.Biases, p.GlobalScale = take(p.Weight), take(p.Scales), take(p.Biases), take(p.GlobalScale)
	var evals []*mlx.Array
	for _, a := range []*mlx.Array{p.Weight, p.Scales, p.Biases, p.GlobalScale} {
		if a != nil {
			evals = append(evals, a)
		}
	}
	mlx.Eval(evals...)
}

// enableMTPExperts applies OLLAMA_QWEN4_MTP_EXPERTS and
// OLLAMA_QWEN4_MTP_ROUTE_STATS to the loaded MTP head.
func (m *Model) enableMTPExperts() error {
	if m.MTP == nil || m.MTP.Layer == nil || m.MTP.Layer.MoE == nil {
		return nil
	}
	moe := m.MTP.Layer.MoE
	experts := int(m.NumExperts)
	if strings.TrimSpace(os.Getenv(envMTPRouteStats)) != "" {
		moe.routeCounts = make([]uint64, experts)
	}
	path := strings.TrimSpace(os.Getenv(envMTPExperts))
	if path == "" || strings.EqualFold(path, "off") {
		return nil
	}
	return m.restrictMTPExperts(path)
}

// restrictMTPExperts keeps the MTP experts listed in path.
func (m *Model) restrictMTPExperts(path string) error {
	moe := m.MTP.Layer.MoE
	experts := int(m.NumExperts)
	ids, err := loadDraftVocabIDs(path, experts)
	if err != nil {
		return fmt.Errorf("%s: %w", envMTPExperts, err)
	}
	if len(ids) < int(m.NumExpertsPerTok) {
		return fmt.Errorf("%s: %d experts, fewer than the %d each token routes to", envMTPExperts, len(ids), m.NumExpertsPerTok)
	}
	if moe.GateUp == nil || moe.Down == nil {
		return fmt.Errorf("%s: the MTP head has no resident expert banks", envMTPExperts)
	}
	gate, err := restrictHead(moe.Gate, ids)
	if err != nil {
		return fmt.Errorf("%s: router: %w", envMTPExperts, err)
	}
	moe.Gate = gate
	moe.GateUp.restrictExperts(ids)
	moe.Down.restrictExperts(ids)
	moe.routeCounts = nil
	slog.Info("Qwen MTP head experts restricted", "experts", len(ids), "of", experts, "file", path)
	return nil
}

// countRoutes adds a forward's routed experts to the MTP route statistics.
func (m *sparseMoE) countRoutes(indices *mlx.Array) {
	for _, id := range indices.AsType(mlx.DTypeInt32).Ints() {
		if int(id) < len(m.routeCounts) {
			m.routeCounts[id]++
		}
	}
}

// writeMTPRouteStats writes the MTP route counts, if they are kept.
func (m *Model) writeMTPRouteStats() {
	path := strings.TrimSpace(os.Getenv(envMTPRouteStats))
	if path == "" || m.MTP == nil || m.MTP.Layer == nil || m.MTP.Layer.MoE == nil || m.MTP.Layer.MoE.routeCounts == nil {
		return
	}
	data, err := json.Marshal(map[string]any{"counts": m.MTP.Layer.MoE.routeCounts})
	if err == nil {
		err = os.WriteFile(path, data, 0o644)
	}
	if err != nil {
		slog.Warn("Qwen MTP route stats", "path", path, "error", err)
	}
}
