package sample

import (
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"

	"github.com/ollama/ollama/mlx"
)

// DRYConfig configures the DRY ("Don't Repeat Yourself") n-gram repetition
// breaker. Whenever the current suffix of a slot's recent tokens matches an
// earlier span of length L >= AllowedLength (stopping at sequence breakers),
// the token that followed that earlier span gets penalized by:
//
//	-Multiplier * Base^(L - AllowedLength)
//
// Because matching runs on the host over a small ring of committed int32 IDs
// (and draft IDs that speculate.go already materialized), DRY adds zero GPU
// syncs to speculative decoding and zero GPU ops whenever no loop suffix
// matches.
type DRYConfig struct {
	Multiplier    float32
	Base          float32
	AllowedLength int
	PenaltyLastN  int
	ThinkOnly     bool
	Breakers      map[int32]bool
}

const (
	DefaultDRYMultiplier    = 0.8
	DefaultDRYBase          = 1.75
	DefaultDRYAllowedLength = 4
	DefaultDRYPenaltyLastN  = 1024
	dryMaxMatchLen          = 64
	dryMaxPenalty           = 50.0
)

// DefaultDRYBreakers are punctuation/line tokens that stop backward suffix
// extension so DRY does not penalize unrelated sentences starting the same way.
var DefaultDRYBreakers = []string{"\n", ":", "\"", "*"}

func (d *DRYConfig) enabled() bool {
	return d != nil && d.Multiplier > 0 && d.Base > 1 && d.AllowedLength >= 1
}

func (d *DRYConfig) window() int {
	if d == nil || d.PenaltyLastN <= 0 {
		return DefaultDRYPenaltyLastN
	}
	return d.PenaltyLastN
}

// String is a compact settings/log form ("off" or "[think|all:]mult:base:allowed:last_n").
func (d *DRYConfig) String() string {
	if !d.enabled() {
		return "off"
	}
	scope := "all"
	if d.ThinkOnly {
		scope = "think"
	}
	return fmt.Sprintf("%s:%g:%g:%d:%d", scope, d.Multiplier, d.Base, d.AllowedLength, d.window())
}

// ParseDRYSpec parses "off" / "0", "on" (defaults: think-only 0.8:1.75:4:1024),
// or "[think:|all:]multiplier[:base[:allowed_length[:penalty_last_n]]]".
func ParseDRYSpec(spec string) (*DRYConfig, error) {
	s := strings.TrimSpace(spec)
	if s == "" || strings.EqualFold(s, "off") || s == "0" {
		return nil, nil
	}
	cfg := &DRYConfig{
		Multiplier:    DefaultDRYMultiplier,
		Base:          DefaultDRYBase,
		AllowedLength: DefaultDRYAllowedLength,
		PenaltyLastN:  DefaultDRYPenaltyLastN,
		ThinkOnly:     true,
	}
	if strings.EqualFold(s, "on") || strings.EqualFold(s, "true") || s == "1" || strings.EqualFold(s, "think") {
		return cfg, nil
	}
	if strings.EqualFold(s, "all") {
		cfg.ThinkOnly = false
		return cfg, nil
	}
	if rest, ok := strings.CutPrefix(strings.ToLower(s), "think:"); ok {
		cfg.ThinkOnly = true
		s = rest
	} else if rest, ok := strings.CutPrefix(strings.ToLower(s), "all:"); ok {
		cfg.ThinkOnly = false
		s = rest
	}
	parts := strings.Split(s, ":")
	if len(parts) > 4 {
		return nil, fmt.Errorf("dry spec %q: want off, on, or mult[:base[:allowed[:last_n]]]", spec)
	}
	if parts[0] != "" {
		v, err := strconv.ParseFloat(parts[0], 32)
		if err != nil || math.IsNaN(v) || v < 0 {
			return nil, fmt.Errorf("dry multiplier %q: want number >= 0", parts[0])
		}
		if v == 0 {
			return nil, nil
		}
		cfg.Multiplier = float32(v)
	}
	if len(parts) >= 2 && parts[1] != "" {
		v, err := strconv.ParseFloat(parts[1], 32)
		if err != nil || math.IsNaN(v) || v <= 1 {
			return nil, fmt.Errorf("dry base %q: want number > 1", parts[1])
		}
		cfg.Base = float32(v)
	}
	if len(parts) >= 3 && parts[2] != "" {
		n, err := strconv.Atoi(parts[2])
		if err != nil || n < 1 {
			return nil, fmt.Errorf("dry allowed_length %q: want integer >= 1", parts[2])
		}
		cfg.AllowedLength = n
	}
	if len(parts) >= 4 && parts[3] != "" {
		n, err := strconv.Atoi(parts[3])
		if err != nil || n < 16 {
			return nil, fmt.Errorf("dry penalty_last_n %q: want integer >= 16", parts[3])
		}
		cfg.PenaltyLastN = n
	}
	return cfg, nil
}

// BuildDRYConfig parses spec and resolves DefaultDRYBreakers through encode.
func BuildDRYConfig(encode func(string) []int32, spec string) (*DRYConfig, error) {
	cfg, err := ParseDRYSpec(spec)
	if err != nil || cfg == nil {
		return cfg, err
	}
	breakers := make(map[int32]bool, len(DefaultDRYBreakers)*2)
	if encode != nil {
		for _, b := range DefaultDRYBreakers {
			ids := encode(b)
			if len(ids) == 1 {
				breakers[ids[0]] = true
			}
			// Also check leading-space form when single-token.
			if b != "\n" {
				if ids2 := encode(" " + b); len(ids2) == 1 {
					breakers[ids2[0]] = true
				}
			}
		}
	}
	cfg.Breakers = breakers
	return cfg, nil
}

// SetDRY installs the DRY repetition breaker for slots added afterwards
// (nil or disabled: off). It survives Free.
func (s *Sampler) SetDRY(cfg *DRYConfig) {
	if !cfg.enabled() {
		cfg = nil
	}
	s.dry = cfg
}

// DRY returns the installed DRY config (nil: off).
func (s *Sampler) DRY() *DRYConfig { return s.dry }

func (s *Sampler) seedDRY(prior []int32) []int32 {
	if s.dry == nil {
		return nil
	}
	w := s.dry.window()
	if len(prior) > w {
		prior = prior[len(prior)-w:]
	}
	return slices.Clone(prior)
}

func (s *Sampler) appendDRY(slot *slotState, tokens []int32) {
	if s.dry == nil || len(tokens) == 0 {
		return
	}
	w := s.dry.window()
	slot.dryHist = append(slot.dryHist, tokens...)
	if len(slot.dryHist) > w {
		slot.dryHist = append(slot.dryHist[:0], slot.dryHist[len(slot.dryHist)-w:]...)
	}
}

// dryRowPenalties scans hist for prior spans matching the trailing suffix and
// returns the penalized continuation token IDs and negative deltas.
func dryRowPenalties(hist []int32, cfg *DRYConfig, vocab int) (map[int32]float32, int) {
	n := len(hist)
	if !cfg.enabled() || n <= cfg.AllowedLength {
		return nil, 0
	}
	last := hist[n-1]
	if cfg.Breakers[last] {
		return nil, 0
	}

	var bestLen map[int32]int
	maxLen := min(dryMaxMatchLen, n-1)
	for i := n - 2; i >= 0; i-- {
		if hist[i] != last {
			continue
		}
		nextTok := hist[i+1]
		if nextTok < 0 || int(nextTok) >= vocab {
			continue
		}
		matchLen := 1
		for matchLen < maxLen && i-matchLen >= 0 {
			tok := hist[n-1-matchLen]
			if cfg.Breakers[tok] || hist[i-matchLen] != tok {
				break
			}
			matchLen++
		}
		if matchLen < cfg.AllowedLength {
			continue
		}
		if bestLen == nil {
			bestLen = make(map[int32]int, 4)
		}
		if matchLen > bestLen[nextTok] {
			bestLen[nextTok] = matchLen
		}
	}
	if len(bestLen) == 0 {
		return nil, 0
	}
	out := make(map[int32]float32, len(bestLen))
	for tok, l := range bestLen {
		p := float64(cfg.Multiplier) * math.Pow(float64(cfg.Base), float64(l-cfg.AllowedLength))
		if p > dryMaxPenalty {
			p = dryMaxPenalty
		}
		out[tok] = -float32(p)
	}
	return out, len(out)
}

// applyDRYRows applies per-row DRY deltas to scores [R, V]. When cfg.ThinkOnly
// is set and gate [R, 1] is provided, penalties are gated to 0 outside <think>
// so code blocks, JSON, and final answers stay untouched. If no row has any
// penalized tokens, scores is returned untouched with zero GPU ops.
func applyDRYRows(scores *mlx.Array, rowHists [][]int32, gate *mlx.Array, cfg *DRYConfig) *mlx.Array {
	if !cfg.enabled() || len(rowHists) == 0 {
		return scores
	}
	if cfg.ThinkOnly && gate == nil {
		return scores
	}
	rows := scores.Dim(0)
	vocab := scores.Dim(scores.NumDims() - 1)
	if rows != len(rowHists) || vocab <= 0 {
		return scores
	}

	maps := make([]map[int32]float32, rows)
	maxCols := 0
	for r, h := range rowHists {
		m, n := dryRowPenalties(h, cfg, vocab)
		maps[r] = m
		if n > maxCols {
			maxCols = n
		}
	}
	if maxCols == 0 {
		return scores
	}

	idxData := make([]int32, rows*maxCols)
	valData := make([]float32, rows*maxCols)
	for r, m := range maps {
		col := 0
		for tok, delta := range m {
			idxData[r*maxCols+col] = tok
			valData[r*maxCols+col] = delta
			col++
		}
	}
	idx := mlx.NewArrayInt32(idxData, []int32{int32(rows), int32(maxCols)})
	vals := mlx.FromValues(valData, rows, maxCols)
	if cfg.ThinkOnly && gate != nil {
		vals = vals.Multiply(gate)
	}
	if scores.DType() != mlx.DTypeFloat32 {
		scores = scores.AsType(mlx.DTypeFloat32)
	}
	return scores.ScatterAddAxis(idx, vals, -1)
}

// dryChainHists builds the per-row histories for a speculative Distribution /
// SpeculativeScores call (aligned to the end of draftTokens, matching
// chainGates and speculativeHistory).
func (s *Sampler) dryChainHists(slot *slotState, draftTokens *mlx.Array, rows int) [][]int32 {
	if s.dry == nil {
		return nil
	}
	var draftIDs []int32
	if draftTokens != nil && draftTokens.Dim(1) > 0 {
		draftIDs = draftTokens.Ints()
	}
	draftCount := len(draftIDs)
	w := s.dry.window()
	out := make([][]int32, rows)
	for i := range rows {
		prefixLen := draftCount - rows + 1 + i
		if prefixLen <= 0 {
			out[i] = slot.dryHist
			continue
		}
		if prefixLen > draftCount {
			prefixLen = draftCount
		}
		h := make([]int32, 0, min(len(slot.dryHist)+prefixLen, w))
		keepBase := len(slot.dryHist)
		if keepBase+prefixLen > w {
			keepBase = max(0, w-prefixLen)
		}
		if keepBase > 0 {
			h = append(h, slot.dryHist[len(slot.dryHist)-keepBase:]...)
		}
		extra := draftIDs[:prefixLen]
		if len(extra) > w {
			extra = extra[len(extra)-w:]
		}
		h = append(h, extra...)
		out[i] = h
	}
	return out
}
