package cache

import (
	"bytes"
	"compress/zlib"
	"encoding/binary"
	"math"
	"math/bits"
	"slices"
	"unicode"

	"golang.org/x/crypto/blake2b"
)

// CLS-v2-inspired O(1) salience-bounded KV cache controls:
//   - 3-Regime Ambient Noise Gate: bpb = min(zlib_bpb, shannon_H0) with tau_noise_bpb = 5.5
//   - Intrinsic Salience Scorer: excess surprisal + top-4 decision-fork F_t + violated-expectation R_t
//   - Whole-Symbol Spill Boundary: 128-byte (1,024-bit) BLAKE2b Bloom filter with fail-closed SPILL flag

const (
	DefaultTauNoiseBPB   = 5.5
	DefaultZeroRegimeBPB = 1.5
	DefaultCLSSinkTokens = 4
	DefaultHotSalience   = 1.25

	clsBloomBytes     = 128
	clsBloomBits      = clsBloomBytes * 8 // 1024 bits
	clsBloomProbes    = 4
	clsBloomSatCutoff = clsBloomBits / 2 // 50% fill -> fail-closed BLOOM_SATURATED
)

// NoiseRegime classifies a chunk under the 3-regime ambient noise gate.
type NoiseRegime uint8

const (
	RegimeZero NoiseRegime = iota
	RegimeStructured
	RegimeAmbientNoise
)

func (r NoiseRegime) String() string {
	switch r {
	case RegimeZero:
		return "zero"
	case RegimeStructured:
		return "structured"
	case RegimeAmbientNoise:
		return "ambient_noise"
	default:
		return "unknown"
	}
}

// NoiseResult holds the 3-regime classification metrics for one chunk/block.
type NoiseResult struct {
	Regime    NoiseRegime
	BPB       float64
	ZlibBPB   float64
	ShannonH0 float64
	Shed      bool
}

// ShannonH0 computes the 0-order Shannon entropy of data in bits per byte.
func ShannonH0(data []byte) float64 {
	if len(data) == 0 {
		return 0
	}
	var counts [256]int
	for _, b := range data {
		counts[b]++
	}
	n := float64(len(data))
	var h float64
	for _, c := range counts {
		if c == 0 {
			continue
		}
		p := float64(c) / n
		h -= p * math.Log2(p)
	}
	return h
}

// ZlibBPB estimates bits per byte via stdlib zlib compression, discounting the
// 6-byte zlib header+Adler32 framing so short chunks are not falsely inflated.
func ZlibBPB(data []byte) float64 {
	if len(data) == 0 {
		return 0
	}
	var buf bytes.Buffer
	w, err := zlib.NewWriterLevel(&buf, zlib.BestSpeed)
	if err != nil {
		return ShannonH0(data)
	}
	_, _ = w.Write(data)
	_ = w.Close()
	payload := buf.Len() - 6
	if payload < 1 {
		payload = 1
	}
	return float64(payload*8) / float64(len(data))
}

// AmbientNoiseGate implements the 3-regime ambient noise gate:
//
//	bpb = min(zlib_bpb, shannon_H0)
//	bpb <  1.5           -> RegimeZero (trivial/repetitive)
//	bpb <  tau_noise_bpb -> RegimeStructured (clean code/prose, never shed)
//	bpb >= tau_noise_bpb -> RegimeAmbientNoise (hashes/random blobs/minified junk, shed)
type AmbientNoiseGate struct {
	tauNoiseBPB float64
	noiseBlocks []bool
	totalChunks int
	shedChunks  int
}

func NewAmbientNoiseGate(tauNoiseBPB float64) *AmbientNoiseGate {
	if tauNoiseBPB <= 0 {
		tauNoiseBPB = DefaultTauNoiseBPB
	}
	return &AmbientNoiseGate{tauNoiseBPB: tauNoiseBPB}
}

func (g *AmbientNoiseGate) TauNoiseBPB() float64 {
	if g == nil {
		return DefaultTauNoiseBPB
	}
	return g.tauNoiseBPB
}

// Classify scores a byte chunk without mutating gate state.
func (g *AmbientNoiseGate) Classify(data []byte) NoiseResult {
	tau := DefaultTauNoiseBPB
	if g != nil && g.tauNoiseBPB > 0 {
		tau = g.tauNoiseBPB
	}
	h0 := ShannonH0(data)
	zb := ZlibBPB(data)
	bpb := math.Min(zb, h0)
	var regime NoiseRegime
	switch {
	case bpb < DefaultZeroRegimeBPB:
		regime = RegimeZero
	case bpb < tau:
		regime = RegimeStructured
	default:
		regime = RegimeAmbientNoise
	}
	return NoiseResult{
		Regime:    regime,
		BPB:       bpb,
		ZlibBPB:   zb,
		ShannonH0: h0,
		Shed:      regime == RegimeAmbientNoise,
	}
}

// ObserveBlock classifies a KV block's source text/bytes and records whether
// that block is ambient noise eligible for aggressive demotion/eviction.
func (g *AmbientNoiseGate) ObserveBlock(blockIdx int, data []byte) NoiseResult {
	res := g.Classify(data)
	if g == nil || blockIdx < 0 {
		return res
	}
	g.totalChunks++
	if res.Shed {
		g.shedChunks++
	}
	if blockIdx >= len(g.noiseBlocks) {
		grown := make([]bool, blockIdx+1)
		copy(grown, g.noiseBlocks)
		g.noiseBlocks = grown
	}
	g.noiseBlocks[blockIdx] = res.Shed
	return res
}

// IsNoiseBlock reports whether blockIdx was classified as ambient noise.
func (g *AmbientNoiseGate) IsNoiseBlock(blockIdx int) bool {
	if g == nil || blockIdx < 0 || blockIdx >= len(g.noiseBlocks) {
		return false
	}
	return g.noiseBlocks[blockIdx]
}

// NoiseShedRatio returns the fraction of observed chunks classified as ambient noise.
func (g *AmbientNoiseGate) NoiseShedRatio() float64 {
	if g == nil || g.totalChunks == 0 {
		return 0
	}
	return float64(g.shedChunks) / float64(g.totalChunks)
}

func (g *AmbientNoiseGate) Truncate(blockIdx int) {
	if g == nil {
		return
	}
	if blockIdx < 0 {
		blockIdx = 0
	}
	if blockIdx < len(g.noiseBlocks) {
		g.noiseBlocks = g.noiseBlocks[:blockIdx:blockIdx]
	}
}

func (g *AmbientNoiseGate) Clone() *AmbientNoiseGate {
	if g == nil {
		return nil
	}
	return &AmbientNoiseGate{
		tauNoiseBPB: g.tauNoiseBPB,
		noiseBlocks: slices.Clone(g.noiseBlocks),
		totalChunks: g.totalChunks,
		shedChunks:  g.shedChunks,
	}
}

// IntrinsicSalienceScorer tracks per-block salience from intrinsic model
// signals: excess surprisal (s_t - ema), top-4 decision-fork mass F_t, and
// violated-expectation ratio R_t = max(0, s_t - ema) / (ema + eps).
type IntrinsicSalienceScorer struct {
	blockSize    int
	hotThreshold float64
	emaSurprisal float64
	emaInit      bool

	blockSum   []float64
	blockMax   []float64
	blockCount []int
}

func NewIntrinsicSalienceScorer(blockSize int) *IntrinsicSalienceScorer {
	if blockSize < 1 {
		blockSize = 64
	}
	return &IntrinsicSalienceScorer{
		blockSize:    blockSize,
		hotThreshold: DefaultHotSalience,
		emaSurprisal: 2.0,
	}
}

func (s *IntrinsicSalienceScorer) SetHotThreshold(th float64) {
	if s != nil && th > 0 {
		s.hotThreshold = th
	}
}

func (s *IntrinsicSalienceScorer) ensureBlock(b int) {
	if b < len(s.blockSum) {
		return
	}
	n := b + 1
	sum := make([]float64, n)
	mx := make([]float64, n)
	cnt := make([]int, n)
	copy(sum, s.blockSum)
	copy(mx, s.blockMax)
	copy(cnt, s.blockCount)
	s.blockSum, s.blockMax, s.blockCount = sum, mx, cnt
}

// ObserveToken records a token's surprisal (nats) and top-4 decision-fork
// score F_t in [0, 1], returning the token's combined salience score.
func (s *IntrinsicSalienceScorer) ObserveToken(pos int, surprisal, top4Fork float64) float64 {
	if s == nil || pos < 0 {
		return 0
	}
	if surprisal < 0 {
		surprisal = 0
	}
	if top4Fork < 0 {
		top4Fork = 0
	} else if top4Fork > 1 {
		top4Fork = 1
	}
	if !s.emaInit {
		s.emaSurprisal = math.Max(surprisal, 0.5)
		s.emaInit = true
	}
	excess := math.Max(0, surprisal-s.emaSurprisal)
	violatedRatio := math.Min(excess/(s.emaSurprisal+1e-6), 5.0)
	// Update running EMA baseline after computing excess/violation.
	const alpha = 0.05
	s.emaSurprisal = (1-alpha)*s.emaSurprisal + alpha*surprisal

	score := 0.45*excess + 0.35*top4Fork + 0.20*violatedRatio
	b := pos / s.blockSize
	s.ensureBlock(b)
	s.blockSum[b] += score
	s.blockCount[b]++
	if score > s.blockMax[b] {
		s.blockMax[b] = score
	}
	return score
}

// ObserveBlockScore directly records an aggregated salience score for blockIdx.
func (s *IntrinsicSalienceScorer) ObserveBlockScore(blockIdx int, score float64) {
	if s == nil || blockIdx < 0 {
		return
	}
	s.ensureBlock(blockIdx)
	s.blockSum[blockIdx] += score
	s.blockCount[blockIdx]++
	if score > s.blockMax[blockIdx] {
		s.blockMax[blockIdx] = score
	}
}

// Score returns the combined mean+peak salience score of blockIdx.
func (s *IntrinsicSalienceScorer) Score(blockIdx int) float64 {
	if s == nil || blockIdx < 0 || blockIdx >= len(s.blockCount) || s.blockCount[blockIdx] == 0 {
		return 0
	}
	mean := s.blockSum[blockIdx] / float64(s.blockCount[blockIdx])
	return 0.6*mean + 0.4*s.blockMax[blockIdx]
}

// IsHotBlock reports whether blockIdx exceeds the Hippocampus hot-block threshold.
func (s *IntrinsicSalienceScorer) IsHotBlock(blockIdx int) bool {
	if s == nil {
		return false
	}
	return s.Score(blockIdx) >= s.hotThreshold
}

func (s *IntrinsicSalienceScorer) Truncate(offset int) {
	if s == nil {
		return
	}
	if offset < 0 {
		offset = 0
	}
	nBlocks := (offset + s.blockSize - 1) / s.blockSize
	if nBlocks < len(s.blockSum) {
		s.blockSum = s.blockSum[:nBlocks:nBlocks]
		s.blockMax = s.blockMax[:nBlocks:nBlocks]
		s.blockCount = s.blockCount[:nBlocks:nBlocks]
	}
}

func (s *IntrinsicSalienceScorer) Clone() *IntrinsicSalienceScorer {
	if s == nil {
		return nil
	}
	return &IntrinsicSalienceScorer{
		blockSize:    s.blockSize,
		hotThreshold: s.hotThreshold,
		emaSurprisal: s.emaSurprisal,
		emaInit:      s.emaInit,
		blockSum:     slices.Clone(s.blockSum),
		blockMax:     slices.Clone(s.blockMax),
		blockCount:   slices.Clone(s.blockCount),
	}
}

// WholeSymbolSpillBoundary is a fixed 128-byte (1,024-bit) BLAKE2b Bloom
// filter tracking whole identifier symbols from evicted KV blocks, enforcing a
// fail-closed SPILL boundary when evicted symbols may be queried or the filter
// reaches saturation (>= 50% fill).
type WholeSymbolSpillBoundary struct {
	bits              [clsBloomBytes]byte
	setBits           int
	evictedSymbols    int
	excessDroppedBits int
	bloomSaturated    bool
}

func NewWholeSymbolSpillBoundary() *WholeSymbolSpillBoundary {
	return &WholeSymbolSpillBoundary{}
}

func bloomProbes(sym string) [clsBloomProbes]uint16 {
	sum := blake2b.Sum256([]byte(sym))
	var out [clsBloomProbes]uint16
	for i := range clsBloomProbes {
		v := binary.LittleEndian.Uint16(sum[2*i : 2*i+2])
		out[i] = v & (clsBloomBits - 1)
	}
	return out
}

// RecordEvictedSymbol inserts one whole identifier into the 128-byte Bloom filter.
func (b *WholeSymbolSpillBoundary) RecordEvictedSymbol(sym string) {
	if b == nil || len(sym) == 0 {
		return
	}
	b.evictedSymbols++
	probes := bloomProbes(sym)
	for _, bitIdx := range probes {
		byteIdx := bitIdx >> 3
		mask := byte(1 << (bitIdx & 7))
		if b.bits[byteIdx]&mask == 0 {
			b.bits[byteIdx] |= mask
			b.setBits++
		} else if b.bloomSaturated {
			b.excessDroppedBits++
		}
	}
	if b.setBits >= clsBloomSatCutoff {
		b.bloomSaturated = true
	}
}

// ExtractWholeSymbols extracts identifier-like tokens ([A-Za-z_][A-Za-z0-9_]{2,})
// without regex allocation overhead.
func ExtractWholeSymbols(text string) []string {
	if len(text) == 0 {
		return nil
	}
	var out []string
	seen := make(map[string]struct{})
	start := -1
	for i, r := range text {
		isStart := unicode.IsLetter(r) || r == '_'
		isCont := isStart || unicode.IsDigit(r)
		if start < 0 {
			if isStart {
				start = i
			}
			continue
		}
		if !isCont {
			sym := text[start:i]
			if len(sym) >= 3 {
				if _, ok := seen[sym]; !ok {
					seen[sym] = struct{}{}
					out = append(out, sym)
				}
			}
			start = -1
		}
	}
	if start >= 0 {
		sym := text[start:]
		if len(sym) >= 3 {
			if _, ok := seen[sym]; !ok {
				out = append(out, sym)
			}
		}
	}
	return out
}

// RecordEvictedText extracts whole symbols from evicted block text and inserts
// them into the spill boundary, returning the number of symbols recorded.
func (b *WholeSymbolSpillBoundary) RecordEvictedText(text string) int {
	if b == nil {
		return 0
	}
	syms := ExtractWholeSymbols(text)
	for _, s := range syms {
		b.RecordEvictedSymbol(s)
	}
	return len(syms)
}

// RecordExcessDroppedBits records unindexed dropped content bits (e.g. non-symbol
// or post-eviction content drops).
func (b *WholeSymbolSpillBoundary) RecordExcessDroppedBits(n int) {
	if b != nil && n > 0 {
		b.excessDroppedBits += n
	}
}

// MayContain checks whether sym may be present in the evicted symbol Bloom filter.
func (b *WholeSymbolSpillBoundary) MayContain(sym string) bool {
	if b == nil || len(sym) == 0 {
		return false
	}
	for _, bitIdx := range bloomProbes(sym) {
		if b.bits[bitIdx>>3]&(1<<(bitIdx&7)) == 0 {
			return false
		}
	}
	return true
}

// ShouldSpill implements the fail-closed SPILL decision: returns true if the
// Bloom filter is saturated OR if any query symbol matches an evicted symbol.
func (b *WholeSymbolSpillBoundary) ShouldSpill(querySymbols []string) bool {
	if b == nil {
		return false
	}
	if b.bloomSaturated {
		return true
	}
	for _, sym := range querySymbols {
		if b.MayContain(sym) {
			return true
		}
	}
	return false
}

// Bytes returns a copy of the 128-byte Bloom filter.
func (b *WholeSymbolSpillBoundary) Bytes() [clsBloomBytes]byte {
	if b == nil {
		return [clsBloomBytes]byte{}
	}
	return b.bits
}

func (b *WholeSymbolSpillBoundary) PopCount() int {
	if b == nil {
		return 0
	}
	n := 0
	for _, by := range b.bits {
		n += bits.OnesCount8(by)
	}
	return n
}

func (b *WholeSymbolSpillBoundary) FillRatio() float64 {
	if b == nil {
		return 0
	}
	return float64(b.setBits) / float64(clsBloomBits)
}

func (b *WholeSymbolSpillBoundary) Saturated() bool {
	return b != nil && b.bloomSaturated
}

func (b *WholeSymbolSpillBoundary) Clone() *WholeSymbolSpillBoundary {
	if b == nil {
		return nil
	}
	cp := *b
	return &cp
}

// CLSSpillSummary surfaces CLS-v2 budget, eviction, noise-gate, and spill
// telemetry for server/Studio inspection.
type CLSSpillSummary struct {
	Spill             bool    `json:"cls_spill"`
	EvictedBlocks     int     `json:"cls_evicted_blocks"`
	EvictedTokens     int     `json:"cls_evicted_tokens"`
	EvictedSymbols    int     `json:"cls_evicted_symbols"`
	NoiseShedRatio    float64 `json:"cls_noise_shed_ratio"`
	BloomSaturated    bool    `json:"cls_bloom_saturated"`
	ExcessDroppedBits int     `json:"cls_excess_dropped_bits"`
	KVBytes           int64   `json:"cls_kv_bytes"`
	BudgetBytes       int64   `json:"cls_budget_bytes"`
}

// CLSBudgetController coordinates O(1) KV budget enforcement, 3-regime noise
// gating, intrinsic salience scoring, and whole-symbol SPILL tracking for a
// TieredKVCache.
type CLSBudgetController struct {
	BudgetBytes int64
	SinkTokens  int
	BlockSize   int

	NoiseGate *AmbientNoiseGate
	Salience  *IntrinsicSalienceScorer
	Spill     *WholeSymbolSpillBoundary

	blockSymbols  map[int][]string
	evictedBlocks int
	evictedTokens int
}

func NewCLSBudgetController(budgetBytes int64, blockSize int) *CLSBudgetController {
	if blockSize < 1 {
		blockSize = 64
	}
	return &CLSBudgetController{
		BudgetBytes:  budgetBytes,
		SinkTokens:   DefaultCLSSinkTokens,
		BlockSize:    blockSize,
		NoiseGate:    NewAmbientNoiseGate(DefaultTauNoiseBPB),
		Salience:     NewIntrinsicSalienceScorer(blockSize),
		Spill:        NewWholeSymbolSpillBoundary(),
		blockSymbols: make(map[int][]string),
	}
}

// RegisterBlockText feeds a block's text into the 3-regime noise gate and
// indexes its whole symbols so they are recorded in the SPILL Bloom filter if
// the block is later evicted.
func (ctrl *CLSBudgetController) RegisterBlockText(blockIdx int, text string) NoiseResult {
	res := ctrl.NoiseGate.ObserveBlock(blockIdx, []byte(text))
	if ctrl == nil || blockIdx < 0 {
		return res
	}
	if !res.Shed {
		if syms := ExtractWholeSymbols(text); len(syms) > 0 {
			ctrl.blockSymbols[blockIdx] = syms
		}
	}
	return res
}

// RecordEviction updates eviction telemetry and pushes evicted blocks' whole
// symbols into the 128-byte BLAKE2b Bloom spill boundary.
func (ctrl *CLSBudgetController) RecordEviction(start, end int) {
	if ctrl == nil || end <= start {
		return
	}
	bs := max(ctrl.BlockSize, 1)
	b0 := start / bs
	b1 := (end + bs - 1) / bs
	ctrl.evictedTokens += end - start
	ctrl.evictedBlocks += max(1, b1-b0)
	for b := b0; b < b1; b++ {
		if syms, ok := ctrl.blockSymbols[b]; ok {
			for _, sym := range syms {
				ctrl.Spill.RecordEvictedSymbol(sym)
			}
			delete(ctrl.blockSymbols, b)
		} else {
			ctrl.Spill.RecordExcessDroppedBits((min((b+1)*bs, end) - max(b*bs, start)) * 8)
		}
	}
}

// Summary returns the current CLS telemetry snapshot.
func (ctrl *CLSBudgetController) Summary(currentBytes int64) CLSSpillSummary {
	if ctrl == nil {
		return CLSSpillSummary{KVBytes: currentBytes}
	}
	return CLSSpillSummary{
		Spill:             ctrl.evictedTokens > 0 || ctrl.Spill.Saturated(),
		EvictedBlocks:     ctrl.evictedBlocks,
		EvictedTokens:     ctrl.evictedTokens,
		EvictedSymbols:    ctrl.Spill.evictedSymbols,
		NoiseShedRatio:    ctrl.NoiseGate.NoiseShedRatio(),
		BloomSaturated:    ctrl.Spill.Saturated(),
		ExcessDroppedBits: ctrl.Spill.excessDroppedBits,
		KVBytes:           currentBytes,
		BudgetBytes:       ctrl.BudgetBytes,
	}
}

// RunNoise reports whether position p is in an ambient-noise block and the end
// of the maximal contiguous range within [p, limit) sharing that status.
func (ctrl *CLSBudgetController) RunNoise(p, limit int) (isNoise bool, end int) {
	if ctrl == nil || ctrl.NoiseGate == nil || p >= limit {
		return false, limit
	}
	bs := max(ctrl.BlockSize, 1)
	b := p / bs
	isNoise = ctrl.NoiseGate.IsNoiseBlock(b)
	for {
		next := (b + 1) * bs
		if next >= limit {
			return isNoise, limit
		}
		b++
		if ctrl.NoiseGate.IsNoiseBlock(b) != isNoise {
			return isNoise, next
		}
	}
}

// RunHot reports whether position p is in a high-salience Hippocampus block
// and the end of the maximal contiguous range within [p, limit) sharing that status.
func (ctrl *CLSBudgetController) RunHot(p, limit int) (isHot bool, end int) {
	if ctrl == nil || ctrl.Salience == nil || p >= limit {
		return false, limit
	}
	bs := max(ctrl.BlockSize, 1)
	b := p / bs
	isHot = ctrl.Salience.IsHotBlock(b)
	for {
		next := (b + 1) * bs
		if next >= limit {
			return isHot, limit
		}
		b++
		if ctrl.Salience.IsHotBlock(b) != isHot {
			return isHot, next
		}
	}
}

// BlockSalience returns the salience score of range [start, end), penalizing
// ambient-noise blocks so they are evicted first under budget pressure.
func (ctrl *CLSBudgetController) RangeSalience(start, end int) float64 {
	if ctrl == nil || end <= start {
		return 0
	}
	bs := max(ctrl.BlockSize, 1)
	b0 := start / bs
	b1 := max(b0+1, (end+bs-1)/bs)
	var sum float64
	noiseCount := 0
	for b := b0; b < b1; b++ {
		if ctrl.NoiseGate.IsNoiseBlock(b) {
			noiseCount++
			sum -= 10.0
		} else {
			sum += ctrl.Salience.Score(b)
		}
	}
	_ = noiseCount
	return sum / float64(b1-b0)
}

func (ctrl *CLSBudgetController) Truncate(offset int) {
	if ctrl == nil {
		return
	}
	bs := max(ctrl.BlockSize, 1)
	bCut := (max(offset, 0) + bs - 1) / bs
	ctrl.NoiseGate.Truncate(bCut)
	ctrl.Salience.Truncate(offset)
	for b := range ctrl.blockSymbols {
		if b >= bCut {
			delete(ctrl.blockSymbols, b)
		}
	}
}
