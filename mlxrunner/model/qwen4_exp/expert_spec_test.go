package qwen4_exp

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/model"
	"github.com/ollama/ollama/mlxrunner/nn"
)

const tinyVocab = 64

// fullModel builds a small whole Qwen 4 over the fixture's MoE layers: per
// layer a Gated DeltaNet block and the MoE block behind 4-stream
// hyper-connections, the output mixer, an LM head and an MTP head (one
// linear-attention layer whose MoE is a resident copy of layer 0's experts,
// as the real MTP head's experts stay resident). The dense weights come from
// a fixed seed, so the resident and cached builds are the same network.
func (f *expertFixture) fullModel(t *mlxtest.T, cfg *expertCacheConfig) *Model {
	t.Helper()
	m := f.model(t, cfg)
	c := m.Config
	c.HCCount, c.HCLowRank, c.RMSNormEps, c.VocabSize = 4, 8, 1e-6, tinyVocab
	c.LinearNumKeyHeads, c.LinearNumValueHeads, c.LinearKeyHeadDim, c.LinearValueHeadDim, c.LinearConvKernelDim = 2, 4, 16, 16, 3
	H, HC := f.hidden, int(c.HCCount)
	r := rand.New(rand.NewPCG(5, 6))
	dense := func(scale float64, dims ...int) *mlx.Array {
		n := 1
		for _, d := range dims {
			n *= d
		}
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(r.NormFloat64() * scale)
		}
		return mlx.FromValues(v, dims...).AsType(mlx.DTypeBFloat16)
	}
	ones := func(n int) *mlx.Array { return mlx.AddScalar(mlx.Zeros(mlx.DTypeBFloat16, n), 1) }
	hc := func(inject bool) *hyperConnection {
		h := &hyperConnection{
			Norm:         &streamRMSNorm{Weight: mlx.AddScalar(dense(0.1, HC, H), 1)},
			InputMixDown: nn.NewLinear(dense(1/math.Sqrt(float64(HC*H)), int(c.HCLowRank), HC*H), nil),
			InputMixUp:   nn.NewLinear(dense(0.3, HC*H, int(c.HCLowRank)), nil),
			MixDownDim:   c.HCLowRank,
		}
		if inject {
			h.BlockInject = nn.NewLinear(dense(1/math.Sqrt(float64(HC*H)), HC, HC*H), nil)
		}
		return h
	}
	qkv := int(2*c.LinearNumKeyHeads*c.LinearKeyHeadDim + c.LinearNumValueHeads*c.LinearValueHeadDim)
	value := int(c.LinearNumValueHeads * c.LinearValueHeadDim)
	heads := int(c.LinearNumValueHeads)
	attention := func() *linearAttention {
		in := 1 / math.Sqrt(float64(H))
		return &linearAttention{
			QKV:        nn.NewLinear(dense(in, qkv, H), nil),
			Z:          nn.NewLinear(dense(in, value, H), nil),
			B:          nn.NewLinear(dense(in, heads, H), nil),
			A:          nn.NewLinear(dense(in, heads, H), nil),
			Out:        nn.NewLinear(dense(1/math.Sqrt(float64(value)), H, value), nil),
			Conv:       nn.NewConv1d(dense(0.5, qkv, int(c.LinearConvKernelDim)).ExpandDims(2), nil, 1, 0, 1, int32(qkv)),
			NormWeight: ones(int(c.LinearValueHeadDim)),
			DtBias:     mlx.Zeros(mlx.DTypeFloat32, heads),
			AExp:       mlx.AddScalar(mlx.Zeros(mlx.DTypeFloat32, heads), .2),
		}
	}
	m.EmbedTokens = nn.NewEmbedding(dense(1, tinyVocab, H))
	for _, l := range m.Layers {
		l.AttentionConnection, l.MLPConnection, l.Linear = hc(true), hc(true), attention()
	}
	m.OutputMixer = hc(false)
	m.LMHead = nn.NewLinear(dense(4/math.Sqrt(float64(H)), tinyVocab, H), nil)
	m.numCaches = len(m.Layers)

	linears := model.NewLinearFactory(f.tensors, fixtureGroup, 4, "affine", f.quant)
	mtpMoE, err := m.loadSparseMoE(linears, f.tensors, "model.language_model.layers.0.mlp", false)
	if err != nil {
		t.Fatal(err)
	}
	m.MTP = &MTPHead{
		EmbeddingNorm: nn.NewRMSNorm(ones(H), c.RMSNormEps),
		HiddenNorm:    nn.NewRMSNorm(ones(HC*H), c.RMSNormEps),
		FCEmbedding:   nn.NewLinear(dense(1/math.Sqrt(float64(H)), H, H), nil),
		FCHidden:      nn.NewLinear(dense(1/math.Sqrt(float64(H)), H, H), nil),
		Mixer:         hc(false),
		Layer:         &Layer{AttentionConnection: hc(true), MLPConnection: hc(true), Linear: attention(), MoE: mtpMoE},
	}
	return m
}

// lmRun drives a full model with its caches.
type lmRun struct {
	m      *Model
	caches []cache.Cache
	pos    int
	// logits keeps every forward's logits bits, in order.
	logits [][]float32
}

func newLMRun(m *Model) *lmRun { return &lmRun{m: m, caches: m.NewCaches()} }

func (r *lmRun) free() {
	for _, c := range r.caches {
		c.Free()
	}
}

// forward runs ids at the run's position and returns each row's argmax and
// the multi-stream hidden of every row ([1, rows, HC*H]).
func (r *lmRun) forward(ids []int32) ([]int32, *mlx.Array) {
	out := mlx.ScopedEval(func() []*mlx.Array {
		hidden, multi := r.m.Forward(&batch.Batch{
			InputIDs: mlx.FromValues(ids, 1, len(ids)), SeqOffsets: []int32{int32(r.pos)}, SeqQueryLens: []int32{int32(len(ids))},
		}, cache.Layers(r.caches))
		return []*mlx.Array{r.m.Unembed(hidden).AsType(mlx.DTypeFloat32), multi}
	})
	r.pos += len(ids)
	logits := out[0].Floats()
	r.logits = append(r.logits, logits)
	return argmaxRows(logits, len(ids)), out[1]
}

func argmaxRows(logits []float32, rows int) []int32 {
	v := len(logits) / rows
	out := make([]int32, rows)
	for row := range rows {
		l := logits[row*v : (row+1)*v]
		out[row] = int32(slices.Index(l, slices.Max(l)))
	}
	return out
}

// greedy decodes n tokens after prompt one forward per token.
func greedy(m *Model, prompt []int32, n int) ([]int32, [][]float32) {
	r := newLMRun(m)
	defer r.free()
	next, _ := r.forward(prompt)
	out := []int32{next[len(next)-1]}
	for len(out) < n {
		next, _ = r.forward(out[len(out)-1:])
		out = append(out, next[0])
	}
	return out, r.logits
}

// speculative decodes n tokens after prompt with greedy speculative
// decoding as mlxrunner runs it: depth drafts per round, one verify forward
// of [current, drafts...], snapshots before each draft token and a rollback
// to the accepted prefix. drafts picks a round's draft tokens: the MTP head
// (round%3 == 0), the plain greedy continuation (all accepted, the bonus
// row runs) or that continuation with its second token wrong (a rejection).
func speculative(t *mlxtest.T, m *Model, prompt []int32, n, depth int, oracle []int32) (out []int32, accepted, drafted int, logits [][]float32) {
	r := newLMRun(m)
	defer r.free()
	draft := m.SelfDraft()
	if draft == nil {
		t.Fatal("no MTP draft head")
	}
	next, multi := r.forward(prompt)
	current := next[len(next)-1]
	hidden := multi.Slice(mlx.Slice(), mlx.Slice(len(prompt)-1, len(prompt)), mlx.Slice())
	out = []int32{current}
	for round := 0; len(out) < n; round++ {
		var drafts []int32
		switch round % 3 {
		case 0:
			tok, h := current, hidden
			for range depth {
				res := mlx.ScopedEval(func() []*mlx.Array {
					sample, aux := draft.Forward(&batch.Batch{
						InputIDs: mlx.FromValues([]int32{tok}, 1, 1), SeqOffsets: []int32{int32(r.pos - 1)}, SeqQueryLens: []int32{1}, Hidden: h,
					}, cache.Layers(r.caches), nil)
					return []*mlx.Array{draft.Unembed(sample).AsType(mlx.DTypeFloat32), aux}
				})
				tok, h = argmaxRows(res[0].Floats(), 1)[0], res[1]
				drafts = append(drafts, tok)
			}
		default:
			at := len(out)
			for i := range depth {
				tok := int32(0)
				if at+i < len(oracle) {
					tok = oracle[at+i]
				}
				if round%3 == 2 && i == 1 {
					tok = (tok + 1) % tinyVocab
				}
				drafts = append(drafts, tok)
			}
		}
		before := r.pos
		for _, c := range r.caches {
			offsets := make([]int, depth)
			for i := range offsets {
				offsets[i] = before + 1 + i
			}
			c.PrepareSnapshots(offsets)
		}
		m.BeginVerify()
		rows, multi := r.forward(append([]int32{current}, drafts...))
		if rough := m.RoughRows(); rough != nil {
			t.Fatalf("round %d: rough rows %v outside threshold mode", round, rough)
		}
		acc := 0
		for acc < depth && rows[acc] == drafts[acc] {
			acc++
		}
		drafted += depth
		accepted += acc
		target := before + 1 + acc
		for _, c := range r.caches {
			snaps := c.TakeSnapshots()
			if acc < depth && !c.Restore(nil, target) && !c.Restore(snaps[acc], target) {
				t.Fatalf("round %d: cache restore to %d failed", round, target)
			}
			for _, s := range snaps {
				if s != nil {
					s.Close()
				}
			}
		}
		r.pos = target
		out = append(out, drafts[:acc]...)
		current = rows[acc]
		out = append(out, current)
		hidden = multi.Slice(mlx.Slice(), mlx.Slice(acc, acc+1), mlx.Slice())
	}
	return out[:n], accepted, drafted, r.logits
}

func tinyPrompt() []int32 { return []int32{3, 17, 42, 8, 29, 55, 1, 12} }

// Greedy speculative decoding with the MTP head and the expert cache in
// exact mode (prefetch on, no lenient acceptance) gives the plain greedy
// output, and every forward's logits are bit identical to the resident
// model's.
func TestExpertCacheMTPSpeculativeMatchesGreedy(t *testing.T) {
	dir := t.TempDir()
	mlxtest.Run(t, func(t *mlxtest.T) {
		f := tinyFixture(t, dir)
		const n, depth = 18, 3
		ref := f.fullModel(t, nil)
		want, wantLogits := greedy(ref, tinyPrompt(), n)
		specRef, _, _, specLogits := speculative(t, ref, tinyPrompt(), n, depth, want)
		if !slices.Equal(specRef, want) {
			t.Fatalf("resident: speculative %v, greedy %v", specRef, want)
		}
		for _, prefetch := range []prefetchPredictor{prefetchOff, prefetchTau} {
			name := fmt.Sprintf("prefetch=%v", prefetch)
			cfg := tinyCacheConfig(f, expertModeExact, tinySlots)
			cfg.Prefetch.Predictor = prefetch
			m := f.fullModel(t, &cfg)
			got, gotLogits := greedy(m, tinyPrompt(), n)
			if !slices.Equal(got, want) {
				t.Fatalf("%s: greedy %v, resident %v", name, got, want)
			}
			for i := range wantLogits {
				if !slices.Equal(gotLogits[i], wantLogits[i]) {
					t.Fatalf("%s: greedy forward %d logits differ from the resident model", name, i)
				}
			}
			spec, accepted, drafted, logits := speculative(t, m, tinyPrompt(), n, depth, want)
			if !slices.Equal(spec, want) {
				t.Fatalf("%s: speculative %v, greedy %v", name, spec, want)
			}
			for i := range specLogits {
				if !slices.Equal(logits[i], specLogits[i]) {
					t.Fatalf("%s: speculative forward %d logits differ from the resident model", name, i)
				}
			}
			if accepted == 0 || accepted == drafted {
				t.Fatalf("%s: accepted %d of %d drafts: the test wants both acceptances and rejections", name, accepted, drafted)
			}
			st := m.experts.Stats()
			if prefetch != prefetchOff && (st.PrefetchLoaded == 0 || st.PrefetchUsed == 0) {
				t.Fatalf("%s: prefetch through the hyper-connections did nothing: %+v", name, st)
			}
			checkSlotTables(t, name, m)
			t.Logf("%s: accepted %d/%d, hit rate %.2f, prefetch used %d wasted %d late %d recall %.2f",
				name, accepted, drafted, st.HitRate(), st.PrefetchUsed, st.PrefetchWasted, st.PrefetchLate, st.PrefetchRecall())
		}
	})
}
