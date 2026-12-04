package qwen4_exp

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func randomDist(r *rand.Rand, n int, sharp float64) []float32 {
	v := make([]float64, n)
	var sum float64
	for i := range v {
		v[i] = math.Exp(sharp * r.NormFloat64())
		sum += v[i]
	}
	out := make([]float32, n)
	for i := range v {
		out[i] = float32(v[i] / sum)
	}
	return out
}

// Standard speculative sampling (delta 0: lenient off) is lossless: the
// induced distribution is the target's, and the acceptance probability is
// sum min(p, q).
func TestInducedDistLossless(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	for trial := range 20 {
		n := 2 + trial*7
		p, q := randomDist(r, n, 2), randomDist(r, n, 2)
		if trial%5 == 0 {
			q = slices.Clone(p) // a perfect draft
		}
		out := make([]float64, n)
		accept := inducedDist(p, q, 0, out)
		var want float64
		for x := range p {
			want += math.Min(float64(p[x]), float64(q[x]))
			if d := math.Abs(out[x] - float64(p[x])); d > 1e-7 {
				t.Fatalf("trial %d token %d: p' %.9g, p %.9g", trial, x, out[x], p[x])
			}
		}
		if math.Abs(accept-want) > 1e-9 {
			t.Fatalf("trial %d: accept %v, want %v", trial, accept, want)
		}
	}
}

// The analytic induced distribution matches a brute-force simulation of the
// runner's rule: draft d ~ q, accept if p(d) >= delta max p or with
// probability min(1, p/q), else sample the residual max(0, p - q).
func TestInducedDistMonteCarlo(t *testing.T) {
	p := []float32{0.40, 0.25, 0.15, 0.10, 0.06, 0.04}
	q := []float32{0.10, 0.45, 0.05, 0.25, 0.10, 0.05}
	const n = 400000
	for _, delta := range []float64{0, 0.2, 0.3, 0.7} {
		want := make([]float64, len(p))
		accept := inducedDist(p, q, delta, want)
		var sum float64
		for _, v := range want {
			sum += v
		}
		if math.Abs(sum-1) > 1e-6 {
			t.Fatalf("delta %v: p' sums to %v", delta, sum)
		}
		r := rand.New(rand.NewPCG(7, uint64(delta*100)))
		draw := func(dist []float64) int {
			u := r.Float64()
			for x, v := range dist {
				if u < v {
					return x
				}
				u -= v
			}
			return len(dist) - 1
		}
		qd, resid := make([]float64, len(q)), make([]float64, len(p))
		var maxP, z float64
		for x := range p {
			qd[x] = float64(q[x])
			maxP = max(maxP, float64(p[x]))
			resid[x] = max(0, float64(p[x]-q[x]))
			z += resid[x]
		}
		for x := range resid {
			resid[x] /= z
		}
		counts := make([]float64, len(p))
		accepted := 0
		for range n {
			d := draw(qd)
			ok := delta > 0 && float64(p[d]) >= delta*maxP
			if !ok && r.Float64() < math.Min(1, float64(p[d])/float64(q[d])) {
				ok = true
			}
			if ok {
				accepted++
				counts[d]++
			} else {
				counts[draw(resid)]++
			}
		}
		for x := range counts {
			got := counts[x] / n
			sigma := math.Sqrt(want[x] * (1 - want[x]) / n)
			if math.Abs(got-want[x]) > 5*sigma+1e-4 {
				t.Errorf("delta %v token %d: simulated %.4f, analytic %.4f", delta, x, got, want[x])
			}
		}
		if got := float64(accepted) / n; math.Abs(got-accept) > 5*math.Sqrt(accept*(1-accept)/n)+1e-4 {
			t.Errorf("delta %v: simulated acceptance %.4f, analytic %.4f", delta, got, accept)
		}
		if delta == 0 {
			for x := range want {
				if math.Abs(want[x]-float64(p[x])) > 1e-7 {
					t.Fatalf("delta 0 not lossless at %d", x)
				}
			}
		}
	}
	// More lenient (smaller delta > 0) never accepts less.
	out := make([]float64, len(p))
	prev := -1.0
	for _, delta := range []float64{1, 0.7, 0.3, 0.2, 0.05} {
		a := inducedDist(p, q, delta, out)
		if a < prev-1e-12 {
			t.Fatalf("acceptance fell from %v to %v at delta %v", prev, a, delta)
		}
		prev = a
	}
}

func TestBucketKL(t *testing.T) {
	r := rand.New(rand.NewPCG(3, 4))
	p, q := randomDist(r, 30, 1.5), randomDist(r, 30, 1.5)
	full := func(a, b []float32) float64 {
		var kl float64
		for i := range a {
			kl += float64(a[i]) * math.Log(float64(a[i])/float64(b[i]))
		}
		return kl
	}
	lp, qq := make([]float64, len(p)), make([]float64, len(p))
	for i := range p {
		lp[i], qq[i] = math.Log(float64(p[i])), float64(q[i])
	}
	// K = vocabulary: the exact KL.
	if got, want := bucketKL(lp, qq), full(p, q); math.Abs(got-want) > 1e-6 {
		t.Fatalf("full support: %v, want %v", got, want)
	}
	if got := bucketKL(lp, func() []float64 {
		v := make([]float64, len(p))
		for i := range p {
			v[i] = float64(p[i])
		}
		return v
	}()); got > 1e-7 {
		t.Fatalf("KL(p||p) = %v", got)
	}
	// Top 5 plus a tail bucket: a lower bound of the full KL, equal to the
	// KL of the coarse-grained distributions.
	order := make([]int, len(p))
	for i := range order {
		order[i] = i
	}
	slices.SortFunc(order, func(a, b int) int { return int(math.Copysign(1, float64(p[b]-p[a]))) })
	var lpK, qK []float64
	var pS, qS float64
	for _, i := range order[:5] {
		lpK, qK = append(lpK, lp[i]), append(qK, qq[i])
		pS, qS = pS+float64(p[i]), qS+qq[i]
	}
	want := (1 - pS) * math.Log((1-pS)/(1-qS))
	for j := range lpK {
		want += math.Exp(lpK[j]) * (lpK[j] - math.Log(qK[j]))
	}
	got := bucketKL(lpK, qK)
	if math.Abs(got-want) > 1e-9 || got > full(p, q)+1e-9 {
		t.Fatalf("top-5 bucket KL %v, want %v (full %v)", got, want, full(p, q))
	}
}

// scoreLenient at delta 0 gives KL(exact_T || policy_T), at temperature 1
// and at T != 1 (the reference rescaled by its stored logsumexp).
func TestScoreLenientDeltaZero(t *testing.T) {
	r := rand.New(rand.NewPCG(5, 6))
	const vocab, k = 40, 12
	for _, temp := range []float64{1, 0.7, 1.3} {
		logits := make([]float64, vocab)
		for i := range logits {
			logits[i] = 2 * r.NormFloat64()
		}
		// exact log-probs at T=1 and the record's top-k
		lse := func(scale float64) float64 {
			var m, s float64 = math.Inf(-1), 0
			for _, l := range logits {
				m = max(m, l*scale)
			}
			for _, l := range logits {
				s += math.Exp(l*scale - m)
			}
			return m + math.Log(s)
		}
		l1 := lse(1)
		lp1 := make([]float64, vocab)
		for i := range lp1 {
			lp1[i] = logits[i] - l1
		}
		order := make([]int, vocab)
		for i := range order {
			order[i] = i
		}
		slices.SortFunc(order, func(a, b int) int { return int(math.Copysign(1, lp1[b]-lp1[a])) })
		rec := refRecord{ids: make([]int32, k), lps: make([]float32, k)}
		for j := range k {
			rec.ids[j], rec.lps[j] = int32(order[j]), float32(lp1[order[j]])
		}
		// logsumexp(lp1 / T)
		var m, s float64 = math.Inf(-1), 0
		for _, l := range lp1 {
			m = max(m, l/temp)
		}
		for _, l := range lp1 {
			s += math.Exp(l/temp - m)
		}
		rec.lseT = float32(m + math.Log(s))

		p, q := randomDist(r, vocab, 1.5), randomDist(r, vocab, 1.5)
		deltas := []float64{0, 0.1, 0.5}
		got := scoreLenient(&rec, temp, p, q, deltas, make([]float64, vocab))
		// Up to float error: p and q are float32 and do not sum to exactly 1.
		if math.Abs(got.kl[0]-got.klT) > 1e-7*(1+got.klT) {
			t.Fatalf("T %v: delta 0 KL %v, policy KL %v", temp, got.kl[0], got.klT)
		}
		// klT by hand: exact_T on the top-k plus tail against p.
		lt := lse(1 / temp)
		var want, pS, qS float64
		for j := range k {
			e := logits[rec.ids[j]]/temp - lt
			want += math.Exp(e) * (e - math.Log(float64(p[rec.ids[j]])))
			pS += math.Exp(e)
			qS += float64(p[rec.ids[j]])
		}
		want += (1 - pS) * math.Log((1-pS)/(1-qS))
		if math.Abs(got.klT-want) > 1e-5 {
			t.Fatalf("T %v: KL_T %v, want %v", temp, got.klT, want)
		}
		if got.accept[1] < got.accept[0]-1e-12 || got.accept[1] < got.accept[2]-1e-12 {
			t.Fatalf("T %v: acceptance %v not monotone in delta", temp, got.accept)
		}
		// Without a draft p' = p at every delta.
		none := scoreLenient(&rec, temp, p, nil, deltas, make([]float64, vocab))
		for i := range deltas {
			if none.kl[i] != none.klT {
				t.Fatalf("no draft: KL %v at delta %v, want %v", none.kl[i], deltas[i], none.klT)
			}
		}
	}
}
