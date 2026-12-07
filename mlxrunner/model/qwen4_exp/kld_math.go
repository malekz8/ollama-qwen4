package qwen4_exp

import "math"

// KL math of the KLD tool (cmd/qwen4-kld).
//
// Top-K support plus a tail bucket. The reference keeps, per position, the
// exact model's K most likely tokens S and their log-probabilities; every
// distribution is compared on S plus one bucket holding the rest of the
// vocabulary:
//
//	KL(p || q) ~ sum_{i in S} p_i log(p_i / q_i) + p_tail log(p_tail / q_tail)
//
// By the log-sum inequality this is a lower bound of the full-vocabulary KL
// and equals it when K is the vocabulary (inkling-kld's method).

// bucketKL is the top-K-plus-tail KL from reference log-probabilities lp
// (on S) to model probabilities q (on S, same order). Both tails are one
// minus the mass on S; a model probability of 0 counts as 1e-30.
func bucketKL(lp []float64, q []float64) float64 {
	var kl, pMass, qMass float64
	for j, l := range lp {
		p := math.Exp(l)
		kl += p * (l - math.Log(max(q[j], 1e-30)))
		pMass += p
		qMass += q[j]
	}
	if pt := 1 - pMass; pt > 1e-9 {
		kl += pt * (math.Log(pt) - math.Log(max(1-qMass, 1e-30)))
	}
	return max(kl, 0)
}

// refKLD is inkling-kld's KL(exact || policy) at temperature 1 from the
// stored float32 log-probabilities: identical distributions give exactly 0.
func refKLD(rec *refRecord, lq []float32) float64 {
	var kld, pMass, qMass float64
	for j, lpv := range rec.lps {
		p := math.Exp(float64(lpv))
		kld += p * (float64(lpv) - float64(lq[j]))
		pMass += p
		qMass += math.Exp(float64(lq[j]))
	}
	if pt := 1 - pMass; pt > 1e-9 {
		kld += pt * (math.Log(pt) - math.Log(max(1-qMass, 1e-30)))
	}
	return max(kld, 0)
}

// Lenient speculative acceptance, the one-token output distribution.
//
// mlxrunner's verify step (speculate.go acceptDrafts) with one draft token,
// sampled decoding at temperature T, no penalties, top_k/top_p off:
//
//   - the draft d is drawn from q, the draft head's distribution after the
//     same sampler transforms as the target (softmax of its logits / T);
//   - it is accepted when Bernoulli(min(1, p(d)/q(d))) says so
//     (sampleAcceptedMask) OR, with OLLAMA_SPEC_LENIENT=delta > 0, when
//     p(d) >= delta * max_x p(x) (lenientMask compares log p_T scores:
//     best - chosen <= -log delta). The two masks are OR-ed;
//   - on rejection the token comes from the residual norm(max(0, p - q))
//     (Distribution.ResidualAgainst), whichever rule rejected.
//
// The induced output distribution is therefore
//
//	p'(x) = q(x) a(x) + R r(x),   a(x) = 1 if lenient(x) else min(1, p(x)/q(x)),
//	R = sum_d q(d) (1 - a(d)),    r = max(0, p - q) / sum max(0, p - q).
//
// Delta 0 means lenient off (the runner's OLLAMA_SPEC_LENIENT=0): then
// q a = min(p, q) and R = sum max(0, q - p) = sum max(0, p - q), so p' = p
// (standard speculative sampling is lossless).
//
// What the tool's lenient KLD assumes (cmd/qwen4-kld -lenient):
//   - one draft token per step (depth 1), drafted teacher-forced: the MTP
//     draft caches hold the true tokens' pairs, as after every accepted
//     round; deeper drafts (chained MTP steps, earlier rejections) are not
//     modelled, and in -block runs each row still gets its depth-1 draft;
//   - sampled decoding at -temp with no top_k / top_p / min_p, penalties or
//     think bias (the model's top_k 20 / top_p 0.95 are off), so p and q are
//     plain softmaxes of the policy's and the head's logits over the whole
//     vocabulary; greedy decoding (T = 0) is not covered;
//   - p' is computed exactly on the full vocabulary in float64 from float32
//     p and q; only the final KL is taken over the reference's top-K plus a
//     tail bucket (exact_T on S is the stored log-probs rescaled by the
//     stored logsumexp(lp / T), so it is exact on S at any T);
//   - a window's first scored position has no draft when nothing precedes
//     it (prefill 0): there p' = p;
//   - a p'(x) of 0 counts as 1e-30 (finite, large KL), which only happens
//     when the lenient rule takes all of the draft's mass and q(x) = 0.

// inducedDist writes p' for target p and draft q (full distributions over
// the same tokens) into out and returns the acceptance probability
// sum_d q(d) a(d).
func inducedDist(p, q []float32, delta float64, out []float64) (accept float64) {
	return inducedDistSlack(p, q, delta, 0, out)
}

// Slack acceptance (OLLAMA_QWEN4_SPEC_SLACK=eps): a(x) = min(1, (1+eps) p(x)/q(x)),
// i.e. the standard rule with each token's accepted mass capped at (1+eps) p(x)
// instead of p(x). The residual max(0, p - q a) equals max(0, p - q), so the
// runner's rejection step is unchanged. Extra accepted mass m(x) <= eps p(x)
// costs KL ~ m^2 / (2 p): spreading it in proportion to p is the cheapest way
// (to second order) to buy acceptance, unlike lenient's all-or-nothing a = 1.
// Under greedy decoding p is a point mass and slack changes nothing.
func inducedDistSlack(p, q []float32, delta, slack float64, out []float64) (accept float64) {
	var maxP float64
	for _, v := range p {
		maxP = max(maxP, float64(v))
	}
	lenient := delta > 0
	threshold := delta * maxP
	var rejected, resid float64
	for x := range p {
		px, qx := float64(p[x]), float64(q[x])
		var a float64
		switch {
		case lenient && px >= threshold:
			a = 1
		case qx > 0:
			a = min(1, (1+slack)*px/qx)
		}
		out[x] = qx * a
		accept += qx * a
		rejected += qx * (1 - a)
		resid += max(0, px-qx)
	}
	if rejected <= 0 {
		return accept
	}
	if resid <= 0 {
		// p == q up to rounding: nothing to reject in exact arithmetic; keep
		// the mass on p rather than lose it.
		for x := range p {
			out[x] += rejected * float64(p[x])
		}
		return accept
	}
	scale := rejected / resid
	for x := range p {
		if d := float64(p[x]) - float64(q[x]); d > 0 {
			out[x] += scale * d
		}
	}
	return accept
}

// lenientScore holds one position's lenient results: KL from the exact
// model at temperature T to the policy itself and to its induced output
// distribution at each delta, and each delta's acceptance probability.
type lenientScore struct {
	klT    float64
	kl     []float64
	accept []float64
}

// scoreLenient computes a position's lenient KLs from the reference record
// at temperature t (its log-probabilities on S rescaled: lp/t - lseT) to the
// policy's target p and draft q at temperature t (full distributions; q nil
// when the position has no draft, then p' = p). buf is scratch of p's size.
func scoreLenient(rec *refRecord, t float64, p, q []float32, deltas []float64, buf []float64) lenientScore {
	variants := make([]lenientVariant, len(deltas))
	for i, d := range deltas {
		variants[i] = lenientVariant{Delta: d}
	}
	return scoreLenientVariants(rec, t, p, q, variants, buf)
}

// lenientVariant is one acceptance rule: lenient delta (0: off) and slack eps
// (0: off).
type lenientVariant struct{ Delta, Slack float64 }

func scoreLenientVariants(rec *refRecord, t float64, p, q []float32, variants []lenientVariant, buf []float64) lenientScore {
	deltas := variants
	lp := make([]float64, len(rec.ids))
	for j, l := range rec.lps {
		lp[j] = float64(l)/t - float64(rec.lseT)
	}
	onS := make([]float64, len(rec.ids))
	for j, id := range rec.ids {
		onS[j] = float64(p[id])
	}
	s := lenientScore{klT: bucketKL(lp, onS), kl: make([]float64, len(deltas)), accept: make([]float64, len(deltas))}
	for i, v := range deltas {
		if q == nil {
			s.kl[i] = s.klT
			continue
		}
		s.accept[i] = inducedDistSlack(p, q, v.Delta, v.Slack, buf)
		for j, id := range rec.ids {
			onS[j] = buf[id]
		}
		s.kl[i] = bucketKL(lp, onS)
	}
	return s
}
