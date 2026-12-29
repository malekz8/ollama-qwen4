package mlxrunner

import (
	"math"

	"github.com/ollama/ollama/mlx"
	sampler "github.com/ollama/ollama/mlxrunner/sample"
)

// kktTargetOptRow solves the exact KKT KL-optimal emitted distribution for one
// sparse row:
//
//	r = argmax_r sum_x min(q(x), r(x)) - mu * KL(p || r)
//
// whose unique solution is r(x) = clip(q(x), mu*p(x)/nu, mu*p(x)/(nu-1)) on
// support(p), with nu found by 2-branch bisection. Smaller mu buys more
// acceptance at higher KLD; mu -> +inf recovers exact r = p (KL = 0).
func kktTargetOptRow(pOn, qOn []float64, mu float64, out []float64) {
	n := len(pOn)
	var s1 float64
	for i := range n {
		mp := mu * pOn[i]
		v := qOn[i]
		if mp > v {
			v = mp
		}
		s1 += v
	}
	if s1 <= 1.0 {
		// nu* in [mu, 1.0]: no upper-cap pole.
		lo, hi := mu*0.999999, 1.0
		for range 24 {
			mid := 0.5 * (lo + hi)
			inv := 1.0 / mid
			var s float64
			for i := range n {
				a := mu * pOn[i] * inv
				v := qOn[i]
				if a > v {
					v = a
				}
				s += v
			}
			if s > 1.0 {
				lo = mid
			} else {
				hi = mid
			}
		}
		inv := 2.0 / (lo + hi)
		var sum float64
		for i := range n {
			a := mu * pOn[i] * inv
			v := qOn[i]
			if a > v {
				v = a
			}
			out[i] = v
			sum += v
		}
		invSum := 1.0 / max(sum, 1e-300)
		for i := range n {
			out[i] *= invSum
		}
		return
	}
	// nu* = 1 + delta, delta in (0, mu]: log-bisect delta around the pole at nu=1+.
	loD := 1e-15
	hiD := max(mu*1.000001, 1e-6)
	for range 28 {
		dd := math.Sqrt(loD * hiD)
		ia := 1.0 / (1.0 + dd)
		ib := 1.0 / dd
		var s float64
		for i := range n {
			mp := mu * pOn[i]
			a, b := mp*ia, mp*ib
			v := qOn[i]
			if a > v {
				v = a
			}
			if b < v {
				v = b
			}
			s += v
		}
		if s > 1.0 {
			loD = dd
		} else {
			hiD = dd
		}
	}
	dd := math.Sqrt(loD * hiD)
	ia := 1.0 / (1.0 + dd)
	ib := 1.0 / dd
	var sum float64
	for i := range n {
		mp := mu * pOn[i]
		a, b := mp*ia, mp*ib
		v := qOn[i]
		if a > v {
			v = a
		}
		if b < v {
			v = b
		}
		out[i] = v
		sum += v
	}
	invSum := 1.0 / max(sum, 1e-300)
	for i := range n {
		out[i] *= invSum
	}
}

// kktSpeculative computes KKT KL-optimal acceptance probabilities [draftCount],
// exact sparse residual distributions [draftCount, K], and per-row KL(p||r)
// when the model sets SpecKLMu() > 0 or SpecKLTarget() > 0 and both
// distributions are sparse.
func (r *Runner) kktSpeculative(s *speculationSession, targetDist, draftDist sampler.Distribution, draftIDs []int32) (*mlx.Array, sampler.Distribution, []float64, bool) {
	mu := 0.0
	if m, ok := r.Model.(interface{ SpecKLMu() float64 }); ok {
		mu = m.SpecKLMu()
	}
	target := 0.0
	if m, ok := r.Model.(interface{ SpecKLTarget() float64 }); ok {
		target = m.SpecKLTarget()
	}
	if target > 0 {
		if s.stats.kktMuCur <= 0 {
			if mu > 0 {
				s.stats.kktMuCur = mu
			} else {
				s.stats.kktMuCur = 1.0
			}
			s.stats.kktKLEMA = target * 0.7
		}
		mu = s.stats.kktMuCur
	}
	if mu <= 0 || targetDist.IDs == nil || draftDist.IDs == nil {
		return nil, sampler.Distribution{}, nil, false
	}
	rows := len(draftIDs)
	if rows == 0 || targetDist.Probs.Dim(0) != rows || draftDist.Probs.Dim(0) != rows {
		return nil, sampler.Distribution{}, nil, false
	}
	kp := targetDist.IDs.Dim(1)
	kq := draftDist.IDs.Dim(1)
	if kp <= 0 || kq <= 0 {
		return nil, sampler.Distribution{}, nil, false
	}

	pIDsArr := targetDist.IDs
	if pIDsArr.DType() != mlx.DTypeInt32 {
		pIDsArr = pIDsArr.AsType(mlx.DTypeInt32)
	}
	pProbsArr := targetDist.Probs
	if pProbsArr.DType() != mlx.DTypeFloat32 {
		pProbsArr = pProbsArr.AsType(mlx.DTypeFloat32)
	}
	qIDsArr := draftDist.IDs
	if qIDsArr.DType() != mlx.DTypeInt32 {
		qIDsArr = qIDsArr.AsType(mlx.DTypeInt32)
	}
	qProbsArr := draftDist.Probs
	if qProbsArr.DType() != mlx.DTypeFloat32 {
		qProbsArr = qProbsArr.AsType(mlx.DTypeFloat32)
	}
	mlx.Eval(pIDsArr, pProbsArr, qIDsArr, qProbsArr)
	pIDs, pProbs := pIDsArr.Ints(), pProbsArr.Floats()
	qIDs, qProbs := qIDsArr.Ints(), qProbsArr.Floats()

	acceptP := make([]float32, rows)
	resProbs := make([]float32, rows*kp)
	rowKLs := make([]float64, rows)

	pOn := make([]float64, 0, kp)
	qOn := make([]float64, 0, kp)
	posMap := make([]int, 0, kp)
	rOn := make([]float64, kp)

	for row := range rows {
		pRowIDs := pIDs[row*kp : (row+1)*kp]
		pRowPr := pProbs[row*kp : (row+1)*kp]
		qRowIDs := qIDs[row*kq : (row+1)*kq]
		qRowPr := qProbs[row*kq : (row+1)*kq]
		di := draftIDs[row]

		pOn = pOn[:0]
		qOn = qOn[:0]
		posMap = posMap[:0]
		var pSum float64
		for j := range kp {
			w := float64(pRowPr[j])
			if w > 0 {
				pOn = append(pOn, w)
				qOn = append(qOn, 0)
				posMap = append(posMap, j)
				pSum += w
			}
		}
		if len(pOn) == 0 {
			acceptP[row] = 0
			continue
		}
		if pSum > 0 && math.Abs(pSum-1.0) > 1e-6 {
			inv := 1.0 / pSum
			for i := range pOn {
				pOn[i] *= inv
			}
		}

		// Match q onto p's active support and find q(d_i).
		var qd float64
		for j := range kq {
			qw := float64(qRowPr[j])
			if qw <= 0 {
				continue
			}
			tid := qRowIDs[j]
			if tid == di {
				qd += qw
			}
			for i, idx := range posMap {
				if pRowIDs[idx] == tid {
					qOn[i] += qw
					break
				}
			}
		}

		// Solve KKT optimal r on support(p).
		kktTargetOptRow(pOn, qOn, mu, rOn[:len(pOn)])

		var kl float64
		for i := range pOn {
			rv := rOn[i]
			if rv < 1e-300 {
				rv = 1e-300
			}
			kl += pOn[i] * (math.Log(pOn[i]) - math.Log(rv))
		}
		if kl > 0 {
			rowKLs[row] = kl
		}

		var rd float64
		for i, idx := range posMap {
			if pRowIDs[idx] == di {
				rd = rOn[i]
				break
			}
		}
		if qd > 0 {
			ap := rd / qd
			if ap > 1.0 {
				ap = 1.0
			}
			acceptP[row] = float32(ap)
		}

		// Exact residual proportional to max(0, r - q); fallback to r if sum == 0.
		var rSum float64
		for i := range pOn {
			diff := rOn[i] - qOn[i]
			if diff > 0 {
				rSum += diff
			}
		}
		outRow := resProbs[row*kp : (row+1)*kp]
		if rSum > 0 {
			inv := 1.0 / rSum
			for i, idx := range posMap {
				if diff := rOn[i] - qOn[i]; diff > 0 {
					outRow[idx] = float32(diff * inv)
				}
			}
		} else {
			for i, idx := range posMap {
				outRow[idx] = float32(rOn[i])
			}
		}
	}

	return mlx.FromValues(acceptP, rows), sampler.Distribution{
		IDs:   targetDist.IDs,
		Probs: mlx.FromValues(resProbs, rows, kp),
	}, rowKLs, true
}
