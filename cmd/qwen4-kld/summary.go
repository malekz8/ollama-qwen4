package main

import (
	"fmt"
	"io"
	"strings"

	"github.com/ollama/ollama/mlxrunner/model/qwen4_exp"
)

// printSummary writes the per-policy tables: KLD, agreement, NLL, cache
// counters and speed, with the additive estimate of the total KLD against
// bf16; then the verify-block and the lenient tables when present.
func printSummary(w io.Writer, results []qwen4_exp.PolicyResult, bf16 float64) {
	if len(results) == 0 {
		return
	}
	fmt.Fprintf(w, "\n%-34s %9s %9s %7s %8s %9s %8s %8s %6s %8s %13s\n",
		"policy", "kld_mean", "kld_p99", "top1", "nll", "dNLL", "miss/t", "drop/t", "hit", "ms/tok", "total_vs_bf16")
	for _, r := range results {
		name := r.Policy
		if r.Reference {
			name += " (reference)"
		}
		fmt.Fprintf(w, "%-34s %9.4g %9.4g %7.4f %8.4f %+9.4f %8.1f %8.1f %6.3f %8.1f %13s\n",
			name, r.KLDMean, r.KLDP99, r.Top1Agree, r.NLL, r.NLLDelta, r.MissesPerToken, r.DroppedPerToken, r.HitRate, r.MsPerToken,
			fmt.Sprintf("≈ %.4g", bf16+r.KLDMean))
	}
	r := results[0]
	fmt.Fprintf(w, "%d positions, reference top-%d (mean tail mass %.2g), budget %.0f MB (%d slots)\n", r.Positions, r.RefTopK, r.RefTailMass, r.BudgetMB, r.Slots)
	fmt.Fprintf(w, "KLD in nats, KL(exact || policy) over the reference top-K plus a tail bucket (a lower bound of the full KL).\n")
	fmt.Fprintf(w, "total_vs_bf16 ≈ %.4g + kld_mean is an ADDITIVE ESTIMATE (%.4g = -bf16-kld, the exact 4-bit model vs bf16); KL does not add exactly.\n", bf16, bf16)

	verify := false
	for _, r := range results {
		verify = verify || r.VerifyForwards > 0
	}
	if verify {
		fmt.Fprintf(w, "\n%-34s %9s %9s %9s %10s %9s %11s\n", "verify-block policy", "kld_all", "kld_kept", "rough", "ms/verify", "kept/fwd", "ms/kepttok")
		for _, r := range results {
			if r.VerifyForwards == 0 {
				continue
			}
			fmt.Fprintf(w, "%-34s %9.4g %9.4g %8.1f%% %10.1f %9.2f %11.1f\n", r.Policy, r.KLDMean, r.KLDKeptMean, 100*r.RoughRowFrac, r.MsPerVerify, r.KeptPerVerify, r.MsPerKeptToken)
		}
		fmt.Fprintln(w, "all drafts accepted (teacher-forced): kld_all = every row; kld_kept = rows before the first rough row; ms/kepttok = the ideal per-token time at full acceptance")
	}

	if len(r.Lenient) == 0 {
		return
	}
	var head strings.Builder
	for _, l := range r.Lenient {
		fmt.Fprintf(&head, " %20s", fmt.Sprintf("d=%g kld (accept)", l.Delta))
	}
	fmt.Fprintf(w, "\n%-34s %6s %9s%s\n", "lenient (MTP depth 1)", "T", "kld_T", head.String())
	for _, r := range results {
		if len(r.Lenient) == 0 {
			continue
		}
		var row strings.Builder
		for _, l := range r.Lenient {
			fmt.Fprintf(&row, " %20s", fmt.Sprintf("%.4g (%.3f)", l.KLDMean, l.Accept))
		}
		fmt.Fprintf(w, "%-34s %6.2f %9.4g%s\n", r.Policy, r.Temperature, r.KLDTMean, row.String())
	}
	fmt.Fprintf(w, "kld = KL(exact_T || p'), p' the one-token output of a depth-1 speculative step (MTP draft, lenient delta, residual on rejection) on the policy;\n")
	fmt.Fprintf(w, "d=0 is standard rejection sampling (lossless: equals kld_T up to float error, worst position %.2g); accept = expected depth-1 acceptance.\n", maxLossless(results))
	fmt.Fprintf(w, "total_vs_bf16 ≈ %.4g + kld per delta (additive estimate).\n", bf16)
}

func maxLossless(results []qwen4_exp.PolicyResult) float64 {
	m := 0.0
	for _, r := range results {
		m = max(m, r.LosslessErr)
	}
	return m
}
