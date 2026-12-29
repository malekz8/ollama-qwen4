package qwen4_exp

import (
	"fmt"
	"math"
	"strconv"
	"strings"
)

// SSD-aware speculative verification (draft rows), ported from inkling2's
// expert_draft_rows.go.
//
// An MTP verify forward runs the last accepted token (row 0) and the
// drafted tokens (rows 1..k) in one batch. With the SSD expert cache every
// row routes to its own top-k, so draft rows pull extra experts off the SSD
// (real weights, 1000 MB, exact: 133 ms per plain step, 184-211 ms per
// verify step with one draft).
//
// In threshold mode with the policy on, row 0 keeps the threshold rule
// unchanged, and a draft row uses an expert the threshold rule would read
// only if it is resident, already read for this visit by an earlier row, or
// weighs at least Tau. The routing mass a draft row drops beyond what the
// threshold rule drops is its extra mass; a row whose mean extra mass per
// visit exceeds RoughMass is rough, and the runner stops accepting at the
// first rough row (mlxrunner acceptDrafts), so no rough row's output or
// cache entry is kept. Exact mode never applies the policy: its verify rows
// are exact, so greedy speculative decoding gives the plain greedy output.
//
// inkling2's shipped default: on, tau 0.15, rough mass 0.2, share off.
// OLLAMA_QWEN4_DRAFT_TAU=off makes threshold verify rows plain threshold rows.
type draftRowPolicy struct {
	On bool
	// Tau: a draft row reads an expert that no earlier row reads only if its
	// normalized weight is >= Tau (>= 1: never).
	Tau float64
	// TauStep: optional per-depth increment for deeper speculative rows:
	// draft row r >= 1 uses min(1, Tau + (r-1)*TauStep). 0: constant Tau.
	TauStep float64
	// RoughMass: the mean extra dropped mass per visit above which a draft
	// row is rough (0: any extra drop is rough).
	RoughMass float64
	// Share > 0: a draft row also drops a resident expert that no earlier
	// row of the visit uses unless its weight is >= Share. 0: off.
	Share float64
}

const (
	envDraftTau     = "OLLAMA_QWEN4_DRAFT_TAU"
	envDraftTauStep = "OLLAMA_QWEN4_DRAFT_TAU_STEP"
	envDraftRough   = "OLLAMA_QWEN4_DRAFT_ROUGH"
	envDraftShare   = "OLLAMA_QWEN4_DRAFT_SHARE"

	defaultDraftTau   = 0.15
	defaultDraftRough = 0.2
)

var defaultDraftRowPolicy = draftRowPolicy{On: true, Tau: defaultDraftTau, RoughMass: defaultDraftRough}

func (p draftRowPolicy) String() string {
	if !p.On {
		return "off"
	}
	s := "tau:" + strconv.FormatFloat(p.Tau, 'g', -1, 64) + ":rough:" + strconv.FormatFloat(p.RoughMass, 'g', -1, 64)
	if p.TauStep > 0 {
		s += ":step:" + strconv.FormatFloat(p.TauStep, 'g', -1, 64)
	}
	if p.Share > 0 {
		s += ":share:" + strconv.FormatFloat(p.Share, 'g', -1, 64)
	}
	return s
}

func (p draftRowPolicy) forRow(row int) draftRowPolicy {
	if p.TauStep > 0 && row > 1 {
		p.Tau = min(1.0, p.Tau+float64(row-1)*p.TauStep)
	}
	return p
}

// parseDraftRowPolicy reads tau ("off", "" for the default, or a number
// >= 0), rough ("" or a number >= 0) and share ("", "off" or a number in
// [0, 1]).
func parseDraftRowPolicy(tau, rough, share string) (draftRowPolicy, error) {
	tau, rough, share = strings.TrimSpace(tau), strings.TrimSpace(rough), strings.TrimSpace(share)
	if strings.EqualFold(tau, "off") {
		return draftRowPolicy{}, nil
	}
	p := defaultDraftRowPolicy
	if tau != "" {
		v, err := strconv.ParseFloat(tau, 64)
		if err != nil || math.IsNaN(v) || v < 0 {
			return p, fmt.Errorf("%s=%q: want off or a number >= 0", envDraftTau, tau)
		}
		p.Tau = v
	}
	if rough != "" {
		v, err := strconv.ParseFloat(rough, 64)
		if err != nil || math.IsNaN(v) || v < 0 {
			return p, fmt.Errorf("%s=%q: want a number >= 0", envDraftRough, rough)
		}
		p.RoughMass = v
	}
	if share != "" && !strings.EqualFold(share, "off") {
		v, err := strconv.ParseFloat(share, 64)
		if err != nil || math.IsNaN(v) || v < 0 || v > 1 {
			return p, fmt.Errorf("%s=%q: want off or a number in [0, 1]", envDraftShare, share)
		}
		p.Share = v
	}
	return p, nil
}

func draftRowPolicyFrom(getenv func(string) string) (draftRowPolicy, error) {
	p, err := parseDraftRowPolicy(getenv(envDraftTau), getenv(envDraftRough), getenv(envDraftShare))
	if err != nil || !p.On {
		return p, err
	}
	if step := strings.TrimSpace(getenv(envDraftTauStep)); step != "" && !strings.EqualFold(step, "off") {
		v, err := strconv.ParseFloat(step, 64)
		if err != nil || math.IsNaN(v) || v < 0 || v > 1 {
			return p, fmt.Errorf("%s=%q: want off or a number in [0, 1]", envDraftTauStep, step)
		}
		p.TauStep = v
	}
	return p, nil
}

// verifyState is one verify forward's per-row bookkeeping.
type verifyState struct {
	pending          bool      // BeginVerify was called: the next forward is a verify forward
	on               bool      // the running forward is a verify forward with the policy on
	extra            []float64 // per row: extra dropped mass, summed over visits
	visits           int       // visits of the running forward that applied the policy
	pendingSecondary []bool    // staged by SetSecondaryTreeRows for the next verify forward
	secondary        []bool    // active secondary tree branch rows (Tau forced to 1.0 -> 0 extra SSD reads)
}

// SetSecondaryTreeRows marks which rows of the next verify forward are secondary
// tree branches: they may only reuse experts that are already resident or already
// queued by the primary spine (0 extra SSD reads), while still reporting their
// extra dropped mass through RoughRows().
func (m *Model) SetSecondaryTreeRows(secondary []bool) {
	if m.experts != nil {
		if len(secondary) == 0 {
			m.experts.verify.pendingSecondary = nil
		} else {
			m.experts.verify.pendingSecondary = append([]bool(nil), secondary...)
		}
	}
}

// rowPolicy returns the effective draft-row policy for row in the active verify
// forward. Secondary tree branch rows force Tau = 1.0 so they strictly incur
// zero extra SSD reads while still tracking extra dropped mass for RoughRows().
func (v *verifyState) rowPolicy(p draftRowPolicy, row int) draftRowPolicy {
	if row > 0 && row < len(v.secondary) && v.secondary[row] {
		p.Tau = 1.0
		p.TauStep = 0
		return p
	}
	return p.forRow(row)
}

// beginForward starts a forward of rows token rows per sequence.
func (v *verifyState) beginForward(policy draftRowPolicy, mode expertMode, seqs, rows int) {
	v.on = v.pending && policy.On && mode == expertModeThreshold && seqs == 1 && rows > 1
	v.pending = false
	v.visits = 0
	if v.on {
		v.extra = make([]float64, rows)
		if len(v.pendingSecondary) == rows {
			v.secondary = v.pendingSecondary
		} else {
			v.secondary = nil
		}
	} else {
		v.extra = nil
		v.secondary = nil
	}
	v.pendingSecondary = nil
}

// rough reports, per row, whether the row's mean extra dropped mass per
// visit exceeds the policy's limit. Row 0 is never rough. nil when the last
// forward was not a verify forward with the policy on.
func (v *verifyState) rough(policy draftRowPolicy) []bool {
	if v.extra == nil {
		return nil
	}
	out := make([]bool, len(v.extra))
	for r := 1; r < len(v.extra); r++ {
		out[r] = v.extra[r]/float64(max(v.visits, 1)) > policy.RoughMass
	}
	return out
}

// draftKeep applies the policy to one draft row of a visit: base holds what
// the threshold rule keeps, resident which chosen experts are resident,
// loaded the experts earlier rows read for this visit and used every expert
// earlier rows keep. It writes the row's keep flags and returns its extra
// dropped mass (normalized weights).
func draftKeep(p draftRowPolicy, ids []int32, norm []float64, resident, base []bool, loaded, used map[int32]bool, keep []bool) float64 {
	var extra float64
	for j, id := range ids {
		switch {
		case !base[j]:
			keep[j] = false // the threshold rule drops it anyway
		case p.Share > 0 && resident[j] && !used[id] && norm[j] < p.Share:
			keep[j] = false
			extra += norm[j]
		case resident[j] || loaded[id]:
			keep[j] = true
		case p.Tau < 1 && norm[j] >= p.Tau:
			keep[j] = true
		default:
			keep[j] = false
			extra += norm[j]
		}
	}
	return extra
}

// fetchTau is the weight a missing expert of a visit's row must reach to
// be read (0: every one): the threshold tau, raised to the draft-row tau on
// a verify forward's draft rows, and 1.0 (resident/already-queued only, zero
// extra SSD reads) on secondary tree branch rows.
func (c *expertCache) fetchTau(row int) float64 {
	if c.cfg.Mode != expertModeThreshold {
		return 0
	}
	if row > 0 && row < len(c.verify.secondary) && c.verify.secondary[row] {
		return 1.0
	}
	tau := c.cfg.Tau
	if row > 0 && c.verify.on {
		tau = max(tau, c.cfg.DraftRows.forRow(row).Tau)
	}
	return tau
}

// mlxrunner's verifyRowReporter: acceptDrafts marks verify forwards and
// stops accepting at the first rough row.
var _ interface {
	BeginVerify()
	RoughRows() []bool
} = (*Model)(nil)

// BeginVerify marks the next forward as a speculative verify forward (row
// 0 the last accepted token, rows 1.. drafts). It changes nothing unless the
// cache runs in threshold mode with the draft-row policy on.
func (m *Model) BeginVerify() {
	if m.experts != nil {
		m.experts.verify.pending = true
	}
}

// RoughRows reports which rows of the last verify forward are rough (see
// draftRowPolicy); nil when the policy did not run.
func (m *Model) RoughRows() []bool {
	if m.experts == nil {
		return nil
	}
	return m.experts.verify.rough(m.experts.cfg.DraftRows)
}
