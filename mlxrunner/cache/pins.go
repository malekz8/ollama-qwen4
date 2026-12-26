package cache

import (
	"log/slog"
	"slices"
	"sort"

	"github.com/ollama/ollama/mlx"
)

// PinStep classifies one token of a sequence: given the state after the
// previous token (0 at the start) it returns the state after this token and
// whether this token is pinned (kept bf16 by tiered caches whatever its age).
type PinStep func(state uint8, id int32) (next uint8, pinned bool)

// Pins is the set of pinned positions of one sequence, shared by that
// sequence's tiered caches. The model feeds it each forward's token ids
// (Observe) before the caches update; the ids are read back lazily, when a
// demotion first needs them or once a later forward starts (ResolveSettled),
// so observing does not synchronize a pipelined decode.
//
// It stores the classifier state after every position, so a rewind to o
// (Truncate, called by the caches' Restore) resumes from the state at o.
// With Max > 0 only the newest Max pinned tokens are pinned: older ones
// become demotable (logged once).
type Pins struct {
	step PinStep
	max  int

	states  []uint8   // state after each classified position
	spans   []pinSpan // pinned positions among the classified ones, merged
	total   int       // pinned tokens in spans
	pending []pendingIDs
	scope   *mlx.Scope

	cutoff      int // positions below are not pinned (budget)
	cutoffDirty bool
	logged      bool

	// last is the newest checkpoint, shared by the sequence's caches that
	// capture at the same offset while nothing changed (gen).
	last    *pinCheckpoint
	lastGen int
	gen     int
}

type pinSpan struct{ start, end int }

// pendingIDs are the first n ids of a forward starting at start, not read
// back yet.
type pendingIDs struct {
	start, n int
	ids      *mlx.Array
}

// NewPins makes an empty pin set; max <= 0 means no budget.
func NewPins(step PinStep, max int) *Pins {
	return &Pins{step: step, max: max, scope: mlx.NewScope()}
}

// Max returns the budget (0: none).
func (p *Pins) Max() int { return max(p.max, 0) }

// end is the next position Observe expects.
func (p *Pins) end() int {
	if n := len(p.pending); n > 0 {
		return p.pending[n-1].start + p.pending[n-1].n
	}
	return len(p.states)
}

// Observe records the first n token ids of ids (any shape, int32, may be
// lazy) at positions [offset, offset+n). An offset below the recorded end
// rewinds first; one above it marks the gap unpinned.
func (p *Pins) Observe(offset int, ids *mlx.Array, n int) {
	if n <= 0 {
		return
	}
	if offset < p.end() {
		p.Truncate(offset)
	}
	if offset > p.end() {
		p.resolve(p.end())
		for len(p.states) < offset {
			p.states = append(p.states, 0)
		}
	}
	flat := ids.Reshape(-1)
	p.scope.Attach(flat)
	p.pending = append(p.pending, pendingIDs{start: offset, n: n, ids: flat})
	p.gen++
}

// ResolveSettled reads back every observed forward but the newest.
func (p *Pins) ResolveSettled() {
	if n := len(p.pending); n > 1 {
		p.resolve(p.pending[n-1].start)
	}
}

// resolve classifies pending ids until positions below upTo are known (or
// nothing is pending).
func (p *Pins) resolve(upTo int) {
	for len(p.pending) > 0 && len(p.states) < upTo {
		e := p.pending[0]
		p.pending = p.pending[1:]
		ids := e.ids.Ints()
		p.scope.Discard(e.ids)
		for _, id := range ids[:e.n] {
			p.classify(id)
		}
	}
}

func (p *Pins) classify(id int32) {
	p.gen++
	var prev uint8
	if n := len(p.states); n > 0 {
		prev = p.states[n-1]
	}
	next, pinned := p.step(prev, id)
	pos := len(p.states)
	p.states = append(p.states, next)
	if !pinned {
		return
	}
	if k := len(p.spans); k > 0 && p.spans[k-1].end == pos {
		p.spans[k-1].end++
	} else {
		p.spans = append(p.spans, pinSpan{pos, pos + 1})
	}
	p.total++
	p.cutoffDirty = true
}

// Truncate forgets positions at or after o.
//
// Checkpoints share the states and spans arrays, so Truncate never writes
// into them: it clips states (the next append reallocates) and copies spans.
func (p *Pins) Truncate(o int) {
	if o < 0 {
		o = 0
	}
	if o >= p.end() {
		return
	}
	p.gen++
	if o >= len(p.states) {
		keep := p.pending[:0]
		for _, e := range p.pending {
			if e.start >= o {
				p.scope.Discard(e.ids)
				continue
			}
			e.n = min(e.n, o-e.start)
			keep = append(keep, e)
		}
		p.pending = keep
		return
	}
	for _, e := range p.pending {
		p.scope.Discard(e.ids)
	}
	p.pending = nil
	p.states = slices.Clip(p.states[:o])
	p.spans, p.total = clipSpans(p.spans, o)
	p.cutoffDirty = true
}

// clipSpans returns a new array of the spans below o, cut at o, and their
// token count.
func clipSpans(spans []pinSpan, o int) ([]pinSpan, int) {
	var out []pinSpan
	total := 0
	for _, s := range spans {
		if s.start >= o {
			break
		}
		s.end = min(s.end, o)
		out = append(out, s)
		total += s.end - s.start
	}
	return out, total
}

// pinCheckpoint is a Pins state at end, held by tiered-cache snapshots. It
// shares the classified states and spans with the Pins it came from (which
// only appends beyond them or copies; see Truncate) and holds its own
// handles on the ids not read back yet, so capturing never synchronizes.
type pinCheckpoint struct {
	end     int
	states  []uint8   // classified states, len <= end, capacity clipped
	spans   []pinSpan // may extend past len(states); restore clips them
	pending []pendingIDs
	scope   *mlx.Scope
	refs    int
}

// checkpoint returns the state at o (at most the observed end). The
// sequence's caches share one checkpoint per offset.
func (p *Pins) checkpoint(o int) *pinCheckpoint {
	o = min(o, p.end())
	if l := p.last; l != nil && l.refs > 0 && l.end == o && p.lastGen == p.gen {
		l.refs++
		return l
	}
	n := min(len(p.states), o)
	ck := &pinCheckpoint{end: o, states: p.states[:n:n], spans: p.spans[:len(p.spans):len(p.spans)], scope: mlx.NewScope(), refs: 1}
	for _, e := range p.pending {
		if e.start >= o {
			break
		}
		ids := e.ids.Clone()
		ck.scope.Attach(ids)
		ck.pending = append(ck.pending, pendingIDs{start: e.start, n: min(e.n, o-e.start), ids: ids})
	}
	p.last, p.lastGen = ck, p.gen
	return ck
}

func (ck *pinCheckpoint) release() {
	if ck.refs--; ck.refs == 0 {
		ck.scope.Close()
		ck.pending = nil
	}
}

// clip returns an independent checkpoint truncated to offset o (used when
// splitting a whole-state tiered snapshot at an earlier trie boundary).
func (ck *pinCheckpoint) clip(o int) *pinCheckpoint {
	if ck == nil {
		return nil
	}
	o = min(max(o, 0), ck.end)
	n := min(len(ck.states), o)
	spans, _ := clipSpans(ck.spans, n)
	out := &pinCheckpoint{
		end:    o,
		states: ck.states[:n:n],
		spans:  spans,
		scope:  mlx.NewScope(),
		refs:   1,
	}
	for _, e := range ck.pending {
		if e.start >= o {
			break
		}
		ids := e.ids.Clone()
		out.scope.Attach(ids)
		out.pending = append(out.pending, pendingIDs{start: e.start, n: min(e.n, o-e.start), ids: ids})
	}
	return out
}

// restore replaces the state with ck's (another sequence's checkpoint
// included).
func (p *Pins) restore(ck *pinCheckpoint) {
	for _, e := range p.pending {
		p.scope.Discard(e.ids)
	}
	p.pending = nil
	p.states = ck.states
	p.spans, p.total = clipSpans(ck.spans, len(ck.states))
	for _, e := range ck.pending {
		ids := e.ids.Clone()
		p.scope.Attach(ids)
		p.pending = append(p.pending, pendingIDs{start: e.start, n: e.n, ids: ids})
	}
	p.cutoffDirty = true
	p.gen++
}

// State returns the classifier state after position pos-1 (0 for pos 0),
// reading back pending ids if needed; ok is false beyond the observed end.
func (p *Pins) State(pos int) (state uint8, ok bool) {
	p.resolve(pos)
	if pos > len(p.states) {
		return 0, false
	}
	if pos == 0 {
		return 0, true
	}
	return p.states[pos-1], true
}

// Count returns the pinned tokens, before and after the budget.
func (p *Pins) Count() (marked, pinned int) {
	p.resolve(p.end())
	return p.total, p.total - p.pinnedBelow(p.budgetCutoff())
}

func (p *Pins) pinnedBelow(pos int) int {
	n := 0
	for _, s := range p.spans {
		if s.start >= pos {
			break
		}
		n += min(s.end, pos) - s.start
	}
	return n
}

// budgetCutoff is the position below which pinned tokens exceed the budget.
func (p *Pins) budgetCutoff() int {
	if !p.cutoffDirty {
		return p.cutoff
	}
	p.cutoffDirty = false
	p.cutoff = 0
	if p.max <= 0 || p.total <= p.max {
		return 0
	}
	left := p.max
	for i := len(p.spans) - 1; i >= 0; i-- {
		s := p.spans[i]
		if n := s.end - s.start; n < left {
			left -= n
			continue
		}
		p.cutoff = s.end - left
		break
	}
	if !p.logged {
		p.logged = true
		slog.Info("inkling KV pins: budget reached, oldest pinned tokens become demotable", "budget", p.max, "pinned", p.total)
	}
	return p.cutoff
}

// Run reports whether pos is pinned and where that status ends, capped at
// limit (> pos). Positions not observed yet are unpinned.
func (p *Pins) Run(pos, limit int) (pinned bool, end int) {
	p.resolve(limit)
	cutoff := p.budgetCutoff()
	lo := max(pos, cutoff)
	i := sort.Search(len(p.spans), func(i int) bool { return p.spans[i].end > lo })
	if i == len(p.spans) {
		return false, limit
	}
	s := max(p.spans[i].start, cutoff)
	if pos >= s {
		return true, min(p.spans[i].end, limit)
	}
	return false, min(s, limit)
}

// Close drops the pending ids.
func (p *Pins) Close() {
	p.pending = nil
	p.scope.Close()
	p.scope = mlx.NewScope()
}

// LayerPins returns the pin set of each row of a layer: one entry for a
// TieredKVCache, one per row for a batch of them (nil entries for rows
// without pins); nil for any other layer.
func LayerPins(l Layer) []*Pins {
	switch c := l.(type) {
	case *TieredKVCache:
		return []*Pins{c.pins}
	case *attentionBatch:
		out := make([]*Pins, len(c.rows))
		any := false
		for i, r := range c.rows {
			if t, ok := r.(*TieredKVCache); ok {
				out[i] = t.pins
				any = true
			}
		}
		if any {
			return out
		}
	}
	return nil
}
