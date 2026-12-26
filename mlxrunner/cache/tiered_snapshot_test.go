package cache

import (
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

// tieredFeeder feeds a tiered cache with or without pins, so each snapshot
// test runs both ways.
type tieredFeeder struct {
	tok tieredTokens
	ids []int32 // nil: no pins
}

func (f tieredFeeder) newCache(cfg TierConfig) *TieredKVCache {
	c := NewTieredKVCache(cfg)
	if f.ids != nil {
		c.SetPins(NewPins(testPinStep, 0))
	}
	return c
}

func (f tieredFeeder) feed(c *TieredKVCache, from, to int, chunks ...int) (k, v []float32) {
	if f.ids != nil {
		return feedPinned(c, f.tok, f.ids, from, to, chunks...)
	}
	return feed(c, f.tok, from, to, chunks...)
}

func forEachPinMode(t *mlxtest.T, n int, seed uint64, fn func(t *mlxtest.T, f tieredFeeder)) {
	tok := newTieredTokens(n, 2, 32, seed)
	ids, _ := pinnedIDs(n, [2]int{10, 60}, [2]int{140, 190})
	for _, mode := range []struct {
		name string
		ids  []int32
	}{{"plain", nil}, {"pinned", ids}} {
		t.Logf("pin mode %s", mode.name)
		mlx.Scoped(func() { fn(t, tieredFeeder{tok: tok, ids: mode.ids}) })
	}
}

func sameHistory(t *mlxtest.T, label string, ak, av, bk, bv []float32) {
	t.Helper()
	if !slices.Equal(ak, bk) || !slices.Equal(av, bv) {
		t.Fatalf("%s: histories differ", label)
	}
}

func sameTiers(t *mlxtest.T, label string, a, b *TieredKVCache) {
	t.Helper()
	ta, tb := a.TierBytes(), b.TierBytes()
	for bits, u := range ta {
		if bits != 16 && tb[bits] != u {
			t.Fatalf("%s: tiers %v vs %v", label, ta, tb)
		}
	}
	if ta[16].Tokens != tb[16].Tokens {
		t.Fatalf("%s: bf16 tokens %d vs %d", label, ta[16].Tokens, tb[16].Tokens)
	}
	if a.pins != nil && !slices.Equal(a.pins.spans, b.pins.spans) {
		t.Fatalf("%s: pins %v vs %v", label, a.pins.spans, b.pins.spans)
	}
}

// A snapshot restored into a fresh cache, or back into its own cache after
// that moved on, continues bit-identically to the cache it was taken from.
func TestTieredSnapshotResumeBitIdentical(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		forEachPinMode(t, 600, 11, func(t *mlxtest.T, f tieredFeeder) {
			cfg := smallTiers()
			a := f.newCache(cfg)
			f.feed(a, 0, 200, 64, 1)
			snap := a.Snapshot(0)
			if snap == nil || PendingCopyBytes(snap) == 0 {
				t.Fatalf("snapshot %v: want a lazy tail", snap)
			}
			// Moving on demotes and compacts the tail: the snapshot copies
			// its tail out first.
			ak, av := f.feed(a, 200, 450, 1, 7)
			if PendingCopyBytes(snap) != 0 || snap.Size() == 0 {
				t.Fatalf("after moving on: pending %d size %d", PendingCopyBytes(snap), snap.Size())
			}
			b := f.newCache(cfg)
			if !b.Restore(snap, 200) || b.Offset() != 200 {
				t.Fatal("restore into a fresh cache failed")
			}
			bk, bv := f.feed(b, 200, 450, 1, 7)
			sameHistory(t, "fresh cache", ak, av, bk, bv)
			sameTiers(t, "fresh cache", a, b)

			if !a.Restore(snap, 200) {
				t.Fatal("restore into its own cache failed")
			}
			snap.Close() // the cache keeps the runs it restored
			ck, cv := f.feed(a, 200, 450, 1, 7)
			sameHistory(t, "own cache", ak, av, ck, cv)
			ak, av = f.feed(a, 450, 600, 3, 1)
			bk, bv = f.feed(b, 450, 600, 3, 1)
			sameHistory(t, "after closing the snapshot", ak, av, bk, bv)
		})
	})
}

// Captures inside one prefill write hold the state a write ending there
// leaves: a resumed run matches a run whose prefill stopped at that offset.
func TestTieredSnapshotInteriorCapture(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		forEachPinMode(t, 500, 12, func(t *mlxtest.T, f tieredFeeder) {
			cfg := smallTiers()
			// Start from a demoted state so the captures share real runs.
			c := f.newCache(cfg)
			f.feed(c, 0, 150, 1)
			offsets := []int{150, 200, 271, 340}
			c.PrepareSnapshots(offsets)
			f.feed(c, 150, 340, 190)
			snaps := c.TakeSnapshots()
			if len(snaps) != len(offsets) {
				t.Fatalf("%d snapshots for %d offsets", len(snaps), len(offsets))
			}
			f.feed(c, 340, 420, 1) // move on: copy-outs
			for i, o := range offsets {
				if snaps[i] == nil {
					t.Fatalf("no snapshot at %d", o)
				}
				ref := f.newCache(cfg)
				f.feed(ref, 0, 150, 1)
				if o > 150 {
					f.feed(ref, 150, o, o-150)
				}
				wk, wv := f.feed(ref, o, 500, 5, 1)
				got := f.newCache(cfg)
				if !got.Restore(snaps[i], o) {
					t.Fatalf("restore at %d failed", o)
				}
				gk, gv := f.feed(got, o, 500, 5, 1)
				sameHistory(t, "interior capture", wk, wv, gk, gv)
				sameTiers(t, "interior capture", ref, got)
				snaps[i].Close()
			}
		})
	})
}

// A lazy snapshot survives a rewind and an overwrite of its slots, and a
// restore while it is still lazy takes the live buffer as is.
func TestTieredSnapshotLazyTail(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		forEachPinMode(t, 400, 13, func(t *mlxtest.T, f tieredFeeder) {
			cfg := smallTiers()
			c := f.newCache(cfg)
			wk, wv := f.feed(c, 0, 200, 64, 1)
			snap := c.Snapshot(0)
			// Rewind inside the tail, restore while lazy: no copy.
			if !c.Restore(nil, 195) || !c.Restore(snap, 200) || PendingCopyBytes(snap) == 0 {
				t.Fatal("lazy restore")
			}
			h := c.View(nil)
			hk, hv := h.K().AsType(mlx.DTypeFloat32), h.V().AsType(mlx.DTypeFloat32)
			mlx.Eval(hk, hv)
			sameHistory(t, "lazy restore", wk, wv, hk.Floats(), hv.Floats())

			// Overwrite the snapshot's slots with other tokens.
			other := tieredFeeder{tok: newTieredTokens(400, 2, 32, 99), ids: f.ids}
			if !c.Restore(nil, 190) {
				t.Fatal("rewind")
			}
			other.feed(c, 190, 230, 1)
			if PendingCopyBytes(snap) != 0 {
				t.Fatal("overwrite did not copy the snapshot out")
			}
			if !c.Restore(snap, 200) {
				t.Fatal("restore after overwrite")
			}
			ck, cv := f.feed(c, 200, 400, 9, 1)
			ref := f.newCache(cfg)
			f.feed(ref, 0, 200, 64, 1)
			rk, rv := f.feed(ref, 200, 400, 9, 1)
			sameHistory(t, "after overwrite", rk, rv, ck, cv)
			snap.Close()
			if len(c.lazySnaps) != 0 {
				t.Fatalf("%d lazy snapshots left", len(c.lazySnaps))
			}
		})
	})
}

// Another cache can restore a snapshot that still reads its issuer's
// buffer; the issuer moving on or being freed afterwards changes nothing.
func TestTieredSnapshotPeerRestore(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		forEachPinMode(t, 500, 14, func(t *mlxtest.T, f tieredFeeder) {
			cfg := smallTiers()
			a := f.newCache(cfg)
			f.feed(a, 0, 260, 32, 1)
			snap := a.Snapshot(0)
			b := f.newCache(cfg)
			if !b.Restore(snap, 260) || PendingCopyBytes(snap) == 0 {
				t.Fatal("peer restore of a lazy snapshot")
			}
			f.feed(a, 260, 400, 1)
			a.Free()
			bk, bv := f.feed(b, 260, 500, 4, 1)
			ref := f.newCache(cfg)
			f.feed(ref, 0, 260, 32, 1)
			rk, rv := f.feed(ref, 260, 500, 4, 1)
			sameHistory(t, "peer restore", rk, rv, bk, bv)
			// The snapshot outlived its issuer's buffer and runs.
			c := f.newCache(cfg)
			if !c.Restore(snap, 260) {
				t.Fatal("restore after the issuer was freed")
			}
			snap.Close()
			ck, cv := f.feed(c, 260, 500, 4, 1)
			sameHistory(t, "after free", rk, rv, ck, cv)
		})
	})
}

// Restoring below a snapshot's offset is the snapshot's state rewound live.
func TestTieredSnapshotRestoreBelowOffset(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		forEachPinMode(t, 400, 15, func(t *mlxtest.T, f tieredFeeder) {
			cfg := smallTiers()
			a := f.newCache(cfg)
			f.feed(a, 0, 300, 1)
			snap := a.Snapshot(0)
			defer snap.Close()
			for _, target := range []int{290, 150, 0} {
				x, y := f.newCache(cfg), f.newCache(cfg)
				if !x.Restore(snap, target) || !y.Restore(snap, 300) || !y.Restore(nil, target) {
					t.Fatalf("restore to %d", target)
				}
				xk, xv := f.feed(x, target, 400, 6, 1)
				yk, yv := f.feed(y, target, 400, 6, 1)
				sameHistory(t, "below offset", xk, xv, yk, yv)
			}
			if a.Restore(snap, 301) || a.Restore(&kvSnapshot{}, 0) {
				t.Fatal("restore past the snapshot or from another kind succeeded")
			}
		})
	})
}

// Speculative decoding schedules a capture per draft token and rewinds
// live; the captures stay lazy and copy nothing.
func TestTieredSnapshotSpeculation(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		forEachPinMode(t, 400, 16, func(t *mlxtest.T, f tieredFeeder) {
			cfg := smallTiers()
			a, b := f.newCache(cfg), f.newCache(cfg)
			f.feed(a, 0, 150, 64, 1)
			f.feed(b, 0, 150, 64, 1)
			for o := 150; o < 330; o += 3 {
				a.PrepareSnapshots([]int{o, o + 1, o + 2, o + 3, o + 4})
				f.feed(a, o, o+5, 5)
				snaps := a.TakeSnapshots()
				for i, s := range snaps {
					if s == nil || s.(*tieredSnapshot).tailK != nil {
						t.Fatalf("draft capture %d: %v", i, s)
					}
				}
				for i, s := range snaps {
					if i != 3 {
						s.Close()
					}
				}
				if !a.Restore(nil, o+3) {
					t.Fatal("rewind failed")
				}
				snaps[3].Close()
				f.feed(b, o, o+3, 3)
			}
			if len(a.lazySnaps) != 0 {
				t.Fatalf("%d lazy snapshots left", len(a.lazySnaps))
			}
			ak, av := f.feed(a, 330, 340, 1)
			bk, bv := f.feed(b, 330, 340, 1)
			sameHistory(t, "speculation", ak, av, bk, bv)
		})
	})
}

// The sequence's tiered caches share one pin checkpoint per offset, and a
// checkpoint taken before the ids were read back restores them.
func TestTieredSnapshotSharedPins(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			const n = 300
			tok := newTieredTokens(n, 2, 32, 17)
			ids, _ := pinnedIDs(n, [2]int{20, 90}, [2]int{150, 240})
			cfg := smallTiers()
			pinsA, pinsB := NewPins(testPinStep, 0), NewPins(testPinStep, 0)
			a1, a2, b1, b2 := NewTieredKVCache(cfg), NewTieredKVCache(cfg), NewTieredKVCache(cfg), NewTieredKVCache(cfg)
			a1.SetPins(pinsA)
			a2.SetPins(pinsA)
			b1.SetPins(pinsB)
			b2.SetPins(pinsB)
			feedPinned(a1, tok, ids, 0, 200, 64)
			feed(a2, tok, 0, 200, 64)
			// A forward whose ids stay pending: observed, not read back.
			pinsA.Observe(200, mlx.FromValues(ids[200:210], 1, 10), 10)
			k, v := tok.chunk(200, 210)
			a1.Update(newKVBatch(200, 10), k, v)
			a2.Update(newKVBatch(200, 10), k, v)
			pending := len(pinsA.pending)
			s1, s2 := a1.Snapshot(0).(*tieredSnapshot), a2.Snapshot(0).(*tieredSnapshot)
			if s1.pins != s2.pins || s1.pins.refs != 2 || pending == 0 || len(s1.pins.pending) != pending {
				t.Fatalf("checkpoints %p %p refs %d, pending %d/%d", s1.pins, s2.pins, s1.pins.refs, len(s1.pins.pending), pending)
			}
			if !b1.Restore(s1, 210) || !b2.Restore(s2, 210) {
				t.Fatal("restore")
			}
			s1.Close()
			s2.Close()
			if s1.pins != nil || len(pinsB.pending) != pending {
				t.Fatal("checkpoint not released or pending ids not restored")
			}
			ak, av := feedPinned(a1, tok, ids, 210, n, 1)
			bk, bv := feedPinned(b1, tok, ids, 210, n, 1)
			if !slices.Equal(ak, bk) || !slices.Equal(av, bv) || !slices.Equal(pinsA.spans, pinsB.spans) {
				t.Fatalf("pins %v vs %v", pinsA.spans, pinsB.spans)
			}
		})
	})
}

// Whole-state snapshots merge to the child and split to the child.
func TestTieredSnapshotMergeSplit(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		mlx.Scoped(func() {
			tok := newTieredTokens(200, 2, 32, 18)
			c := NewTieredKVCache(smallTiers())
			feed(c, tok, 0, 100, 1)
			p := c.Snapshot(0)
			feed(c, tok, 100, 150, 1)
			ch := c.Snapshot(100)
			if !CanMergeWithoutCopy(c, p, ch) || CanMergeWithoutCopy(c, p, nil) {
				t.Fatal("merge eligibility")
			}
			if m := c.Merge(p, ch); m != ch || p.(*tieredSnapshot).runs != nil {
				t.Fatal("merge should keep the child and close the parent")
			}
			head, tail := c.Split(ch, 120)
			if head == nil || tail != ch {
				t.Fatal("split should preserve a valid parent snapshot and keep the child snapshot")
			}
			// Restoring the split parent snapshot at 120 must match rewinding ch to 120.
			a, b := NewTieredKVCache(smallTiers()), NewTieredKVCache(smallTiers())
			if !a.Restore(head, 120) || !b.Restore(ch, 120) {
				t.Fatal("restore of split parent snapshot failed")
			}
			ak, av := feed(a, tok, 120, 160, 4, 1)
			bk, bv := feed(b, tok, 120, 160, 4, 1)
			sameHistory(t, "split parent restore", ak, av, bk, bv)
			a.Free()
			b.Free()
			head.Close()
			if c.Snapshot(150) != nil {
				t.Fatal("snapshot of an empty edge")
			}
			ch.Close()
		})
	})
}
