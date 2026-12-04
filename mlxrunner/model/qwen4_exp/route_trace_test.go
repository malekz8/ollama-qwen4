package qwen4_exp

import (
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/ollama/ollama/mlx/mlxtest"
)

// The route trace leaves the model's results unchanged and records every
// visit row: true routes heaviest first with normalized weights, and the
// look-ahead's top-k for the layers ahead (a count of the valid depths).
func TestRouteTraceRecordsVisits(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "trace.q4rt")
	t.Setenv(envRouteTrace, path)
	t.Setenv(envRouteTraceDepth, "2")
	mlxtest.Run(t, func(t *mlxtest.T) {
		f := tinyFixture(t, dir)
		const n = 8
		ref := f.fullModel(t, nil) // resident: no cache, no trace
		want, wantLogits := greedy(ref, tinyPrompt(), n)

		cfg := tinyCacheConfig(f, expertModeExact, tinySlots)
		cfg.Prefetch.Predictor = prefetchTau
		m := f.fullModel(t, &cfg)
		var visits []expertVisit
		m.experts.hook = func(v expertVisit) { visits = append(visits, v) }
		got, gotLogits := greedy(m, tinyPrompt(), n)
		if !slices.Equal(got, want) {
			t.Fatalf("traced greedy %v, resident %v", got, want)
		}
		for i := range wantLogits {
			if !slices.Equal(gotLogits[i], wantLogits[i]) {
				t.Fatalf("traced forward %d logits differ from the resident model", i)
			}
		}
		m.experts.trace.flush()

		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		if string(data[:4]) != routeTraceMagic {
			t.Fatalf("magic %q", data[:4])
		}
		u16 := func(off int) int { return int(binary.LittleEndian.Uint16(data[off:])) }
		k, layers, depth := u16(10), u16(14), u16(16)
		size := u16(8)
		if k != f.topK || layers != f.layers || depth != 2 || size != routeTraceRecordSize(k, depth) {
			t.Fatalf("header k %d layers %d depth %d size %d", k, layers, depth, size)
		}
		rows := 0
		for _, v := range visits {
			rows += v.rows
		}
		body := data[routeTraceHeader:]
		if len(body) != rows*size {
			t.Fatalf("%d bytes of records, want %d rows of %d", len(body), rows, size)
		}
		rec := 0
		for _, v := range visits {
			for row := range v.rows {
				r := body[rec*size : (rec+1)*size]
				rec++
				if int(r[4]) != v.layer || int(r[6]) != row {
					t.Fatalf("record %d: layer %d row %d, want %d %d", rec, r[4], r[6], v.layer, row)
				}
				var ids []int32
				var sum float64
				prev := math.Inf(1)
				for j := range k {
					ids = append(ids, int32(r[12+j]))
					w := float64(math.Float32frombits(binary.LittleEndian.Uint32(r[12+k+4*j:])))
					if w > prev {
						t.Fatalf("record %d: weights not heaviest first", rec)
					}
					prev, sum = w, sum+w
				}
				if math.Abs(sum-1) > 1e-5 {
					t.Fatalf("record %d: weights sum to %v", rec, sum)
				}
				trueIDs := slices.Clone(v.ids[row*k : (row+1)*k])
				slices.Sort(ids)
				slices.Sort(trueIDs)
				if !slices.Equal(ids, trueIDs) {
					t.Fatalf("record %d: ids %v, visit %v", rec, ids, trueIDs)
				}
				if want := min(depth, layers-1-v.layer); int(r[9]) != want {
					t.Fatalf("record %d: %d look-ahead depths at layer %d of %d, want %d", rec, r[9], v.layer, layers, want)
				}
			}
		}
	})
}
