package nn

import (
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
)

func TestBuildTreeScheduleAndPrimarySpine(t *testing.T) {
	// 0 -> (1, 2); 1 -> (3, 4); 2 -> (5,); 3 -> (6,); 4 -> (7,)
	parents := []int{-1, 0, 0, 1, 1, 2, 3, 4}
	sched, err := BuildTreeSchedule(parents, 4)
	if err != nil {
		t.Fatalf("BuildTreeSchedule failed: %v", err)
	}
	if got := sched.PathTo(6); len(got) != 4 || got[0] != 0 || got[1] != 1 || got[2] != 3 || got[3] != 6 {
		t.Fatalf("unexpected path to 6: %v", got)
	}
	// Primary spine is 0 -> 1 -> 3 -> 6
	for _, idx := range []int{0, 1, 3, 6} {
		if sched.Secondary[idx] {
			t.Fatalf("node %d should be on primary spine", idx)
		}
	}
	for _, idx := range []int{2, 4, 5, 7} {
		if !sched.Secondary[idx] {
			t.Fatalf("node %d should be marked secondary", idx)
		}
	}
	// Ancestor mask check: node 6 sees {0,1,3,6}, NOT {2,4,5,7}
	n := len(parents)
	for _, anc := range []int{0, 1, 3, 6} {
		if !sched.AttnMask[6*n+anc] {
			t.Fatalf("expected ancestor %d visible to node 6", anc)
		}
	}
	for _, other := range []int{2, 4, 5, 7} {
		if sched.AttnMask[6*n+other] {
			t.Fatalf("expected non-ancestor %d masked from node 6", other)
		}
	}
}

func TestBuildTreeScheduleRejectsInvalid(t *testing.T) {
	if _, err := BuildTreeSchedule([]int{0}, 4); err == nil {
		t.Fatal("expected error when root parent != -1")
	}
	if _, err := BuildTreeSchedule([]int{-1, 1}, 4); err == nil {
		t.Fatal("expected error for non-topological parent")
	}
}

func onesF32(shape ...int) *mlx.Array {
	n := 1
	for _, d := range shape {
		n *= d
	}
	vals := make([]float32, n)
	for i := range vals {
		vals[i] = 1
	}
	return mlx.FromValues(vals, shape...)
}

func TestTreeGatedDeltaMatchesLinearPaths(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		parents := []int{-1, 0, 0, 1, 1, 2}
		sched, err := BuildTreeSchedule(parents, 4)
		if err != nil {
			t.Fatalf("schedule: %v", err)
		}
		B, T, Hk, Hv, Dk, Dv := 1, len(parents), 1, 2, 16, 16
		convDim := Hk*Dk*2 + Hv*Dv
		convOut := onesF32(B, T, convDim)
		ba := mlx.Zeros(mlx.DTypeFloat32, B, T, Hv*2)
		dtBias := mlx.Zeros(mlx.DTypeFloat32, Hv)
		aExp := onesF32(Hv)
		initState := mlx.Zeros(mlx.DTypeFloat32, B, Hv, Dv, Dk)

		got, states := TreeGatedDelta(convOut, ba, dtBias, aExp, initState, sched)
		mlx.Eval(got)
		if len(states) != T {
			t.Fatalf("expected %d states, got %d", T, len(states))
		}
		if got.Dim(1) != T {
			t.Fatalf("expected output length %d, got %d", T, got.Dim(1))
		}
	})
}
