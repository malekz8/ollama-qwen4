package qwen4_exp

import (
	"bytes"
	"image"
	"image/png"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxtest"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/model"
)

func TestVisionAdapterWeightsAreCollectable(t *testing.T) {
	mlxtest.Run(t, func(t *mlxtest.T) {
		weight := mlx.FromValue(float32(1))
		adapter := &VisionAdapter{Tower: &VisionTower{PosEmbed: weight}}
		if got := mlx.Collect(adapter); len(got) != 1 || got[0] != weight {
			t.Fatalf("mlx.Collect(adapter) = %v, want the tower weight", got)
		}
	})
}

func TestSmartResize(t *testing.T) {
	cases := []struct{ h, w, wantH, wantW int32 }{
		{480, 640, 480, 640},
		{1080, 1920, 1088, 1920},
		{3024, 4032, 3008, 4032},
		{100, 100, 256, 256},
		{37, 5000, 32, 4992},
	}
	for _, c := range cases {
		h, w, err := smartResize(c.h, c.w, 32, visionMaxPixels)
		if err != nil {
			t.Fatalf("smartResize(%d, %d): %v", c.h, c.w, err)
		}
		if h != c.wantH || w != c.wantW {
			t.Errorf("smartResize(%d, %d) = (%d, %d), want (%d, %d)", c.h, c.w, h, w, c.wantH, c.wantW)
		}
	}
	if _, _, err := smartResize(10, 5000, 32, visionMaxPixels); err == nil {
		t.Error("aspect ratio over 200 should error")
	}
	h, w, err := smartResize(3024, 4032, 32, 2048*2048)
	if err != nil || h*w > 2048*2048 || h*w >= 3008*4032 {
		t.Fatalf("decision pixel cap: size=%dx%d error=%v", h, w, err)
	}
}

func TestParseMultimodalConfig(t *testing.T) {
	mm, err := parseMultimodalConfig([]byte(`{
		"image_token_id": 248056, "vision_start_token_id": 248053, "vision_end_token_id": 248054,
		"vision_config": {"depth": 27, "hidden_size": 1152, "deepstack_visual_indexes": []}}`))
	if err != nil {
		t.Fatal(err)
	}
	v := mm.VisionConfig
	if v == nil || v.PatchSize != 16 || v.SpatialMergeSize != 2 || v.TemporalPatchSize != 2 || v.NumHeads != 16 {
		t.Fatalf("defaults not applied: %+v", v)
	}

	_, err = parseMultimodalConfig([]byte(`{
		"vision_config": {"depth": 27, "deepstack_visual_indexes": [8, 16, 24]}}`))
	if err == nil || !strings.Contains(err.Error(), "deepstack") {
		t.Fatalf("deepstack config accepted: %v", err)
	}
}

func TestMRopePositionRule(t *testing.T) {
	cfg := &VisionConfig{PatchSize: 16, SpatialMergeSize: 2, TemporalPatchSize: 2, InChannels: 3, NumPositionEmbeddings: 2304}
	a := &VisionAdapter{
		Tower:  &VisionTower{},
		Vision: cfg,
		MM: multimodalConfig{
			ImageTokenID:       9,
			VisionStartTokenID: 7,
			VisionEndTokenID:   8,
			VisionConfig:       cfg,
		},
	}

	prepared, err := a.PrepareMedia([]model.Segment{{Tokens: []int32{1, 2, 3}}})
	if err != nil {
		t.Fatal(err)
	}
	if prepared.Layout != nil {
		t.Fatal("text-only stream must carry no layout")
	}

	var buf bytes.Buffer
	if err := png.Encode(&buf, image.NewRGBA(image.Rect(0, 0, 64, 64))); err != nil {
		t.Fatal(err)
	}
	prepared, err = a.PrepareMedia([]model.Segment{
		{Tokens: []int32{1, 2, 3}},
		{Kind: "image", Data: buf.Bytes()},
	})
	if err != nil {
		t.Fatal(err)
	}

	const L = 69
	if len(prepared.Tokens) != L {
		t.Fatalf("tokens = %d, want %d", len(prepared.Tokens), L)
	}
	if len(prepared.Items) != 1 || prepared.Items[0].Range != [2]int{3, L} || !prepared.Items[0].Causal {
		t.Fatalf("items = %+v", prepared.Items)
	}

	layout := prepared.Layout.(*visionLayout)
	if layout.promptLen != L {
		t.Fatalf("promptLen = %d, want %d", layout.promptLen, L)
	}
	if want := int32(12 + 1 - L); layout.delta != want {
		t.Fatalf("delta = %d, want %d", layout.delta, want)
	}
	pos := func(i int32) [3]int32 {
		return [3]int32{layout.positions[i], layout.positions[L+i], layout.positions[2*L+i]}
	}
	checks := []struct {
		i    int32
		want [3]int32
	}{
		{0, [3]int32{0, 0, 0}},
		{2, [3]int32{2, 2, 2}},
		{3, [3]int32{3, 3, 3}},
		{4, [3]int32{4, 4, 4}},
		{5, [3]int32{4, 4, 5}},
		{12, [3]int32{4, 5, 4}},
		{67, [3]int32{4, 11, 11}},
		{68, [3]int32{12, 12, 12}},
	}
	for _, c := range checks {
		if got := pos(c.i); got != c.want {
			t.Errorf("positions[%d] = %v, want %v", c.i, got, c.want)
		}
	}
}

func TestVisionPatchLookups(t *testing.T) {
	ropePos, posIdx, posWt := visionPatchLookups(4, 6, 2, 2304)
	if len(ropePos) != 2*24 || len(posIdx) != 4*24 || len(posWt) != 4*24 {
		t.Fatalf("lengths %d %d %d", len(ropePos), len(posIdx), len(posWt))
	}
	want := []int32{0, 0, 0, 1, 1, 0, 1, 1}
	for i, w := range want {
		if ropePos[i] != w {
			t.Fatalf("ropePos[:8] = %v, want %v", ropePos[:8], want)
		}
	}
	if ropePos[8] != 0 || ropePos[9] != 2 {
		t.Fatalf("second block starts at (%d, %d), want (0, 2)", ropePos[8], ropePos[9])
	}
	for i := range 24 {
		var sum float32
		for c := range 4 {
			sum += posWt[4*i+c]
		}
		if sum < 0.999 || sum > 1.001 {
			t.Fatalf("patch %d weights sum %f", i, sum)
		}
	}
}

func TestMRopeMixedDecodeRows(t *testing.T) {
	a := &visionLayout{promptLen: 69, delta: -56}
	b := &visionLayout{promptLen: 103, delta: -80}
	for _, tc := range []struct {
		offsets []int32
		layouts []any
		want    []int32
	}{
		{[]int32{70, 12, 105}, []any{a, nil, b}, []int32{14, 14, 14, 12, 12, 12, 25, 25, 25}},
		{[]int32{106, 71}, []any{b, a}, []int32{26, 26, 26, 15, 15, 15}},
		{[]int32{13}, nil, nil},
		// Non-vision layouts (e.g. adapterLayout) must not panic!
		{[]int32{13}, []any{adapterLayout{id: 1, name: "pi"}}, nil},
	} {
		got := ropePositions(&batch.Batch{SeqOffsets: tc.offsets, Layout: tc.layouts}, 1)
		if !slices.Equal(got, tc.want) {
			t.Fatalf("offsets %v positions %v want %v", tc.offsets, got, tc.want)
		}
	}
}
