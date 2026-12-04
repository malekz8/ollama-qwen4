package qwen4_exp

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/manifest"
)

func TestResidentBytesSkipsBanksAndEngram(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	t.Setenv(envExpertMode, "")
	t.Setenv(envExpertBudget, "2000")
	t.Setenv(envMLXCacheMB, "")
	config := func(arch string) manifest.Layer {
		l, err := manifest.NewLayer(strings.NewReader(`{"architectures":["`+arch+`"]}`), manifest.MediaTypeImageJSON)
		if err != nil {
			t.Fatal(err)
		}
		l.Name = "config.json"
		return l
	}
	tensor := func(name string, size int64) manifest.Layer {
		return manifest.Layer{MediaType: manifest.MediaTypeImageTensor, Name: name, Size: size}
	}
	tensors := []manifest.Layer{
		tensor("model.embed_tokens.weight", 1000),
		tensor("model.layers.0.mlp.switch_mlp.gate_proj.weight", 150_000_000),
		tensor("model.layers.39.mlp.switch_mlp.down_proj.weight", 180_000_000),
		tensor("model.layers.0.mlp.shared_expert.gate_proj.weight", 300),
		tensor("mtp.layers.0.mlp.experts.gate_up_proj.weight", 50_000),
		tensor("model.layers.1.ple.ple_embedding.ngram_embedding.0.weight", 9_000_000_000),
		tensor("model.layers.1.ple.ple_conv.weight", 20),
	}
	m := &manifest.Manifest{Layers: append([]manifest.Layer{config("Qwen4MoeForConditionalGeneration")}, tensors...)}
	// The embedding is read from the SSD by default (OLLAMA_QWEN4_EMBED=ssd).
	t.Setenv(envEmbed, "")
	got, ok := ResidentBytes(m)
	if want := int64(300+50_000+20) + 2000e6 + defaultMLXCacheMB<<20; !ok || got != want {
		t.Fatalf("ResidentBytes = %d, %v; want %d", got, ok, want)
	}
	t.Setenv(envEmbed, "ram")
	got, ok = ResidentBytes(m)
	if want := int64(1000+300+50_000+20) + 2000e6 + defaultMLXCacheMB<<20; !ok || got != want {
		t.Fatalf("EMBED=ram: ResidentBytes = %d, %v; want %d", got, ok, want)
	}
	t.Setenv(envExpertMode, "resident")
	if _, ok := ResidentBytes(m); ok {
		t.Fatal("estimate with the cache off")
	}
	t.Setenv(envExpertMode, "")
	other := &manifest.Manifest{Layers: append([]manifest.Layer{config("Qwen3MoeForCausalLM")}, tensors...)}
	if _, ok := ResidentBytes(other); ok {
		t.Fatal("estimate for another architecture")
	}
}
