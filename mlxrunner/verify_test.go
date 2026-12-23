package mlxrunner

import (
	"testing"

	"github.com/ollama/ollama/mlx"
)

func TestSupportsQwen4Architecture(t *testing.T) {
	for _, arch := range []string{"Qwen4MoeForConditionalGeneration", "Qwen4ExpForConditionalGeneration"} {
		if !SupportsArchitecture(arch) {
			t.Fatalf("missing model architecture %s", arch)
		}
	}
}

func TestCheckRuntimeRequiresLoadedLibrary(t *testing.T) {
	_, loadErr := mlx.LoadedLibraryPath()
	err := CheckRuntime()
	if (err == nil) != (loadErr == nil) {
		t.Fatalf("CheckRuntime() error = %v, loaded library error = %v", err, loadErr)
	}
}
