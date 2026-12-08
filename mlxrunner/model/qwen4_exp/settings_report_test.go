package qwen4_exp

import (
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

// qwen4Envs lists every OLLAMA_QWEN4_* name quoted in this package's
// non-test sources and in mlxrunner (the runner reads them all).
func qwen4Envs(t *testing.T) []string {
	t.Helper()
	re := regexp.MustCompile(`"(OLLAMA_QWEN4_[A-Z0-9_]+)"`)
	seen := map[string]bool{}
	var out []string
	for _, glob := range []string{"*.go", "../../*.go"} {
		files, err := filepath.Glob(glob)
		if err != nil {
			t.Fatal(err)
		}
		for _, f := range files {
			if strings.HasSuffix(f, "_test.go") {
				continue
			}
			data, err := os.ReadFile(f)
			if err != nil {
				t.Fatal(err)
			}
			for _, m := range re.FindAllStringSubmatch(string(data), -1) {
				if !seen[m[1]] {
					seen[m[1]] = true
					out = append(out, m[1])
				}
			}
		}
	}
	if len(out) < 30 {
		t.Fatalf("found only %d OLLAMA_QWEN4_* names: %v", len(out), out)
	}
	return out
}

func clearQwen4Envs(t *testing.T) []string {
	t.Helper()
	envs := qwen4Envs(t)
	for _, e := range envs {
		t.Setenv(e, "")
	}
	t.Setenv("OLLAMA_SPEC_LENIENT", "")
	return envs
}

func byName(ss []api.InklingSetting) map[string]api.InklingSetting {
	m := map[string]api.InklingSetting{}
	for _, s := range ss {
		m[s.Name] = s
	}
	return m
}

func TestSettingsDefaults(t *testing.T) {
	envs := clearQwen4Envs(t)
	t.Setenv(envExpertBudget, "2750") // no vm_stat; checked apart below
	ss := Settings()
	m := byName(ss)
	if len(m) != len(ss) {
		t.Fatalf("duplicate names in %d settings", len(ss))
	}
	for _, e := range envs {
		s, ok := m[e]
		if !ok {
			t.Errorf("%s missing from the report", e)
			continue
		}
		if e == envExpertBudget {
			continue
		}
		if s.Source != "default" || s.Error != "" || s.Help == "" || !strings.HasPrefix(s.Group, "qwen4 ") {
			t.Errorf("%s: %+v", e, s)
		}
		if s.Value != s.Default {
			t.Errorf("%s: value %q, default %q", e, s.Value, s.Default)
		}
	}
	if len(ss) != len(envs) {
		t.Errorf("%d settings reported, %d known", len(ss), len(envs))
	}
	for name, want := range map[string]string{
		envExpertMode: "threshold", envExpertTau: "0.08", envPrefetch: "tau", envPrefetchN: "8",
		envDraftTau: "0.15", envEvict: "lru", envEmbed: "ssd", envMLXCacheMB: "256 MB", envPrefillChunk: "512",
		envQwen4SpecLenient: "runner-wide", envQwen4SpecSlack: "off", envMTPFile: "off",
	} {
		if got := m[name].Value; got != want {
			t.Errorf("%s = %q, want %q", name, got, want)
		}
	}
	if m[envExpertTau].Unused != "" || m[envDraftShare].Unused != "" {
		t.Errorf("threshold settings should be used by default: %+v %+v", m[envExpertTau], m[envDraftShare])
	}
	if m[envRouteTraceDepth].Unused == "" || m[envCPUProfileSeconds].Unused == "" || m[envLayerProbeRows].Unused == "" {
		t.Errorf("trace/profile/probe details should be unused without their file")
	}
}

func TestSettingsAutoBudget(t *testing.T) {
	clearQwen4Envs(t)
	s := byName(Settings())[envExpertBudget]
	if s.Default != defaultExpertBudget || s.Source != "default" || s.Error != "" {
		t.Fatalf("budget: %+v", s)
	}
	if !regexp.MustCompile(`^\d+(\.\d+)? MB \(auto 2000 MB-5000 MB`).MatchString(s.Value) {
		t.Errorf("auto budget value %q", s.Value)
	}
}

// The installed service's settings (install.sh) read back as set.
func TestSettingsFromEnv(t *testing.T) {
	clearQwen4Envs(t)
	dir := t.TempDir()
	vocab := filepath.Join(dir, "vocab.json")
	if err := os.WriteFile(vocab, []byte(`{"ids": [3, 1, 2]}`), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv(envExpertBudget, "2540")
	t.Setenv(envExpertTau, "0.12")
	t.Setenv(envPrefetchN, "4")
	t.Setenv(envMLXCacheMB, "128")
	t.Setenv(envDraftTau, "off")
	t.Setenv(envEvict, "lfu")
	t.Setenv(envQwen4SpecLenient, "0.5")
	t.Setenv(envQwen4SpecSlack, "0.3")
	t.Setenv(envDraftVocab, vocab)
	t.Setenv(envRouteTrace, filepath.Join(dir, "trace.bin"))
	m := byName(Settings())

	check := func(name, value, unused string) {
		t.Helper()
		s := m[name]
		if s.Value != value || (unused == "") != (s.Unused == "") || !strings.Contains(s.Unused, unused) || s.Error != "" {
			t.Errorf("%s: %+v, want value %q unused %q", name, s, value, unused)
		}
	}
	check(envExpertBudget, "2540 MB", "")
	check(envExpertTau, "0.12", "")
	check(envPrefetchN, "4", "")
	check(envMLXCacheMB, "128 MB", "")
	check(envDraftTau, "off", "")
	check(envDraftRough, "0.2", "draft rows are off")
	check(envEvict, "lfu:0.9", "")
	check(envQwen4SpecLenient, "0.5", "")
	check(envQwen4SpecSlack, "0.3", "")
	check(envDraftVocab, vocab, "")
	check(envRouteTraceDepth, "3", "")
	if s := m[envExpertTau]; s.Source != "env" {
		t.Errorf("tau source %q", s.Source)
	}
	if s := m[envReadChunkKB]; s.Source != "default" {
		t.Errorf("read chunk source %q", s.Source)
	}
}

func TestSettingsErrors(t *testing.T) {
	clearQwen4Envs(t)
	t.Setenv(envExpertBudget, "2750")
	t.Setenv(envPrefetchN, "zero")
	t.Setenv(envExpertTau, "0.1")
	t.Setenv(envMTPFile, filepath.Join(t.TempDir(), "missing.safetensors"))
	t.Setenv(envLoRA, "pi")
	t.Setenv(envQwen4SpecSlack, "-1")
	t.Setenv(envFuse, "maybe")
	t.Setenv(envPrefillChunk, "lots")
	m := byName(Settings())

	// A failing expert setting: its row carries the error, the earlier
	// prefetch name (a prefix of PREFETCH_N) does not.
	if s := m[envPrefetchN]; s.Error == "" || s.Value != "zero" {
		t.Errorf("prefetch n: %+v", s)
	}
	if s := m[envPrefetch]; s.Error != "" {
		t.Errorf("prefetch carries prefetch_n's error: %+v", s)
	}
	if s := m[envExpertTau]; s.Error != "" || s.Value != "0.1" {
		t.Errorf("tau: %+v", s)
	}
	for _, name := range []string{envMTPFile, envLoRA} {
		if s := m[name]; s.Error == "" {
			t.Errorf("%s should fail the load: %+v", name, s)
		}
	}
	// Values the runner ignores: no error, the applied value, and why.
	for name, applied := range map[string]string{envQwen4SpecSlack: "off", envFuse: "on", envPrefillChunk: "512"} {
		if s := m[name]; s.Error != "" || s.Value != applied || !strings.Contains(s.Unused, "applies") {
			t.Errorf("%s: %+v", name, s)
		}
	}
}

func TestSettingsResident(t *testing.T) {
	clearQwen4Envs(t)
	t.Setenv(envExpertMode, "resident")
	t.Setenv(envEmbed, "disk") // ignored without the cache
	m := byName(Settings())
	for _, name := range []string{envExpertBudget, envExpertTau, envPrefetch, envEmbed, envMLXCacheMB, envExpertEvents} {
		if s := m[name]; !strings.Contains(s.Unused, "resident") || s.Error != "" {
			t.Errorf("%s: %+v", name, s)
		}
	}
	if s := m[envQwen4SpecSlack]; s.Unused != "" {
		t.Errorf("slack applies without the cache: %+v", s)
	}
}

func TestErrNames(t *testing.T) {
	err := os.ErrNotExist
	if errNames(err, envPrefetch) {
		t.Error("unrelated error")
	}
	_, perr := prefetchConfigFrom(func(n string) string {
		if n == envPrefetchN {
			return "x"
		}
		return ""
	})
	if errNames(perr, envPrefetch) || !errNames(perr, envPrefetchN) {
		t.Errorf("%v", perr)
	}
}
