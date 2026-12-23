package qwen4_exp

import (
	"fmt"
	"log/slog"
	"os"
	"strconv"
	"strings"

	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlxrunner/batch"
	"github.com/ollama/ollama/mlxrunner/cache"
	"github.com/ollama/ollama/mlxrunner/tokenizer"
)

// Pinned roles for Qwen 4 tiered KV: tokens of the chosen ChatML roles
// (default the system prompt and the user's messages) stay bf16 in the
// full-attention layers' tiered caches whatever their age. Roles are tracked
// from Qwen 4's ChatML delimiters (<|im_start|>role\n...<|im_end|>), one
// state machine per sequence (cache.Pins, shared by its tiered caches).
const (
	envKVPin    = "OLLAMA_QWEN4_KV_PIN"     // roles: system,user (default), tool, none
	envKVPinMax = "OLLAMA_QWEN4_KV_PIN_MAX" // pinned tokens per sequence at most (8192; 0: no cap)
)

// Chat roles, the pin state machine's states (0: between messages).
const (
	roleNone uint8 = iota
	roleAwaitRole
	roleSystem
	roleUser
	roleAssistant
	roleTool
)

var pinRoleNames = map[string]uint8{"system": roleSystem, "user": roleUser, "tool": roleTool}

// DefaultKVPinMax is the default pin budget per sequence.
const DefaultKVPinMax = 8192

// KVPin selects the pinned roles (zero value: none) and the budget.
type KVPin struct {
	roles uint8 // bit 1<<role
	Max   int
}

// Enabled reports whether any role is pinned.
func (p KVPin) Enabled() bool { return p.roles != 0 }

func (p KVPin) pins(role uint8) bool { return p.roles&(1<<role) != 0 }

// String is "none" or the roles joined by '+', with the budget, e.g.
// "system+user:max8192".
func (p KVPin) String() string {
	if !p.Enabled() {
		return "none"
	}
	var names []string
	for _, r := range []struct {
		name string
		role uint8
	}{{"system", roleSystem}, {"user", roleUser}, {"tool", roleTool}} {
		if p.pins(r.role) {
			names = append(names, r.name)
		}
	}
	return fmt.Sprintf("%s:max%d", strings.Join(names, "+"), p.Max)
}

// ParseKVPin reads a role list ("system,user", "system+user", "tool",
// "none") with a budget (max <= 0: no cap).
func ParseKVPin(spec string, max int) (KVPin, error) {
	p := KVPin{Max: max}
	for _, f := range strings.FieldsFunc(strings.ToLower(spec), func(r rune) bool { return r == ',' || r == '+' || r == ' ' }) {
		if f == "none" || f == "off" {
			continue
		}
		role, ok := pinRoleNames[f]
		if !ok {
			return KVPin{}, fmt.Errorf("kv pin role %q: want system, user, tool or none", f)
		}
		p.roles |= 1 << role
	}
	return p, nil
}

// KVPinFromEnv reads OLLAMA_QWEN4_KV_PIN and _PIN_MAX (defaults
// system,user and 8192).
func KVPinFromEnv() (KVPin, error) {
	spec, ok := os.LookupEnv(envKVPin)
	if !ok || strings.TrimSpace(spec) == "" {
		spec = "system,user"
	}
	max := DefaultKVPinMax
	if s := strings.TrimSpace(os.Getenv(envKVPinMax)); s != "" {
		n, err := strconv.Atoi(s)
		if err != nil {
			return KVPin{}, fmt.Errorf("%s=%q: %w", envKVPinMax, s, err)
		}
		max = n
	}
	p, err := ParseKVPin(spec, max)
	if err != nil {
		return KVPin{}, fmt.Errorf("%s: %w", envKVPin, err)
	}
	return p, nil
}

// chatMarkers are the token IDs of Qwen 4's ChatML delimiters: each message
// opens with <|im_start|> followed by a single-token role name ("system",
// "user", "assistant", or "tool") and closes with <|im_end|>.
type chatMarkers struct {
	imStart, imEnd                int32
	system, user, assistant, tool int32
	ok                            bool
}

func chatMarkersFrom(tok *tokenizer.Tokenizer) chatMarkers {
	if tok == nil {
		return chatMarkers{}
	}
	var mk chatMarkers
	var ok bool
	if mk.imStart, ok = tok.GetSpecialToken("<|im_start|>"); !ok {
		return chatMarkers{}
	}
	if mk.imEnd, ok = tok.GetSpecialToken("<|im_end|>"); !ok {
		return chatMarkers{}
	}
	for _, x := range []struct {
		name string
		dst  *int32
	}{
		{"system", &mk.system},
		{"user", &mk.user},
		{"assistant", &mk.assistant},
		{"tool", &mk.tool},
	} {
		ids := tok.Encode(x.name, false)
		if len(ids) != 1 {
			return chatMarkers{}
		}
		*x.dst = ids[0]
	}
	mk.ok = true
	return mk
}

// step is the per-token ChatML role state machine: <|im_start|> enters
// roleAwaitRole, the next token picks the message role, every body token keeps
// that role, and <|im_end|> closes the message (belonging to that role).
func (mk chatMarkers) step(pin KVPin) cache.PinStep {
	return func(state uint8, id int32) (uint8, bool) {
		if id == mk.imStart {
			return roleAwaitRole, false
		}
		if id == mk.imEnd {
			return roleNone, pin.pins(state)
		}
		if state == roleAwaitRole {
			switch id {
			case mk.system:
				return roleSystem, pin.pins(roleSystem)
			case mk.user:
				return roleUser, pin.pins(roleUser)
			case mk.assistant:
				return roleAssistant, false
			case mk.tool:
				return roleTool, pin.pins(roleTool)
			default:
				return roleNone, false
			}
		}
		return state, pin.pins(state)
	}
}

// SetKVPin sets the pinned roles of new tiered caches.
func (m *Model) SetKVPin(p KVPin) { m.kvPin = p }

// KVPin returns the pin setting of new caches.
func (m *Model) KVPin() KVPin { return m.kvPin }

// newPins is one sequence's pin set for its tiered caches, nil when pins
// are off or the tokenizer lacks the ChatML markers.
func (m *Model) newPins() *cache.Pins {
	if m.kvTiers == nil || !m.kvPin.Enabled() {
		return nil
	}
	if !m.markers.ok {
		if !m.pinWarned {
			m.pinWarned = true
			slog.Warn("qwen4 tiered KV: ChatML markers missing from the tokenizer, no tokens pinned")
		}
		return nil
	}
	return cache.NewPins(m.markers.step(m.kvPin), m.kvPin.Max)
}

// observePins hands each row's token IDs of this forward to its pin set
// (through the first full-attention layer's cache) before the caches update.
func (m *Model) observePins(b *batch.Batch, caches []cache.Layer) {
	if caches == nil || b.InputIDs == nil || m.kvTiers == nil {
		return
	}
	first := -1
	for i, layer := range m.Layers {
		if layer != nil && layer.Attention != nil {
			first = i
			break
		}
	}
	if first < 0 || first >= len(caches) {
		return
	}
	pins := cache.LayerPins(caches[first])
	for r, p := range pins {
		if p == nil {
			continue
		}
		n := b.InputIDs.Dim(1)
		if r < len(b.SeqQueryLens) {
			n = int(b.SeqQueryLens[r])
		}
		p.ResolveSettled()
		p.Observe(int(b.SeqOffsets[r]), b.InputIDs.Slice(mlx.Slice(r, r+1), mlx.Slice(0, n)), n)
	}
}
