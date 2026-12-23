package api

import (
	"context"
	"net/http"
)

// InklingSetting is one setting of the Inkling fork as the server process
// sees it: GET or POST /api/inkling/settings.
type InklingSetting struct {
	Group   string `json:"group"`
	Name    string `json:"name"`    // environment variable
	Value   string `json:"value"`   // effective value at the next model load
	Default string `json:"default"` // value when the variable is unset
	Source  string `json:"source"`  // "env", "model", "plan" or "default"
	Help    string `json:"help"`
	Unused  string `json:"unused,omitempty"` // why the current configuration ignores it
	Error   string `json:"error,omitempty"`  // the value does not parse; the model will not load
}

// InklingSettingsRequest asks for the settings as they apply to Model
// (optional). GET /api/inkling/settings?model=name is the same request.
type InklingSettingsRequest struct {
	Model string `json:"model,omitempty"`
}

// InklingSettingsResponse is the reply of GET /api/inkling/settings.
type InklingSettingsResponse struct {
	Model    string           `json:"model,omitempty"`
	Settings []InklingSetting `json:"settings"`
	Note     string           `json:"note,omitempty"`
}

// InklingSettings reads the server's Inkling settings. model (optional) adds
// that model's Modelfile parameters (expert_mode). A stock Ollama server
// answers 404.
func (c *Client) InklingSettings(ctx context.Context, model string) (*InklingSettingsResponse, error) {
	var resp InklingSettingsResponse
	if err := c.do(ctx, http.MethodPost, "/api/inkling/settings", InklingSettingsRequest{Model: model}, &resp); err != nil {
		return nil, err
	}
	return &resp, nil
}

// InklingExpertsResponse is the live expert event feed of a loaded Inkling
// model with the SSD expert cache: GET /api/inkling/experts?since=<forward>
// on the server (proxied from the runner's GET /v1/inkling/experts). Records
// cover decode forwards only; prefill forwards add to Prefill. Schema and an
// example: EXPERT-EVENTS.md.
type InklingExpertsResponse struct {
	Available bool   `json:"available"`
	Model     string `json:"model,omitempty"` // set by the server
	Note      string `json:"note,omitempty"`

	Forward   uint64 `json:"forward"` // latest finished forward (decode or prefill)
	Since     uint64 `json:"since"`
	Oldest    uint64 `json:"oldest"`    // oldest decode forward the ring still holds
	Capacity  int    `json:"capacity"`  // decode forwards the ring holds
	Truncated bool   `json:"truncated"` // decode forwards after since are missing (limit or ring wrap)

	Layers    int                  `json:"layers"`
	Experts   int                  `json:"experts"`
	TopK      int                  `json:"top_k"`
	Passes    int                  `json:"passes"`
	Mode      string               `json:"mode"` // exact, threshold or fast
	Threshold string               `json:"threshold,omitempty"`
	Prefetch  string               `json:"prefetch"`
	Plan      []InklingExpertVisit `json:"plan"`  // (layer, pass) of each visit index
	Slots     []int                `json:"slots"` // expert slots per layer
	SlotBytes int64                `json:"slot_bytes"`
	SlotMB    float64              `json:"slot_mb"`

	PrefillTokens uint64              `json:"prefill_tokens"`
	Decode        InklingExpertTotals `json:"decode"`
	Prefill       InklingExpertTotals `json:"prefill"`

	Records       []InklingExpertRecord `json:"records"`
	Stats         *InklingExpertStats   `json:"stats,omitempty"`
	Resident      [][]int               `json:"resident"` // per layer: resident expert ids after Forward
	ResidentCount []int                 `json:"resident_count"`
}

// InklingExpertVisit is one MoE visit of the execution plan.
type InklingExpertVisit struct {
	Layer int `json:"layer"`
	Pass  int `json:"pass"`
}

// InklingExpertTotals are cumulative counters of decode or prefill forwards.
type InklingExpertTotals struct {
	Forwards   uint64 `json:"forwards"`
	Tokens     uint64 `json:"tokens"`
	Routes     uint64 `json:"routes"`
	Hits       uint64 `json:"hits"`
	Misses     uint64 `json:"misses"`
	Dropped    uint64 `json:"dropped"`
	Loads      uint64 `json:"loads"`
	ReadWaitUS int64  `json:"read_wait_us"`
}

// InklingExpertRecord is one (decode forward, MoE visit). Expert sets are
// ascending id lists.
type InklingExpertRecord struct {
	Forward uint64 `json:"forward"`
	Tokens  int    `json:"tokens"` // tokens of the forward (rows x tokens per row)
	Visit   int    `json:"visit"`
	Layer   int    `json:"layer"`
	Pass    int    `json:"pass"`
	Rows    int    `json:"rows"`

	IDs []int     `json:"ids"` // row 0's chosen experts, heaviest first
	W   []float32 `json:"w"`   // row 0's normalized weights (sum 1)

	ChosenIDs     []int `json:"chosen_ids"`             // chosen by any row
	ResidentIDs   []int `json:"resident_ids,omitempty"` // the layer's residency before the visit's reads
	HitIDs        []int `json:"hit_ids"`                // chosen and resident
	LoadedIDs     []int `json:"loaded_ids"`             // chosen, not resident, read into slots
	PrefetchedIDs []int `json:"prefetched_ids"`         // loaded from the prefetch staging pool
	WaitedIDs     []int `json:"waited_ids"`             // loaded by an on-demand SSD read
	SkippedIDs    []int `json:"skipped_ids"`            // chosen, not resident, dropped by the threshold rule
	PredictedIDs  []int `json:"predicted_ids"`          // queued for prefetch for this visit
	WastedIDs     []int `json:"wasted_ids"`             // predicted but not used by this visit

	Routes     int   `json:"routes"`
	Hits       int   `json:"hits"`
	Misses     int   `json:"misses"`
	Dropped    int   `json:"dropped"`
	Loads      int   `json:"loads"`
	ReadWaitUS int64 `json:"read_wait_us"`
}

// InklingExpertStats is a copy of the runner's expert cache counters taken
// at the end of forward AtForward (cumulative since load).
type InklingExpertStats struct {
	AtForward         uint64  `json:"at_forward"`
	Mode              string  `json:"mode"`
	Tokens            uint64  `json:"tokens"`
	Forwards          uint64  `json:"forwards"`
	Routes            uint64  `json:"routes"`
	Hits              uint64  `json:"hits"`
	Misses            uint64  `json:"misses"`
	HitRate           float64 `json:"hit_rate"`
	Loads             uint64  `json:"loads"`
	Dropped           uint64  `json:"dropped"`
	DroppedMass       float64 `json:"dropped_mass"`
	TokenVisits       uint64  `json:"token_visits"`
	Reads             int64   `json:"reads"`
	BytesRead         int64   `json:"bytes_read"`
	ReadWaitUS        int64   `json:"read_wait_us"`
	Slots             int     `json:"slots"`
	SlotBytes         int64   `json:"slot_bytes"`
	PrefetchReads     uint64  `json:"prefetch_reads"`
	PrefetchServed    uint64  `json:"prefetch_served"`
	PrefetchWasted    uint64  `json:"prefetch_wasted"`
	PrefetchCancelled uint64  `json:"prefetch_cancelled"`
}

// Qwen4AdapterInfo describes a configured or loaded Qwen 4 runtime LoRA adapter.
type Qwen4AdapterInfo struct {
	Name    string  `json:"name"`
	Path    string  `json:"path,omitempty"`
	Rank    int     `json:"rank,omitempty"`
	Alpha   float64 `json:"alpha,omitempty"`
	Scale   float32 `json:"scale,omitempty"`
	Modules int     `json:"modules,omitempty"`
}

// Qwen4AdaptersResponse is the reply of GET /api/qwen4/adapters.
type Qwen4AdaptersResponse struct {
	Model      string             `json:"model,omitempty"`
	Configured []Qwen4AdapterInfo `json:"configured"`
	Loaded     []Qwen4AdapterInfo `json:"loaded"`
	Error      string             `json:"error,omitempty"`
}
