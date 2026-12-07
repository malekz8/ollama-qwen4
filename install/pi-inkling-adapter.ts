// Pi extension for pi-inkling.sh: asks the fork for the Pi LoRA that matches the reasoning effort.
//
// harness-hub trained two Inkling Pi adapters: the preview (step 200) at reasoning effort "none" and the
// final pi-adapted (step 100) at effort "high". The service loads them as OLLAMA_INKLING_LORA names
// (pi-preview, pi). INKLING_PI_ADAPTERS (JSON, effort -> name) overrides the table; an effort missing
// from it runs without an adapter. Thinking "off" is sent as effort "none" explicitly, because the
// fork's chat template otherwise defaults to "high".
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

const DEFAULT_TABLE: Record<string, string> = { none: "pi-preview", high: "pi" };

function table(): Record<string, string> {
  try {
    const t = JSON.parse(process.env.INKLING_PI_ADAPTERS || "null");
    if (t && typeof t === "object") return t;
  } catch {
    // fall through to the default
  }
  return DEFAULT_TABLE;
}

export default function (pi: ExtensionAPI) {
  const adapters = table();
  pi.on("before_provider_request", (event) => {
    const payload = event.payload as Record<string, unknown> | undefined;
    if (!payload || typeof payload !== "object" || !Array.isArray(payload.messages)) return undefined;
    const raw = String(payload.reasoning_effort ?? "none").toLowerCase();
    const effort = raw === "minimal" || raw === "off" ? "none" : raw;
    const adapter = adapters[effort];
    const out: Record<string, unknown> = { ...payload, reasoning_effort: effort };
    if (adapter) out.adapter = adapter;
    else delete out.adapter;
    return out;
  });
}
