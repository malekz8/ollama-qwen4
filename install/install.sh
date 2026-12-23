#!/bin/zsh
# Install the Inkling fork of Ollama as a login service BESIDE the stock Ollama.app.
#   - copies ./ollama and build/lib/ollama to ~/.local/ollama-inkling/{bin,lib}
#   - LaunchAgent com.locallama.ollama-inkling: `ollama serve` on 127.0.0.1:11435, same model store as stock
#     (~/.ollama/models), started at login, restarted if it crashes
#   - a memory watchdog in the same agent: if macOS memory pressure stays CRITICAL for 5 s it stops only the
#     fork's model runner (the server stays up; the next request reloads)
# Stock Ollama.app on 11434 is not touched (still auto-updates). Uninstall: install/uninstall.sh
# Re-run after rebuilding the fork to update the installed copy. Options (env): PORT=11435 BUDGET_MB=2500
# (a number or auto[:MIN-MAX]) CTX=32768 KV=tiered WEB=duckduckgo|ollama|off NVFP4=act|weight
# VISITS=<per-visit taus, e.g. v0-5=0.16+v42-47=0.12> TILE=1|8 (decode projection tile). LORA=name=path[,name=path]
# (Inkling runtime LoRAs; requests opt in with options.adapter=name), LORA=off removes them. QWEN4_LORA=name=dir[,...]
# (Qwen 4 runtime LoRAs, PEFT dirs), QWEN4_LORA=off removes them. A LORA entry may also be a PEFT dir; one that covers
# the experts rides with the expert slots, its LoRA slices on top of the expert budget (+~5%; to take them out of it
# instead, set OLLAMA_INKLING_LORA_EXPERT_BUDGET=shared in the plist). LENIENT=<delta> (lenient draft
# acceptance) MLXCACHE=<MB> (MLX buffer cache cap) PREFETCH_MB=<MB> (prefetch pool) QMV=on. Qwen 4:
# QWEN4_BUDGET_MB (2750) QWEN4_PREFETCH_N (4) QWEN4_MLX_CACHE_MB (256) QWEN4_TAU=<threshold weight> QWEN4_LENIENT=<delta|off> (Qwen 4's own lenient
# acceptance, in place of LENIENT) QWEN4_DRAFT_TAU=<tau|off> QWEN4_DRAFT_VOCAB=<draft_vocab.json|off> QWEN4_EVICT=lru|lfu:D
# (empty = the package default; the 2026-12-05 < 0.05-KLD setting is LENIENT 0.5, DRAFT_TAU 0.1, DRAFT_VOCAB on,
# PREFETCH_N 8, EVICT lfu:0.95). QWEN4_MTP_FILE=<mtp.safetensors|off> (replacement MTP head, e.g. the Dec 7 update
# converted by runs/qwen4/mtp1207/gguf_mtp_to_mlx.py) QWEN4_SLACK=<eps|off> (slack acceptance min(1,(1+eps)p/q));
# the 2026-12-07 setting: Q5_K MTP file, QWEN4_LENIENT off, QWEN4_SLACK 0.3, QWEN4_BUDGET_MB 2864.
# QWEN4_SLOT_PLAN=<plan.json|weights|uniform|off> QWEN4_READERS=<n> QWEN4_READ_CHUNK_KB=<kb> (uneven layer slot plan
# and the NVMe read pool; the 2026-12-18 30 tok/s setting adds the fitted runs/qwen4/slot_plan_5200.json with a 5200 MB
# budget, 16 readers and 256 KB chunks). A re-run keeps the installed service's values for the options you do not pass.
set -euo pipefail
repo="${0:A:h:h}"
dest="$HOME/.local/ollama-inkling"
label="com.locallama.ollama-inkling"
plist="$HOME/Library/LaunchAgents/$label.plist"
installed() {   # value of an env var in the installed service, if any
  [[ -f "$plist" ]] && plutil -extract "EnvironmentVariables.$1" raw -o - "$plist" 2>/dev/null || true
}
old_host="$(installed OLLAMA_HOST)"
port="${PORT:-${old_host##*:}}"; port="${port:-11435}"
budget="${BUDGET_MB:-$(installed OLLAMA_INKLING_EXPERT_BUDGET_MB)}"; budget="${budget:-2500}"
ctx="${CTX:-$(installed OLLAMA_CONTEXT_LENGTH)}"; ctx="${ctx:-32768}"   # context cap (KV grows with use)
kv="${KV-$(installed OLLAMA_INKLING_KV)}"        # KV=tiered: age-tiered global-layer KV (q8/q4, system+user pinned bf16)
web="${WEB-$(installed OLLAMA_INKLING_WEB)}"     # web_search/web_fetch backend (default duckduckgo)
nvfp4="${NVFP4-$(installed OLLAMA_INKLING_NVFP4)}"   # oQ4e NVFP4 experts: act (default) or weight
visits="${VISITS-$(installed OLLAMA_INKLING_THRESHOLD_VISITS)}"   # per-visit threshold taus
tile="${TILE-$(installed OLLAMA_INKLING_DECODE_TILE)}"   # 1: unpadded single-row decode projections
lenient="${LENIENT-$(installed OLLAMA_SPEC_LENIENT)}"   # lenient draft acceptance delta (off when empty)
mlxcache="${MLXCACHE-$(installed OLLAMA_INKLING_MLX_CACHE_MB)}"   # MLX buffer cache cap in MB (default 512)
pfmb="${PREFETCH_MB-$(installed OLLAMA_INKLING_PREFETCH_MB)}"   # prefetch staging pool in MB (default 128)
qmv="${QMV-$(installed OLLAMA_INKLING_NVFP4_QMV)}"   # on: custom NVFP4 gather QMV (bit-identical)
# Qwen 4 (qwen4_exp, SSD experts): slot budget, look-ahead prefetch width, MLX cache cap. Defaults = the
# GSM8K-gated 2026-12-04 settings (threshold mode 0.08 is the package default).
q4budget="${QWEN4_BUDGET_MB:-$(installed OLLAMA_QWEN4_EXPERT_BUDGET_MB)}"; q4budget="${q4budget:-2750}"
q4pfn="${QWEN4_PREFETCH_N:-$(installed OLLAMA_QWEN4_PREFETCH_N)}"; q4pfn="${q4pfn:-4}"
q4cache="${QWEN4_MLX_CACHE_MB:-$(installed OLLAMA_QWEN4_MLX_CACHE_MB)}"; q4cache="${q4cache:-256}"
q4lenient="${QWEN4_LENIENT-$(installed OLLAMA_QWEN4_SPEC_LENIENT)}"
q4tau="${QWEN4_TAU-$(installed OLLAMA_QWEN4_EXPERT_TAU)}"
q4dtau="${QWEN4_DRAFT_TAU-$(installed OLLAMA_QWEN4_DRAFT_TAU)}"
q4vocab="${QWEN4_DRAFT_VOCAB-$(installed OLLAMA_QWEN4_DRAFT_VOCAB)}"; [[ "$q4vocab" == off ]] && q4vocab=""
q4evict="${QWEN4_EVICT-$(installed OLLAMA_QWEN4_EVICT)}"
q4mtp="${QWEN4_MTP_FILE-$(installed OLLAMA_QWEN4_MTP_FILE)}"; [[ "$q4mtp" == off ]] && q4mtp=""
q4slack="${QWEN4_SLACK-$(installed OLLAMA_QWEN4_SPEC_SLACK)}"; [[ "$q4slack" == off ]] && q4slack=""
if [[ -n "$q4mtp" ]] && [[ ! -f "$q4mtp" || ! -f "$q4mtp.quant.json" ]]; then
  echo "QWEN4_MTP_FILE: missing $q4mtp or its .quant.json" >&2; exit 1
fi
q4lora="${QWEN4_LORA-$(installed OLLAMA_QWEN4_LORA)}"; [[ "$q4lora" == off ]] && q4lora=""   # name=PEFT dir, comma-separated
q4plan="${QWEN4_SLOT_PLAN-$(installed OLLAMA_QWEN4_SLOT_PLAN)}"; [[ "$q4plan" == off ]] && q4plan=""
q4readers="${QWEN4_READERS-$(installed OLLAMA_QWEN4_EXPERT_READERS)}"
q4chunk="${QWEN4_READ_CHUNK_KB-$(installed OLLAMA_QWEN4_READ_CHUNK_KB)}"
if [[ -n "$q4plan" && "$q4plan" != uniform && "$q4plan" != auto* && ! -f "$q4plan" ]]; then
  echo "QWEN4_SLOT_PLAN: missing plan file $q4plan" >&2; exit 1
fi
lora="${LORA-$(installed OLLAMA_INKLING_LORA)}"   # name=path of a runtime LoRA GGUF (pi=~/models/.../pi-lora-F16.gguf), off = none
[[ "$lora" == off ]] && lora=""

[[ -x "$repo/ollama" ]] || { echo "build the fork first: go build -o ollama . (in $repo)" >&2; exit 1; }
[[ -f "$repo/build/lib/ollama/mlx_metal_v4/libmlx.dylib" ]] || { echo "missing $repo/build/lib/ollama (CMake build)" >&2; exit 1; }
if lsof -nP -iTCP:$port -sTCP:LISTEN >/dev/null 2>&1 && ! launchctl print "gui/$UID/$label" >/dev/null 2>&1; then
  echo "port $port is in use by another program; pass PORT=..." >&2; exit 1
fi

launchctl bootout "gui/$UID/$label" 2>/dev/null || true
mkdir -p "$dest/bin" "$dest/lib" "$HOME/Library/Logs"
rm -rf "$dest/lib/ollama.new"
cp -R "$repo/build/lib/ollama" "$dest/lib/ollama.new"
rm -rf "$dest/lib/ollama"; mv "$dest/lib/ollama.new" "$dest/lib/ollama"
cp "$repo/ollama" "$dest/bin/ollama.new"; mv "$dest/bin/ollama.new" "$dest/bin/ollama"
cp "$repo/install/run-service.sh" "$dest/bin/run-service.sh"; chmod +x "$dest/bin/run-service.sh"
git -C "$repo" rev-parse --short HEAD > "$dest/VERSION" 2>/dev/null || true

cat > "$plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$label</string>
  <key>ProgramArguments</key>
  <array><string>/bin/zsh</string><string>$dest/bin/run-service.sh</string></array>
  <key>EnvironmentVariables</key>
  <dict>
    <key>OLLAMA_HOST</key><string>127.0.0.1:$port</string>
    <key>OLLAMA_NOPRUNE</key><string>1</string>
    <key>OLLAMA_MAX_LOADED_MODELS</key><string>1</string>
    <key>OLLAMA_NUM_PARALLEL</key><string>1</string>
    <key>OLLAMA_KEEP_ALIVE</key><string>5m</string>
    <key>OLLAMA_INKLING_EXPERT_BUDGET_MB</key><string>$budget</string>
    <key>OLLAMA_CONTEXT_LENGTH</key><string>$ctx</string>
$([[ -n "$kv" ]] && echo "    <key>OLLAMA_INKLING_KV</key><string>$kv</string>")
$([[ -n "$web" ]] && echo "    <key>OLLAMA_INKLING_WEB</key><string>$web</string>")
$([[ -n "$nvfp4" ]] && echo "    <key>OLLAMA_INKLING_NVFP4</key><string>$nvfp4</string>")
$([[ -n "$visits" ]] && echo "    <key>OLLAMA_INKLING_THRESHOLD_VISITS</key><string>$visits</string>")
$([[ -n "$tile" ]] && echo "    <key>OLLAMA_INKLING_DECODE_TILE</key><string>$tile</string>")
$([[ -n "$lenient" ]] && echo "    <key>OLLAMA_SPEC_LENIENT</key><string>$lenient</string>")
$([[ -n "$mlxcache" ]] && echo "    <key>OLLAMA_INKLING_MLX_CACHE_MB</key><string>$mlxcache</string>")
$([[ -n "$pfmb" ]] && echo "    <key>OLLAMA_INKLING_PREFETCH_MB</key><string>$pfmb</string>")
$([[ -n "$qmv" ]] && echo "    <key>OLLAMA_INKLING_NVFP4_QMV</key><string>$qmv</string>")
$([[ -n "$lora" ]] && echo "    <key>OLLAMA_INKLING_LORA</key><string>$lora</string>")
    <key>OLLAMA_QWEN4_EXPERT_BUDGET_MB</key><string>$q4budget</string>
    <key>OLLAMA_QWEN4_PREFETCH_N</key><string>$q4pfn</string>
    <key>OLLAMA_QWEN4_MLX_CACHE_MB</key><string>$q4cache</string>
$([[ -n "$q4lenient" ]] && echo "    <key>OLLAMA_QWEN4_SPEC_LENIENT</key><string>$q4lenient</string>")
$([[ -n "$q4tau" ]] && echo "    <key>OLLAMA_QWEN4_EXPERT_TAU</key><string>$q4tau</string>")
$([[ -n "$q4dtau" ]] && echo "    <key>OLLAMA_QWEN4_DRAFT_TAU</key><string>$q4dtau</string>")
$([[ -n "$q4vocab" ]] && echo "    <key>OLLAMA_QWEN4_DRAFT_VOCAB</key><string>$q4vocab</string>")
$([[ -n "$q4evict" ]] && echo "    <key>OLLAMA_QWEN4_EVICT</key><string>$q4evict</string>")
$([[ -n "$q4mtp" ]] && echo "    <key>OLLAMA_QWEN4_MTP_FILE</key><string>$q4mtp</string>")
$([[ -n "$q4slack" ]] && echo "    <key>OLLAMA_QWEN4_SPEC_SLACK</key><string>$q4slack</string>")
$([[ -n "$q4lora" ]] && echo "    <key>OLLAMA_QWEN4_LORA</key><string>$q4lora</string>")
$([[ -n "$q4plan" ]] && echo "    <key>OLLAMA_QWEN4_SLOT_PLAN</key><string>$q4plan</string>")
$([[ -n "$q4readers" ]] && echo "    <key>OLLAMA_QWEN4_EXPERT_READERS</key><string>$q4readers</string>")
$([[ -n "$q4chunk" ]] && echo "    <key>OLLAMA_QWEN4_READ_CHUNK_KB</key><string>$q4chunk</string>")
  </dict>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><dict><key>SuccessfulExit</key><false/></dict>
  <key>ThrottleInterval</key><integer>10</integer>
  <key>StandardOutPath</key><string>$HOME/Library/Logs/ollama-inkling.log</string>
  <key>StandardErrorPath</key><string>$HOME/Library/Logs/ollama-inkling.log</string>
</dict>
</plist>
PLIST

# bootout returns before the old job is gone; bootstrapping too early fails with "5: Input/output error"
for i in {1..20}; do
  launchctl print "gui/$UID/$label" >/dev/null 2>&1 || break
  sleep 0.5
done
for i in 1 2 3; do
  launchctl bootstrap "gui/$UID" "$plist" && break
  [[ $i == 3 ]] && { echo "launchctl bootstrap failed; see ~/Library/Logs/ollama-inkling.log" >&2; exit 1; }
  sleep 1
done
for i in {1..40}; do
  curl -sf "http://127.0.0.1:$port/api/version" >/dev/null && break
  sleep 0.5
done
if curl -sf "http://127.0.0.1:$port/api/version" >/dev/null; then
  echo "ollama-inkling $(cat "$dest/VERSION" 2>/dev/null) is serving on http://127.0.0.1:$port (expert budget $budget MB, ctx $ctx${kv:+, KV $kv}${web:+, web $web}${nvfp4:+, NVFP4 $nvfp4})"
  echo "  OLLAMA_HOST=127.0.0.1:$port $dest/bin/ollama run inkling2-mini:oq4e"
  echo "  log: ~/Library/Logs/ollama-inkling.log   uninstall: $repo/install/uninstall.sh"
else
  echo "service did not come up; see ~/Library/Logs/ollama-inkling.log" >&2; exit 1
fi
