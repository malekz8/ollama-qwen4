#!/bin/zsh
# Install the dedicated Qwen4-only Ollama build as a standalone login service.
#   - copies ./ollama to ~/.local/ollama-qwen4/bin/ollama-qwen4
#   - copies build/lib/ollama to ~/.local/ollama-qwen4/lib/ollama
#   - copies any local slot plan file into ~/.local/ollama-qwen4/share/ (outside ~/Desktop, TCC- & iCloud-safe)
#   - LaunchAgent com.locallama.ollama-qwen4 on 127.0.0.1:11510 (shares ~/.ollama/models)
#   - 5 s CRITICAL memory-pressure watchdog stopping only the runner child process
# Does NOT touch stock Ollama.app (11434) or com.locallama.ollama-inkling (11435).
#
# Re-running keeps installed env values for any option not passed. Options (env):
#   PORT=11510 CTX=65536 KEEP_ALIVE=-1 MAX_LOADED=1
#   QWEN4_KV=tiered QWEN4_KV_HARD_REJECT=0.25 QWEN4_KV_PIN=system,user QWEN4_KV_PIN_MAX=8192
#   QWEN4_BUDGET_MB=3500 (or auto:2000-5000) QWEN4_TAU=0.08 QWEN4_MLX_CACHE_MB=96
#   QWEN4_PREFETCH=tau QWEN4_PREFETCH_N=6 QWEN4_EVICT=lfu:0.95
#   QWEN4_READERS=16 QWEN4_READ_CHUNK_KB=256
#   QWEN4_DRAFT_TAU=0.105 QWEN4_DRAFT_TAU_STEP=0.015 QWEN4_DRAFT_ROUGH=0.30 QWEN4_MAX_DRAFT=6
#   QWEN4_DRAFT_VOCAB=<path|off> QWEN4_MTP_FILE=<path|off>
#   QWEN4_LENIENT=off QWEN4_SLACK=off QWEN4_KL_MU=0.75 QWEN4_KL_TARGET=0.022
#   QWEN4_LORA=name=dir[,...] (or off)
#   QWEN4_SLOT_PLAN=<path|weights|uniform|off>
#   WEB=duckduckgo|ollama|off
set -euo pipefail

repo="${0:A:h:h}"
dest="$HOME/.local/ollama-qwen4"
label="com.locallama.ollama-qwen4"
plist="$HOME/Library/LaunchAgents/$label.plist"
log_path="$HOME/Library/Logs/ollama-qwen4.log"

installed() {
  [[ -f "$plist" ]] && plutil -extract "EnvironmentVariables.$1" raw -o - "$plist" 2>/dev/null || true
}

old_host="$(installed OLLAMA_HOST)"
port="${PORT:-${old_host##*:}}"; port="${port:-11510}"
ctx="${CTX:-$(installed OLLAMA_CONTEXT_LENGTH)}"; ctx="${ctx:-65536}"
keep_alive="${KEEP_ALIVE:-$(installed OLLAMA_KEEP_ALIVE)}"; keep_alive="${keep_alive:--1}"
max_loaded="${MAX_LOADED:-$(installed OLLAMA_MAX_LOADED_MODELS)}"; max_loaded="${max_loaded:-1}"
web="${WEB-$(installed OLLAMA_INKLING_WEB)}"
q4kv="${QWEN4_KV:-$(installed OLLAMA_QWEN4_KV)}"; q4kv="${q4kv:-tiered}"; [[ "$q4kv" == off ]] && q4kv="bf16"
q4kv_hard="${QWEN4_KV_HARD_REJECT:-$(installed OLLAMA_QWEN4_KV_HARD_REJECT)}"; q4kv_hard="${q4kv_hard:-0.25}"
q4kv_pin="${QWEN4_KV_PIN:-$(installed OLLAMA_QWEN4_KV_PIN)}"; q4kv_pin="${q4kv_pin:-system,user}"
q4kv_pin_max="${QWEN4_KV_PIN_MAX:-$(installed OLLAMA_QWEN4_KV_PIN_MAX)}"; q4kv_pin_max="${q4kv_pin_max:-8192}"

q4budget="${QWEN4_BUDGET_MB:-$(installed OLLAMA_QWEN4_EXPERT_BUDGET_MB)}"; q4budget="${q4budget:-3000}"
q4tau="${QWEN4_TAU:-$(installed OLLAMA_QWEN4_EXPERT_TAU)}"; q4tau="${q4tau:-0.085}"
q4boundary="${QWEN4_EXACT_BOUNDARY_LAYERS:-$(installed OLLAMA_QWEN4_EXACT_BOUNDARY_LAYERS)}"; q4boundary="${q4boundary:-1:1}"
q4dry="${QWEN4_DRY-$(installed OLLAMA_QWEN4_DRY)}"; [[ "$q4dry" == off ]] && q4dry=""
q4dflash="${QWEN4_DFLASH_DIR-$(installed OLLAMA_QWEN4_DFLASH_DIR)}"; [[ "$q4dflash" == off ]] && q4dflash=""
q4cache="${QWEN4_MLX_CACHE_MB:-$(installed OLLAMA_QWEN4_MLX_CACHE_MB)}"; q4cache="${q4cache:-64}"
q4pchunk="${QWEN4_PREFILL_CHUNK:-$(installed OLLAMA_QWEN4_PREFILL_CHUNK)}"; q4pchunk="${q4pchunk:-256}"; [[ "$q4pchunk" == off ]] && q4pchunk=""
q4pf="${QWEN4_PREFETCH-$(installed OLLAMA_QWEN4_PREFETCH)}"; q4pf="${q4pf:-tau}"
q4pfn="${QWEN4_PREFETCH_N:-$(installed OLLAMA_QWEN4_PREFETCH_N)}"; q4pfn="${q4pfn:-6}"
q4evict="${QWEN4_EVICT:-$(installed OLLAMA_QWEN4_EVICT)}"; q4evict="${q4evict:-lfu:0.95}"
q4readers="${QWEN4_READERS:-$(installed OLLAMA_QWEN4_EXPERT_READERS)}"; q4readers="${q4readers:-16}"
q4chunk="${QWEN4_READ_CHUNK_KB:-$(installed OLLAMA_QWEN4_READ_CHUNK_KB)}"; q4chunk="${q4chunk:-256}"
q4dtau="${QWEN4_DRAFT_TAU:-$(installed OLLAMA_QWEN4_DRAFT_TAU)}"; q4dtau="${q4dtau:-0.125}"
q4dstep="${QWEN4_DRAFT_TAU_STEP:-$(installed OLLAMA_QWEN4_DRAFT_TAU_STEP)}"; q4dstep="${q4dstep:-0.015}"
q4drough="${QWEN4_DRAFT_ROUGH:-$(installed OLLAMA_QWEN4_DRAFT_ROUGH)}"; q4drough="${q4drough:-0.45}"
q4maxdraft="${QWEN4_MAX_DRAFT:-$(installed OLLAMA_QWEN4_MAX_DRAFT)}"; q4maxdraft="${q4maxdraft:-6}"
default_vocab="$HOME/models/Qwen4-35B-A3B-mtp-bf16/draft_vocab.json"
q4vocab="${QWEN4_DRAFT_VOCAB-$(installed OLLAMA_QWEN4_DRAFT_VOCAB)}"
if [[ -z "$q4vocab" && -f "$default_vocab" ]]; then q4vocab="$default_vocab"; fi
[[ "$q4vocab" == off ]] && q4vocab=""
q4vbits="${QWEN4_DRAFT_VOCAB_BITS:-$(installed OLLAMA_QWEN4_DRAFT_VOCAB_BITS)}"; q4vbits="${q4vbits:-4}"; [[ "$q4vbits" == off ]] && q4vbits=""
default_mtp="$HOME/models/Qwen4-35B-A3B-mtp-1207/mtp-Q4_g64.safetensors"
[[ ! -f "$default_mtp" ]] && default_mtp="$HOME/models/Qwen4-35B-A3B-mtp-1207/mtp-Q5_K.safetensors"
q4mtp="${QWEN4_MTP_FILE-$(installed OLLAMA_QWEN4_MTP_FILE)}"
if [[ -z "$q4mtp" && -f "$default_mtp" ]]; then q4mtp="$default_mtp"; fi
[[ "$q4mtp" == off ]] && q4mtp=""
default_mtp_exp="$repo/runs/qwen4/mtp_q5k_top160.json"
q4mtpexp="${QWEN4_MTP_EXPERTS-$(installed OLLAMA_QWEN4_MTP_EXPERTS)}"
if [[ -z "$q4mtpexp" && -f "$default_mtp_exp" ]]; then q4mtpexp="$default_mtp_exp"; fi
[[ "$q4mtpexp" == off ]] && q4mtpexp=""
q4lenient="${QWEN4_LENIENT:-$(installed OLLAMA_QWEN4_SPEC_LENIENT)}"; q4lenient="${q4lenient:-off}"
q4slack="${QWEN4_SLACK:-$(installed OLLAMA_QWEN4_SPEC_SLACK)}"; [[ "$q4slack" == off ]] && q4slack=""
q4klmu="${QWEN4_KL_MU:-$(installed OLLAMA_QWEN4_KL_MU)}"; q4klmu="${q4klmu:-0.40}"; [[ "$q4klmu" == off ]] && q4klmu=""
q4kltarget="${QWEN4_KL_TARGET:-$(installed OLLAMA_QWEN4_KL_TARGET)}"; q4kltarget="${q4kltarget:-0.025}"; [[ "$q4kltarget" == off ]] && q4kltarget=""
default_lora="$HOME/models/Qwen4-35B-A3B-pi-adapted-lora"
default_unbound="$HOME/models/Qwen4-35B-A3B-Unbound-LoRA/14_v1_4_dpo.safetensors"
q4lora="${QWEN4_LORA-$(installed OLLAMA_QWEN4_LORA)}"
if [[ -z "$q4lora" ]]; then
  parts=()
  [[ -d "$default_lora" ]] && parts+=("pi=$default_lora")
  [[ -f "$default_unbound" ]] && parts+=("unbound14=$default_unbound")
  q4lora="${(j:,:)parts}"
fi
[[ "$q4lora" == off ]] && q4lora=""

default_plan="$repo/runs/qwen4/slot_plan_3000.json"
q4plan="${QWEN4_SLOT_PLAN-$(installed OLLAMA_QWEN4_SLOT_PLAN)}"
if [[ -z "$q4plan" && -f "$default_plan" ]]; then
  q4plan="$default_plan"
fi
[[ "$q4plan" == off ]] && q4plan=""

if [[ -n "$q4mtp" ]] && [[ ! -f "$q4mtp" || ! -f "$q4mtp.quant.json" ]]; then
  echo "QWEN4_MTP_FILE: missing $q4mtp or its .quant.json" >&2
  exit 1
fi
if [[ -n "$q4plan" && "$q4plan" != uniform && "$q4plan" != auto* && "$q4plan" != *=* && ! -f "$q4plan" ]]; then
  echo "QWEN4_SLOT_PLAN: missing plan file $q4plan" >&2
  exit 1
fi

[[ -x "$repo/ollama" ]] || { echo "build the fork first: GOFLAGS=-mod=mod GOPROXY=off GOTOOLCHAIN=local go build -o ollama . (in $repo)" >&2; exit 1; }
[[ -f "$repo/build/lib/ollama/mlx_metal_v4/libmlx.dylib" ]] || { echo "missing $repo/build/lib/ollama (CMake build)" >&2; exit 1; }
if lsof -nP -iTCP:$port -sTCP:LISTEN >/dev/null 2>&1 && ! launchctl print "gui/$UID/$label" >/dev/null 2>&1; then
  echo "port $port is in use by another program; pass PORT=..." >&2
  exit 1
fi

launchctl bootout "gui/$UID/$label" 2>/dev/null || true
mkdir -p "$dest/bin" "$dest/lib" "$dest/share" "$HOME/Library/Logs"

# Copy slot plan and MTP expert-filter files into ~/.local/ollama-qwen4/share/
# so the LaunchAgent never reads out of TCC-protected / iCloud-synced ~/Desktop.
if [[ -n "$q4plan" && -f "$q4plan" ]]; then
  plan_dest="$dest/share/$(basename "$q4plan")"
  if [[ "${q4plan:A}" != "${plan_dest:A}" ]]; then
    cp "$q4plan" "$plan_dest.new"
    mv "$plan_dest.new" "$plan_dest"
  fi
  q4plan="$plan_dest"
fi
if [[ -n "$q4mtpexp" && -f "$q4mtpexp" ]]; then
  mtpexp_dest="$dest/share/$(basename "$q4mtpexp")"
  if [[ "${q4mtpexp:A}" != "${mtpexp_dest:A}" ]]; then
    cp "$q4mtpexp" "$mtpexp_dest.new"
    mv "$mtpexp_dest.new" "$mtpexp_dest"
  fi
  q4mtpexp="$mtpexp_dest"
fi

rm -rf "$dest/lib/ollama.new"
cp -R "$repo/build/lib/ollama" "$dest/lib/ollama.new"
rm -rf "$dest/lib/ollama"
mv "$dest/lib/ollama.new" "$dest/lib/ollama"

cp "$repo/ollama" "$dest/bin/ollama-qwen4.new"
mv "$dest/bin/ollama-qwen4.new" "$dest/bin/ollama-qwen4"
chmod +x "$dest/bin/ollama-qwen4"

cat > "$dest/bin/run-service.sh" <<'WATCHDOG'
#!/bin/zsh
# LaunchAgent entry point: `ollama-qwen4 serve` plus a 5 s CRITICAL memory-pressure watchdog.
# On 5 consecutive seconds of CRITICAL pressure it stops only the runner child process;
# the server stays up and reloads on the next request.
dir="${0:A:h}"
"$dir/ollama-qwen4" serve &
srv=$!
trap 'kill $srv 2>/dev/null; wait $srv; exit 0' INT TERM
critical=0
while kill -0 $srv 2>/dev/null; do
  if [[ $(sysctl -n kern.memorystatus_vm_pressure_level) -ge 4 ]]; then
    critical=$((critical + 1))
    if [[ $critical -ge 5 ]]; then
      echo "$(date '+%F %T') WATCHDOG: critical memory pressure for 5 s, stopping the model runner" >&2
      pkill -P $srv
      critical=0
    fi
  else
    critical=0
  fi
  sleep 1
done
wait $srv
WATCHDOG
chmod +x "$dest/bin/run-service.sh"

git -C "$repo" rev-parse --short HEAD > "$dest/VERSION" 2>/dev/null || true

cat > "$plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$label</string>
  <key>ProcessType</key><string>Interactive</string>
  <key>LowPriorityIO</key><false/>
  <key>LowPriorityBackgroundIO</key><false/>
  <key>ProgramArguments</key>
  <array><string>/bin/zsh</string><string>$dest/bin/run-service.sh</string></array>
  <key>EnvironmentVariables</key>
  <dict>
    <key>OLLAMA_HOST</key><string>127.0.0.1:$port</string>
    <key>OLLAMA_NOPRUNE</key><string>1</string>
    <key>OLLAMA_MAX_LOADED_MODELS</key><string>$max_loaded</string>
    <key>OLLAMA_NUM_PARALLEL</key><string>1</string>
    <key>OLLAMA_KEEP_ALIVE</key><string>$keep_alive</string>
    <key>OLLAMA_CONTEXT_LENGTH</key><string>$ctx</string>
    <key>OLLAMA_QWEN4_KV</key><string>$q4kv</string>
    <key>OLLAMA_QWEN4_KV_HARD_REJECT</key><string>$q4kv_hard</string>
    <key>OLLAMA_QWEN4_KV_PIN</key><string>$q4kv_pin</string>
    <key>OLLAMA_QWEN4_KV_PIN_MAX</key><string>$q4kv_pin_max</string>
    <key>OLLAMA_QWEN4_EXPERT_BUDGET_MB</key><string>$q4budget</string>
    <key>OLLAMA_QWEN4_EXPERT_TAU</key><string>$q4tau</string>
    <key>OLLAMA_QWEN4_EXACT_BOUNDARY_LAYERS</key><string>$q4boundary</string>
    <key>OLLAMA_QWEN4_MLX_CACHE_MB</key><string>$q4cache</string>
    <key>OLLAMA_QWEN4_PREFETCH_N</key><string>$q4pfn</string>
    <key>OLLAMA_QWEN4_EVICT</key><string>$q4evict</string>
    <key>OLLAMA_QWEN4_EXPERT_READERS</key><string>$q4readers</string>
    <key>OLLAMA_QWEN4_READ_CHUNK_KB</key><string>$q4chunk</string>
    <key>OLLAMA_QWEN4_DRAFT_TAU</key><string>$q4dtau</string>
    <key>OLLAMA_QWEN4_DRAFT_TAU_STEP</key><string>$q4dstep</string>
    <key>OLLAMA_QWEN4_DRAFT_ROUGH</key><string>$q4drough</string>
    <key>OLLAMA_QWEN4_MAX_DRAFT</key><string>$q4maxdraft</string>
    <key>OLLAMA_QWEN4_SPEC_LENIENT</key><string>$q4lenient</string>
$([[ -n "$q4dry" ]] && echo "    <key>OLLAMA_QWEN4_DRY</key><string>$q4dry</string>")
$([[ -n "$q4dflash" ]] && echo "    <key>OLLAMA_QWEN4_DFLASH_DIR</key><string>$q4dflash</string>")
$([[ -n "$q4pchunk" ]] && echo "    <key>OLLAMA_QWEN4_PREFILL_CHUNK</key><string>$q4pchunk</string>")
$([[ -n "$q4pf" ]] && echo "    <key>OLLAMA_QWEN4_PREFETCH</key><string>$q4pf</string>")
$([[ -n "$q4vocab" ]] && echo "    <key>OLLAMA_QWEN4_DRAFT_VOCAB</key><string>$q4vocab</string>")
$([[ -n "$q4vbits" ]] && echo "    <key>OLLAMA_QWEN4_DRAFT_VOCAB_BITS</key><string>$q4vbits</string>")
$([[ -n "$q4mtp" ]] && echo "    <key>OLLAMA_QWEN4_MTP_FILE</key><string>$q4mtp</string>")
$([[ -n "$q4mtpexp" ]] && echo "    <key>OLLAMA_QWEN4_MTP_EXPERTS</key><string>$q4mtpexp</string>")
$([[ -n "$q4slack" ]] && echo "    <key>OLLAMA_QWEN4_SPEC_SLACK</key><string>$q4slack</string>")
$([[ -n "$q4klmu" ]] && echo "    <key>OLLAMA_QWEN4_KL_MU</key><string>$q4klmu</string>")
$([[ -n "$q4kltarget" ]] && echo "    <key>OLLAMA_QWEN4_KL_TARGET</key><string>$q4kltarget</string>")
$([[ -n "$q4lora" ]] && echo "    <key>OLLAMA_QWEN4_LORA</key><string>$q4lora</string>")
$([[ -n "$q4plan" ]] && echo "    <key>OLLAMA_QWEN4_SLOT_PLAN</key><string>$q4plan</string>")
$([[ -n "$web" ]] && echo "    <key>OLLAMA_INKLING_WEB</key><string>$web</string>")
  </dict>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><dict><key>SuccessfulExit</key><false/></dict>
  <key>ThrottleInterval</key><integer>10</integer>
  <key>StandardOutPath</key><string>$log_path</string>
  <key>StandardErrorPath</key><string>$log_path</string>
</dict>
</plist>
PLIST

for i in {1..20}; do
  launchctl print "gui/$UID/$label" >/dev/null 2>&1 || break
  sleep 0.5
done
for i in 1 2 3; do
  launchctl bootstrap "gui/$UID" "$plist" && break
  [[ $i == 3 ]] && { echo "launchctl bootstrap failed; see $log_path" >&2; exit 1; }
  sleep 1
done
for i in {1..40}; do
  curl -sf "http://127.0.0.1:$port/api/version" >/dev/null && break
  sleep 0.5
done
if curl -sf "http://127.0.0.1:$port/api/version" >/dev/null; then
  echo "ollama-qwen4 $(cat "$dest/VERSION" 2>/dev/null) is serving on http://127.0.0.1:$port (budget ${q4budget} MB, ctx $ctx${q4plan:+, plan $q4plan})"
  echo "  log: $log_path"
else
  echo "service did not come up; see $log_path" >&2
  exit 1
fi
