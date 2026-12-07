#!/bin/zsh
# Run the Pi coding agent on Inkling-2-Mini (the fork's service on 127.0.0.1:11435) inside a macOS sandbox.
#
#   cd ~/code/myproject && ~/path/to/ollama-inkling/install/pi-inkling.sh          # interactive
#   pi-inkling.sh -p "add a --verbose flag to main.py"                               # one-shot; args go to pi
#   MODEL=inkling2-mini:oq25e pi-inkling.sh                                          # another tag (oQ2.5e)
#   EFFORT=high pi-inkling.sh                                                        # reasoning effort
#
# Reasoning effort (EFFORT: none, low, medium or high; default none) also picks the Pi LoRA the service
# loaded (pi-inkling-adapter.ts): none -> pi-preview (harness-hub's preview, trained at none), high -> pi
# (the final pi-adapted, trained at high); other efforts run without one unless INKLING_PI_ADAPTERS
# (JSON effort -> name) lists them.
# Pi gets its own config dir (~/.pi/inkling), so your normal ~/.pi/agent setup and keys are untouched.
# Sandbox (sandbox-exec): writes only to the current folder, ~/.pi/inkling and temp dirs; network only to
# localhost (no direct internet, no npm installs; web_search/web_fetch go through the fork's server, see
# pi-inkling-web.ts; WEB=0 leaves them out); reads of keys and credentials are denied (~/.ssh, ~/.aws,
# ~/.gnupg, ~/.pi/agent, ~/.config, Keychains, browser profiles, ~/.ollama). Everything else stays readable
# so Pi can use your tools (git, python, node...). SANDBOX=0 runs without it.
set -euo pipefail
project="$PWD"
model="${MODEL:-inkling2-mini:oq4e}"
host="${INKLING_HOST:-127.0.0.1:11435}"
dir="$HOME/.pi/inkling"
command -v pi >/dev/null || { echo "pi not found: npm install -g @earendil-works/pi-coding-agent" >&2; exit 1; }
curl -sf "http://$host/api/version" >/dev/null || { echo "the Inkling service is not running on $host (install/install.sh)" >&2; exit 1; }
[[ "$project" == "$HOME" || "$project" == "/" ]] && { echo "run this from a project folder, not $project" >&2; exit 1; }

mkdir -p "$dir/extensions"
cp "${0:A:h}/pi-inkling-adapter.ts" "$dir/extensions/inkling-adapter.ts"
effort="${EFFORT:-none}"
case "$effort" in none) thinking=off ;; low|medium|high) thinking="$effort" ;; *) echo "EFFORT must be none, low, medium or high" >&2; exit 1 ;; esac
# web_search / web_fetch through the fork's server (DuckDuckGo; public pages only). WEB=0 leaves them out.
# A service built before the web tools has no /api/inkling/web_*: leave them out there too.
has_web=$(curl -sf "http://$host/api/inkling/settings" | grep -c '"OLLAMA_INKLING_WEB"' || true)
if [[ "${WEB:-1}" == 0 || "$has_web" == 0 ]]; then
  [[ "$has_web" == 0 && "${WEB:-1}" != 0 ]] && echo "note: the service on $host has no web tools; reinstall it (install/install.sh)" >&2
  rm -f "$dir/extensions/inkling-web.ts"
else
  cp "${0:A:h}/pi-inkling-web.ts" "$dir/extensions/inkling-web.ts"
fi
/usr/bin/python3 -I - "$dir/models.json" "$host" "$model" <<'EOF'
import json, sys
path, host, model = sys.argv[1:]
ids = ["inkling2-mini:oq4e", "inkling2-mini:oq4e-mtp", "inkling2-mini:oq4e-exact",
       "inkling2-mini:oq25e", "inkling2-mini:oq25e-mtp", "inkling2-mini:oq25e-exact"]
if model not in ids:
    ids.append(model)
json.dump({"providers": {"inkling": {
    "api": "openai-completions", "baseUrl": f"http://{host}/v1", "apiKey": "ollama",
    "models": [{"id": i, "contextWindow": 32768, "input": ["text"], "reasoning": True} for i in ids]}}},
    open(path, "w"), indent=2)
EOF

args=(--provider inkling --model "$model" --thinking "$thinking" "$@")
export PI_CODING_AGENT_DIR="$dir" PI_OFFLINE=1 PI_TELEMETRY=0 INKLING_HOST="$host" INKLING_PI_ADAPTERS="${INKLING_PI_ADAPTERS:-}"
if [[ "${SANDBOX:-1}" == 0 ]]; then
  exec pi "${args[@]}"
fi

profile="$dir/sandbox.sb"
cat > "$profile" <<'SB'
(version 1)
(allow default)
; writes: the project, Pi's own dir, temp dirs and devices only
(deny file-write*)
(allow file-write*
  (subpath (param "PROJECT"))
  (subpath (param "PIDIR"))
  (subpath "/private/tmp") (subpath "/private/var/folders") (subpath "/dev"))
; no reading of keys, tokens and other apps' data
(deny file-read*
  (subpath (string-append (param "HOME") "/.ssh"))
  (subpath (string-append (param "HOME") "/.aws"))
  (subpath (string-append (param "HOME") "/.gnupg"))
  (subpath (string-append (param "HOME") "/.pi/agent"))
  (subpath (string-append (param "HOME") "/.config"))
  (subpath (string-append (param "HOME") "/.ollama"))
  (subpath (string-append (param "HOME") "/.claude"))
  (subpath (string-append (param "HOME") "/Library/Keychains"))
  (subpath (string-append (param "HOME") "/Library/Application Support/Google"))
  (subpath (string-append (param "HOME") "/Library/Application Support/Firefox"))
  (subpath (string-append (param "HOME") "/Library/Safari"))
  (subpath (string-append (param "HOME") "/Library/Messages"))
  (subpath (string-append (param "HOME") "/Library/Mail")))
; network: localhost only
(deny network-outbound)
(allow network-outbound (remote ip "localhost:*") (remote unix-socket))
SB
exec /usr/bin/sandbox-exec -f "$profile" -D PROJECT="$project" -D PIDIR="$dir" -D HOME="$HOME" pi "${args[@]}"
