#!/bin/zsh
# Scratch server on 11502 with the installed service's Inkling settings (A, LoRA pi,
# ctx 32768, tiered KV) and a fixed budget; extra env via EXTRA="K=V K=V".
# Usage: zsh runs/serve_like_service.sh <budget_mb> <log>
cd "${0:A:h}/.."
exec env OLLAMA_CONTEXT_LENGTH=32768 OLLAMA_INKLING_KV=tiered \
  OLLAMA_INKLING_THRESHOLD_VISITS="v0-5=0.16+v42-47=0.12" OLLAMA_INKLING_DECODE_TILE=1 \
  OLLAMA_INKLING_LORA="${INKLING_LORA:-pi=$HOME/models/Inkling-2-Mini-pi-adapted-lora/Inkling-2-Mini-pi-adapted-lora-F16.gguf,pi-preview=$HOME/models/Inkling-2-Mini-pi-lora/Inkling-2-Mini-pi-lora-F16.gguf}" \
  ${=EXTRA} zsh runs/guarded_serve.sh 11502 $1 threshold $2
