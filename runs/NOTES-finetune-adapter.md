# Inkling-2-Mini finetune v3.1 adapter: first real-weight checks (2026-12-06)

Adapter: ~/models/Inkling-2-Mini-finetune-v3.1-lora (PEFT r32/a32, all-linear: 6 attention projections + per-expert
w1/w2/w3 on all 3,072 experts; 97.5% of |dW|^2 in the experts). Runs unmerged: attention side path + expert LoRA
slices riding with the SSD expert slots (sidecar .inkling-expert-lora-<key>.bf16, 679 MB; LoRA banks on top of the
expert budget by default).

## Gate/up mapping (runs/inkling-kld, exact mode, 1,200 tokens of runs/eval_text.txt + one Go source file, budget 1600)
| mapping | mean KLD vs plain | p95 | top-1 same | dNLL (ppl) |
|---|---|---|---|---|
| w1 -> gate (default) | 0.0139 | 0.060 | 96.5% | +0.0029 (+0.29%) |
| w1/w3 swapped | 0.0109 | 0.047 | 96.3% | +0.0073 (+0.74%) |
Default disturbs general text less: mild evidence it is right (also the Mixtral convention merge_adapter.py assumes).
Not proof: the definitive check is logits vs the repo's merged model (lab PC, llama.cpp). Outputs: runs/kld-ft*/.

## Speed (scratch server :11502, serve_like_service.sh at 2000 MB, tag oq4e-mtp, think false, 300 tokens, greedy)
plain 22.6 / 20.9 (code prompt), 11.4 / 12.2 (explain prompt): mean 16.8 tok/s
adapter 18.8 / 20.3, 12.7 / 10.9: mean 15.7 tok/s -> about -7% (noisy; matches the synthetic +3.6 ms/token estimate).
The code prompt's 300 tokens were all hidden thinking (think:false gotcha); the explain answers read cleanly with
the adapter. LoRA slot banks: 98.6 MB at 2000 MB (446 slots, unchanged from plain).

Not done: looping test, in-domain quality, comparison with the merged model.
