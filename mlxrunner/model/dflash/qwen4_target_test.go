package dflash

import "github.com/ollama/ollama/mlxrunner/model/qwen4_exp"

// qwen4_exp.Model must satisfy draftTarget so external DFlash2 checkpoints
// (e.g. RadixArk/Qwen4-35B-A3B-Dflash2) bind cleanly without manifest changes.
var _ draftTarget = (*qwen4_exp.Model)(nil)
