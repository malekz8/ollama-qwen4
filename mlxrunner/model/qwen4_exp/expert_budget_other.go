//go:build !darwin

package qwen4_exp

import "errors"

func totalMemoryBytes() (int64, error) { return 0, errors.New("total memory: unsupported") }
