//go:build !darwin

package qwen4_exp

import "os"

// disableFileCache is a no-op where F_NOCACHE does not exist.
func disableFileCache(*os.File) error { return nil }
