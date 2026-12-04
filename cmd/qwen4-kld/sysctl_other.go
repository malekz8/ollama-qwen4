//go:build !darwin

package main

import "errors"

var errUnsupported = errors.New("the RAM gate needs macOS (sysctl hw.memsize, vm_stat)")

func totalMemory() (int64, error) { return 0, errUnsupported }

func pressureLevel() (uint32, error) { return 0, errUnsupported }
