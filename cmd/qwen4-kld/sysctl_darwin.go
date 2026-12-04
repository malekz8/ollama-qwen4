package main

import "golang.org/x/sys/unix"

func totalMemory() (int64, error) {
	n, err := unix.SysctlUint64("hw.memsize")
	return int64(n), err
}

// pressureLevel is kern.memorystatus_vm_pressure_level: 1 normal, 2 warning,
// 4 critical.
func pressureLevel() (uint32, error) {
	return unix.SysctlUint32("kern.memorystatus_vm_pressure_level")
}
