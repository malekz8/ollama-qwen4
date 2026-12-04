package qwen4_exp

import (
	"os"

	"golang.org/x/sys/unix"
)

// disableFileCache sets F_NOCACHE: reads go to the SSD without filling the
// unified buffer cache, so a read expert exists only in its slot bank.
func disableFileCache(f *os.File) error {
	_, err := unix.FcntlInt(f.Fd(), unix.F_NOCACHE, 1)
	return err
}
