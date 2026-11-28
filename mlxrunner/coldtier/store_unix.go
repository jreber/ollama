//go:build !windows

package coldtier

import (
	"errors"
	"syscall"
)

// pidAlive reports whether pid names a running process.
func pidAlive(pid int) bool {
	if pid <= 0 {
		return false // 0 and negatives address process groups, not a holder
	}
	return !errors.Is(syscall.Kill(pid, 0), syscall.ESRCH)
}
