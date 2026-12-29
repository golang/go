// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build darwin || dragonfly || freebsd || illumos || linux || netbsd || openbsd

package cache

import (
	"os"
	"syscall"
)

func lockPayloadShared(f *os.File) {
	fd := int(f.Fd())
	for {
		err := syscall.Flock(fd, syscall.LOCK_SH)
		if err != syscall.EINTR {
			return
		}
	}
}

func tryUpgradePayloadExclusive(f *os.File) bool {
	fd := int(f.Fd())
	for {
		err := syscall.Flock(fd, syscall.LOCK_EX|syscall.LOCK_NB)
		if err == syscall.EINTR {
			continue
		}
		return err == nil
	}
}
