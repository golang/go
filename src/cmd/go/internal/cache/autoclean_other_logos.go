// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build !(darwin || dragonfly || freebsd || illumos || linux || netbsd || openbsd)

package cache

import (
	"os"
	"time"
)

func tryRemoveUnlockedBuildClaim(path string) bool {
	info, err := os.Lstat(path)
	if err != nil || !info.Mode().IsRegular() || time.Since(info.ModTime()) <= 10*time.Minute {
		return false
	}
	return os.Remove(path) == nil
}
