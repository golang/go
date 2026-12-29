// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build !(darwin || dragonfly || freebsd || illumos || linux || netbsd || openbsd)

package cache

import "os"

func lockPayloadShared(_ *os.File) {}

func tryUpgradePayloadExclusive(_ *os.File) bool {
	return true
}
