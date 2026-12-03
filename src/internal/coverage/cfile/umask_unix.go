// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build unix

package cfile

import "syscall"

var _umask int

func init() {
	// It is probably safest to capture this during init(),
	// The Unix Umask API is infuriating.
	_umask = syscall.Umask(0o077)
	syscall.Umask(_umask)
}

func umask() int {
	return _umask
}

// isUnix returns true if running on "Unix", that is,
// is Chmod meaningful.
func isUnix() bool {
	return true
}
