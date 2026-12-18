// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build arm64

package subtle

import (
	"internal/runtime/sys"
	_ "unsafe"
)

//go:noinline
//go:linkname withDataIndependentTiming WithDataIndependentTiming
func withDataIndependentTiming(f func()) {
	if !sys.DITSupported {
		f()
		return
	}

	if setDITEnabled() {
		f()
		return
	}

	// setDITDisabled is called in a deferred function so that if f panics we
	// will still disable DIT, in case the panic is recovered further up the
	// stack.
	defer setDITDisabled()
	f()
}
