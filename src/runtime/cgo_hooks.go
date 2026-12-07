// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build !(goexperiment.runtimecgopurego && tsan)

package runtime

import "unsafe"

// callCgoTracebackFunc calls a SetCgoTraceback callback fn(arg).
func callCgoTracebackFunc(fn, arg unsafe.Pointer) {
	if panicking.Load() > 0 || getg().m.curg != getg() {
		// We do not want to call into the scheduler when panicking
		// or when on the system stack.
		asmcgocall(fn, arg)
	} else {
		cgocall(fn, arg)
	}
}
