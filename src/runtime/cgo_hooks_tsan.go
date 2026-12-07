// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build goexperiment.runtimecgopurego && tsan

package runtime

import "unsafe"

// Populated statically by runtime/cgo when linked into the binary.
//
//go:linknamestd cgoTSanAcquire
var cgoTSanAcquire unsafe.Pointer

//go:linknamestd cgoTSanRelease
var cgoTSanRelease unsafe.Pointer

//go:linknamestd cgoTSanSync
var cgoTSanSync unsafe.Pointer

// callCgoTracebackFunc calls a SetCgoTraceback callback fn(arg), wrapping it
// in TSAN acquire/release when runtime/cgo is linked in.
func callCgoTracebackFunc(fn, arg unsafe.Pointer) {
	sysStack := panicking.Load() > 0 || getg().m.curg != getg()
	if cgoTSanAcquire != nil {
		if sysStack {
			asmcgocall(cgoTSanAcquire, cgoTSanSync)
			asmcgocall(fn, arg)
			asmcgocall(cgoTSanRelease, cgoTSanSync)
		} else {
			lockOSThread()
			asmcgocall(cgoTSanAcquire, cgoTSanSync)
			cgocall(fn, arg)
			asmcgocall(cgoTSanRelease, cgoTSanSync)
			unlockOSThread()
		}
		return
	}
	if sysStack {
		// We do not want to call into the scheduler when panicking
		// or when on the system stack.
		asmcgocall(fn, arg)
	} else {
		cgocall(fn, arg)
	}
}
