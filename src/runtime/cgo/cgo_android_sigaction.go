// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build goexperiment.runtimecgopurego && android && (386 || amd64 || arm64) && !(msan || asan || tsan)

package cgo

import "unsafe"

// goSigaction matches runtime.sigactiont on android/{386,amd64,arm64}.
type goSigaction struct {
	handler  uintptr
	flags    uintptr
	restorer uintptr
	mask     uint64
}

//go:linkname _cgo_libc_sigaction _cgo_libc_sigaction
var _cgo_libc_sigaction byte
var libc_sigaction = unsafe.Pointer(&_cgo_libc_sigaction)

//go:linknamestd _cgoSigaction runtime.cgoSigaction
var _cgoSigaction = cgoSigaction

// sigactionCall calls the C function fn with up to 3 arguments.
// It calls the runtime directly rather than through asmcgocall or
// asmcgocallNoG so that the nosplit chain from cgoSigaction stays
// within the nosplit stack limit even when compiled with -N -l.
// It is marked go:noinline so aggressive inlining (-l=4) does not
// allocate a separate cgoCallFrame per call site in cgoSigaction.
//
//go:noinline
//go:nosplit
//go:norace
//go:nocheckptr
func sigactionCall(noG bool, fn, a0, a1, a2 uintptr) uintptr {
	var f cgoCallFrame
	f.fn, f.a0, f.a1, f.a2 = fn, a0, a1, a2
	if noG {
		runtime_asmcgocall_no_g(cgoCallTrampolinePC(), unsafe.Pointer(&f))
	} else {
		runtime_asmcgocall(cgoCallTrampolinePC(), unsafe.Pointer(&f))
	}
	return f.r1
}

//go:nosplit
//go:norace
//go:nocheckptr
func cgoSigaction(signum uintptr, goact, oldgoact *goSigaction, noG bool) int32 {
	// SA_RESTORER is Linux 386/amd64 specific. Clear it so Bionic installs
	// its own restorer instead of passing our zero act.restorer.
	const _SA_RESTORER = 0x4000000

	var oldact cSigaction
	var actPtr, oldactPtr uintptr

	if goact != nil {
		var act cSigaction
		act.handler = goact.handler
		// Start from sigfillset so signals reserved by libc stay out of the mask.
		sigactionCall(noG, uintptr(libc_sigfillset), uintptr(unsafe.Pointer(&act.mask)), 0, 0)
		act.mask[0] &= uintptr(goact.mask)
		act.flags = int32(goact.flags &^ _SA_RESTORER)
		actPtr = uintptr(unsafe.Pointer(&act))
	}
	if oldgoact != nil {
		oldactPtr = uintptr(unsafe.Pointer(&oldact))
	}

	ret := int32(sigactionCall(noG, uintptr(libc_sigaction), uintptr(int32(signum)), actPtr, oldactPtr))
	if ret == -1 {
		// runtime.rt_sigaction expects _cgo_sigaction to return errno on error.
		errnoPtr := sigactionCall(noG, uintptr(libc_errno_location), 0, 0, 0)
		return *(*int32)(unsafe.Pointer(errnoPtr))
	}

	if oldgoact != nil {
		oldgoact.handler = oldact.handler
		oldgoact.mask = uint64(oldact.mask[0])
		oldgoact.flags = uintptr(uint32(oldact.flags))
	}

	return ret
}
