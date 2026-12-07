// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build goexperiment.runtimecgopurego && unix && tsan

package cgo

import (
	"runtime"
	"unsafe"
)

// tsanEnabled is emitted into go_asm.h as const_tsanEnabled so assembly files
// compile out TSAN calls when C/C++ TSAN is not active.
const tsanEnabled = 1

// Import __tsan_acquire and __tsan_release with no library name so the
// external linker resolves them from static or dynamic libtsan without
// colliding with another cgo package's __tsan_acquire symbol.
//
//go:cgo_import_dynamic _cgo_tsan_acquire __tsan_acquire
//go:cgo_import_dynamic _cgo_tsan_release __tsan_release

//go:linkname _cgo_tsan_acquire _cgo_tsan_acquire
//go:linkname _cgo_tsan_release _cgo_tsan_release
var (
	_cgo_tsan_acquire byte
	_cgo_tsan_release byte
)

// Export _cgo_sync statically so cmd/cgo's tsanProlog (which declares
// long long _cgo_sync __attribute__((common))) shares the same dummy
// synchronization variable with runtime/cgo.
//
//go:cgo_export_static _cgo_sync
//go:linkname cgoSync _cgo_sync
var cgoSync int64

// Access the imported TSAN functions and exported _cgo_sync through
// non-exported pointers so .text does not reference global symbols directly
// (which fails under -buildmode=c-shared -Wl,-Bsymbolic-functions).
var (
	tsanAcquireFn = unsafe.Pointer(&_cgo_tsan_acquire)
	tsanReleaseFn = unsafe.Pointer(&_cgo_tsan_release)
	cgoSyncPtr    = &cgoSync
)

//go:cgo_import_dynamic _cgo_libc_strncpy strncpy
//go:linkname _cgo_libc_strncpy _cgo_libc_strncpy
var _cgo_libc_strncpy byte
var libc_strncpy = unsafe.Pointer(&_cgo_libc_strncpy)

// Arguments for x_cgo_yield (strncpy(&cgoYieldDst, &cgoYieldSrc, 0)).
// Use uint64 so they are naturally aligned (required by LARL on s390x).
var (
	cgoYieldSrc uint64
	cgoYieldDst uint64
)

//go:linknamestd _cgoTSanAcquire runtime.cgoTSanAcquire
var _cgoTSanAcquire = unsafe.Pointer(&_cgo_tsan_acquire)

//go:linknamestd _cgoTSanRelease runtime.cgoTSanRelease
var _cgoTSanRelease = unsafe.Pointer(&_cgo_tsan_release)

//go:linknamestd _cgoTSanSync runtime.cgoTSanSync
var _cgoTSanSync = unsafe.Pointer(&cgoSync)

//go:nosplit
//go:norace
//go:nocheckptr
func tsanAcquire() {
	runtime_asmcgocall(tsanAcquireFn, unsafe.Pointer(cgoSyncPtr))
}

//go:nosplit
//go:norace
//go:nocheckptr
func tsanAcquireNoG() {
	runtime_asmcgocall_no_g(tsanAcquireFn, unsafe.Pointer(cgoSyncPtr))
}

//go:nosplit
//go:norace
//go:nocheckptr
func tsanRelease() {
	runtime_asmcgocall(tsanReleaseFn, unsafe.Pointer(cgoSyncPtr))
}

//go:nosplit
//go:norace
//go:nocheckptr
func tsanReleaseNoG() {
	runtime_asmcgocall_no_g(tsanReleaseFn, unsafe.Pointer(cgoSyncPtr))
}

//go:nosplit
//go:norace
//go:nocheckptr
func tsanAcquireMode(noG bool) {
	if noG {
		runtime_asmcgocall_no_g(tsanAcquireFn, unsafe.Pointer(cgoSyncPtr))
		return
	}
	runtime_asmcgocall(tsanAcquireFn, unsafe.Pointer(cgoSyncPtr))
}

//go:nosplit
//go:norace
//go:nocheckptr
func tsanReleaseMode(noG bool) {
	if noG {
		runtime_asmcgocall_no_g(tsanReleaseFn, unsafe.Pointer(cgoSyncPtr))
		return
	}
	runtime_asmcgocall(tsanReleaseFn, unsafe.Pointer(cgoSyncPtr))
}

// tsanAcquireLock pins the goroutine to its OS thread before calling
// tsanAcquire so the matching tsanReleaseUnlock runs on the same thread.
//
//go:norace
func tsanAcquireLock() {
	runtime.LockOSThread()
	tsanAcquire()
}

//go:norace
func tsanReleaseUnlock() {
	tsanRelease()
	runtime.UnlockOSThread()
}
