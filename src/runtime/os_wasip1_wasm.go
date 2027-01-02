// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package runtime

import "unsafe"

// wasiPtr represents a 32-bit host pointer on wasm, where Go pointers are 64 bits.
// Because it is an integer type untracked by the GC, callers in shared WASI code
// must still use KeepAlive to retain referenced buffers across host calls.
type wasiPtr = uint32

//go:nosplit
func makeWASIPtr(p *byte) wasiPtr {
	return uint32(uintptr(unsafe.Pointer(p)))
}

func wasiPtrOffset(p wasiPtr, base *byte) uint32 {
	return p - uint32(uintptr(unsafe.Pointer(base)))
}
