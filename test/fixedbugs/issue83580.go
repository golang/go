// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Loads and stores with a constant offset in [0x7ffff800, 0x7fffffff]
// were miscompiled on riscv64, since the upper immediate of the offset
// wrapped and the resulting address was off by 4GB.

// The test relies on address arithmetic wrapping around, which wasm does
// not do when adding a constant offset to a memory access.

// Loong64 also has a bug tickled by this.

//go:build !(wasm || wasm32 || loong64)

package main

import "unsafe"

const offset = 0x7ffff800

var x [2]byte

//go:noinline
func load(p uintptr) byte {
	return *(*byte)(unsafe.Add(unsafe.Pointer(p), offset))
}

//go:noinline
func store(p uintptr, v byte) {
	*(*byte)(unsafe.Add(unsafe.Pointer(p), offset)) = v
}

//go:noinline
func zero(p uintptr) {
	*(*byte)(unsafe.Add(unsafe.Pointer(p), offset)) = 0
}

func main() {
	// p is a base address such that p+offset is &x[0].
	p := uintptr(unsafe.Pointer(&x[0])) - offset

	x[0] = 42
	if got := load(p); got != 42 {
		println("load: got", got, "want 42")
		panic("FAIL")
	}

	store(p, 17)
	if x[0] != 17 {
		println("store: got", x[0], "want 17")
		panic("FAIL")
	}

	zero(p)
	if x[0] != 0 {
		println("zero: got", x[0], "want 0")
		panic("FAIL")
	}
}
