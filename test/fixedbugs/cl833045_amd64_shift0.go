// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Test that the result of a 32-bit shift is zero-extended
// when the shift count becomes a constant zero late in compilation.

package main

import "fmt"

// Indexing a string with idx0() yields a constant byte,
// but only once the load is lowered, after early constant folding.
func idx0() int { return 0 }

//go:noinline
func shl(x uint64) uint64 {
	k := uint32("\x00"[idx0()])
	return uint64(uint32(x) << (k & 31))
}

//go:noinline
func sar(x uint64) uint64 {
	k := uint32("\x00"[idx0()])
	return uint64(uint32(int32(x) >> (k & 31)))
}

func main() {
	const x, want uint64 = 0xffffffff80000001, 0x80000001
	if got := shl(x); got != want {
		panic(fmt.Sprintf("shl(%#x) = %#x, want %#x", x, got, want))
	}
	if got := sar(x); got != want {
		panic(fmt.Sprintf("sar(%#x) = %#x, want %#x", x, got, want))
	}
}
