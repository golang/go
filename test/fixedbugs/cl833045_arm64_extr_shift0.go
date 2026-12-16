// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Test combining a left shift by zero with a 32-bit right shift
// when both shift counts become constant late in compilation.

package main

import "fmt"

// Indexing a string with idx0() or idx1() yields a constant byte,
// but only once the load is lowered, after early constant folding.
func idx0() int { return 0 }
func idx1() int { return 1 }

//go:noinline
func add(x uint32, p *byte) uint32 {
	k0 := uint32("\x00\x01"[idx0()])
	k1 := uint32("\x00\x01"[idx1()])
	return uint32(*p)<<k0 + x>>k1
}

//go:noinline
func or(x uint32, p *byte) uint32 {
	k0 := uint32("\x00\x01"[idx0()])
	k1 := uint32("\x00\x01"[idx1()])
	return uint32(*p)<<k0 | x>>k1
}

//go:noinline
func xor(x uint32, p *byte) uint32 {
	k0 := uint32("\x00\x01"[idx0()])
	k1 := uint32("\x00\x01"[idx1()])
	return uint32(*p)<<k0 ^ x>>k1
}

func main() {
	b := byte(0x31)
	if got, want := add(0x80000003, &b), uint32(0x40000032); got != want {
		panic(fmt.Sprintf("add(0x80000003, &b) = %#x, want %#x", got, want))
	}
	if got, want := or(0x80000003, &b), uint32(0x40000031); got != want {
		panic(fmt.Sprintf("or(0x80000003, &b) = %#x, want %#x", got, want))
	}
	if got, want := xor(0x80000003, &b), uint32(0x40000030); got != want {
		panic(fmt.Sprintf("xor(0x80000003, &b) = %#x, want %#x", got, want))
	}
}
