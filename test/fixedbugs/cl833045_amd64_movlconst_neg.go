// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Test that a zero-extended 32-bit value is not sign-extended
// when it becomes a constant with the top bit set late in compilation
// and is folded into a 64-bit operation.

package main

import "fmt"

// Indexing a string with idx0() yields a constant byte,
// but only once the load is lowered, after early constant folding.
func idx0() int { return 0 }

//go:noinline
func add(y uint64) uint64 {
	k := uint32("\x01"[idx0()])
	return y + uint64(-k)
}

//go:noinline
func add2(y uint64) uint64 {
	k := uint32("\x01"[idx0()])
	return y + 2*uint64(-k)
}

//go:noinline
func add4(y uint64) uint64 {
	k := uint32("\x01"[idx0()])
	return y + 4*uint64(-k)
}

//go:noinline
func add8(y uint64) uint64 {
	k := uint32("\x01"[idx0()])
	return y + 8*uint64(-k)
}

//go:noinline
func or(y uint64) uint64 {
	k := uint32("\x01"[idx0()])
	return y | uint64(-k)
}

//go:noinline
func shl() uint64 {
	k := uint32("\x01"[idx0()])
	return uint64(-k) << 4
}

func main() {
	if got, want := add(5), uint64(0x100000004); got != want {
		panic(fmt.Sprintf("add(5) = %#x, want %#x", got, want))
	}
	if got, want := add2(5), uint64(0x200000003); got != want {
		panic(fmt.Sprintf("add2(5) = %#x, want %#x", got, want))
	}
	if got, want := add4(5), uint64(0x400000001); got != want {
		panic(fmt.Sprintf("add4(5) = %#x, want %#x", got, want))
	}
	if got, want := add8(9), uint64(0x800000001); got != want {
		panic(fmt.Sprintf("add8(9) = %#x, want %#x", got, want))
	}
	if got, want := or(1<<40), uint64(0x100ffffffff); got != want {
		panic(fmt.Sprintf("or(1<<40) = %#x, want %#x", got, want))
	}
	if got, want := shl(), uint64(0xffffffff0); got != want {
		panic(fmt.Sprintf("shl() = %#x, want %#x", got, want))
	}
}
