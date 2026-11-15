// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Test a zero-extended big-endian 32-bit load used as an operand
// of a 64-bit addition that simplifies to that operand late in compilation.
// The load is a single instruction with GOAMD64=v3.

package main

import "fmt"

// Indexing a string with idx0() yields a constant byte,
// but only once the load is lowered, after early constant folding.
func idx0() int { return 0 }

//go:noinline
func f(b []byte) uint64 {
	x := uint32(b[3]) | uint32(b[2])<<8 | uint32(b[1])<<16 | uint32(b[0])<<24
	return uint64(x) + uint64("\x00"[idx0()])
}

func main() {
	if got, want := f([]byte{0xaa, 0xbb, 0xcc, 0xdd}), uint64(0xaabbccdd); got != want {
		panic(fmt.Sprintf("f() = %#x, want %#x", got, want))
	}
}
