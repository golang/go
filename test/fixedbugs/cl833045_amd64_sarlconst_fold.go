// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Test that the result of a 32-bit arithmetic shift is zero-extended
// when its operand becomes a constant late in compilation.

package main

import "fmt"

// Indexing a string with idx0() yields a constant byte,
// but only once the load is lowered, after early constant folding.
func idx0() int { return 0 }

//go:noinline
func sar() uint64 {
	k := uint64("\x01"[idx0()])
	return uint64(uint32(int32(k<<31) >> 4))
}

func main() {
	if got, want := sar(), uint64(0xf8000000); got != want {
		panic(fmt.Sprintf("sar() = %#x, want %#x", got, want))
	}
}
