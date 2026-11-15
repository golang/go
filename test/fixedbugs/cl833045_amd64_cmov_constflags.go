// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Test that the result of a 32-bit conditional move is zero-extended
// when its condition becomes constant late in compilation.

package main

import "fmt"

// Indexing a string with idx0() yields a constant byte,
// but only once the load is lowered, after early constant folding.
func idx0() int { return 0 }

//go:noinline
func cmov(x, y uint64) uint64 {
	r := uint32(y)
	if "\x00"[idx0()] == 0 {
		r = uint32(x)
	}
	return uint64(r)
}

func main() {
	if got, want := cmov(0xffffffff00000001, 2), uint64(1); got != want {
		panic(fmt.Sprintf("cmov(0xffffffff00000001, 2) = %#x, want %#x", got, want))
	}
}
