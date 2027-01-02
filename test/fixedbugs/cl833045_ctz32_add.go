// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Test bits.TrailingZeros32 of a sum with a constant.
// Lowering TrailingZeros32(x) computes x-1, which folds with the sum.

package main

import "math/bits"

//go:noinline
func f(x uint32) int {
	return bits.TrailingZeros32(x + 1)
}

func main() {
	if got, want := f(7), 3; got != want {
		println("f(7) =", got, "want", want)
		panic("FAIL")
	}
	if got, want := f(0xffffffff), 32; got != want {
		println("f(0xffffffff) =", got, "want", want)
		panic("FAIL")
	}
}
