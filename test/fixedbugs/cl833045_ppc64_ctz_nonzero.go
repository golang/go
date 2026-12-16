// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Test bits.TrailingZeros8 of a sum that is known to be nonzero.

package main

import "math/bits"

//go:noinline
func f(x uint8) int {
	y := x + 1
	if y == 0 {
		return -1
	}
	return bits.TrailingZeros8(y)
}

func main() {
	if got, want := f(7), 3; got != want {
		println("f(7) =", got, "want", want)
		panic("FAIL")
	}
	if got, want := f(255), -1; got != want {
		println("f(255) =", got, "want", want)
		panic("FAIL")
	}
}
