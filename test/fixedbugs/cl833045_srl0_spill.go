// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Test that a uint32 shifted right by zero is zero-extended
// when it is converted to uint64 after being live across a call.

package main

import "fmt"

// alwaysZero returns 0, but the compiler proves that
// only after its generic rewrite passes have run.
func alwaysZero(n int) int {
	k := 0
	for i := 0; i < n; i++ {
		if k == 1 {
			k = 2
		}
	}
	return k
}

//go:noinline
func use(uint32) {}

//go:noinline
func f(x uint32, n int) uint64 {
	y := x >> (alwaysZero(n) & 31)
	use(y)
	return uint64(y)
}

func main() {
	const x uint32 = 0x80000000
	if got, want := f(x, 3), uint64(x); got != want {
		panic(fmt.Sprintf("f(%#x, 3) = %#x, want %#x", x, got, want))
	}
}
