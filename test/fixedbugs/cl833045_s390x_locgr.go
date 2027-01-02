// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Test zero-extension of an 8-bit shift whose count becomes
// a constant larger than the operand width late in compilation.

package main

import "fmt"

//go:noinline
func shl(x uint8, n int) uint64 {
	// s is always 40, but the compiler discovers that
	// only after early constant folding.
	s := uint8(40)
	for i := 0; i < n; i++ {
		if s == 0 {
			s = 1
		}
	}
	return uint64(x << s)
}

func main() {
	if got, want := shl(0xff, 3), uint64(0); got != want {
		panic(fmt.Sprintf("shl(0xff, 3) = %#x, want %#x", got, want))
	}
}
