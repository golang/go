// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Test that the zero-extended result of a <= comparison can be XORed
// with an operand that becomes the constant 1 late in compilation.

package main

import "fmt"

// Indexing a string with idx1() yields a constant byte,
// but only once the load is lowered, after early constant folding.
func idx1() int { return 1 }

//go:noinline
func sink() {}

//go:noinline
func countGreater(x, y uint16, c bool) uint64 {
	k := uint64("\x00\x01"[idx1()])
	var r uint64
	// The loop and the conditional call place the block
	// that uses b ahead of the block that computes it.
	for i := 0; i < 2; i++ {
		var b uint8
		if x <= y {
			b = 1
		}
		if c {
			sink()
		}
		r += uint64(b) ^ k
	}
	return r
}

func main() {
	if got, want := countGreater(1, 2, true), uint64(0); got != want {
		panic(fmt.Sprintf("countGreater(1, 2, true) = %d, want %d", got, want))
	}
	if got, want := countGreater(2, 1, true), uint64(2); got != want {
		panic(fmt.Sprintf("countGreater(2, 1, true) = %d, want %d", got, want))
	}
}
