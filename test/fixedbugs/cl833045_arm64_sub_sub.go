// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Test that a chain of 32-bit subtractions compiles when its middle operand
// is truncated from a 64-bit value that becomes zero late in compilation.

package main

import "fmt"

// Indexing a string with idx0() yields a constant byte,
// but only once the load is lowered, after early constant folding.
func idx0() int { return 0 }

//go:noinline
func subSub(a, c uint32, x uint64) uint32 {
	k := uint64("\x00"[idx0()])
	return a - uint32(x&k) - c
}

func main() {
	if got, want := subSub(5, 3, 1<<40+7), uint32(2); got != want {
		panic(fmt.Sprintf("subSub(5, 3, 1<<40+7) = %d, want %d", got, want))
	}
}
