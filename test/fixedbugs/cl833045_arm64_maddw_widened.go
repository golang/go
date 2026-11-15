// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Test a 32-bit multiply-add whose addend is also zero-extended
// to 64 bits, when the addend and the multiplier become constant
// late in compilation.

package main

import "fmt"

// Indexing a string with idx0() yields a constant byte,
// but only once the load is lowered, after early constant folding.
func idx0() int { return 0 }

//go:noinline
func f(x uint32) (uint32, uint64) {
	z := "\x00"[idx0()]
	k := uint32("\x01"[idx0()])
	return uint32(z) + x*k, uint64(z)
}

func main() {
	if a, b := f(7); a != 7 || b != 0 {
		panic(fmt.Sprintf("f(7) = %d, %d, want 7, 0", a, b))
	}
}
