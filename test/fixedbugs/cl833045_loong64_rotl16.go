// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Test a 16-bit rotation by a variable count of an operand
// that becomes a constant zero late in compilation.

package main

import (
	"fmt"
	"math/bits"
)

// Indexing a string with idx0() yields a constant byte,
// but only once the load is lowered, after early constant folding.
func idx0() int { return 0 }

//go:noinline
func rotl16(x uint16, k int) uint16 {
	z := uint16("\x00"[idx0()])
	return bits.RotateLeft16(x&z, k)
}

func main() {
	if got, want := rotl16(0x1234, 3), uint16(0); got != want {
		panic(fmt.Sprintf("rotl16(0x1234, 3) = %#x, want %#x", got, want))
	}
}
