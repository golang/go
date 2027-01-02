// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Test that a pair of 32-bit byte swaps that cancels only
// late in compilation still yields a zero-extended result.

package main

import (
	"fmt"
	"math/bits"
)

// Indexing a string with idx0() yields a constant byte,
// but only once the load is lowered, after early constant folding.
func idx0() int { return 0 }

//go:noinline
func swapSwap(x uint64) uint64 {
	k := uint32("\x00"[idx0()])
	return uint64(bits.ReverseBytes32(bits.ReverseBytes32(uint32(x)) + k))
}

func main() {
	if got, want := swapSwap(0xffffffff00000001), uint64(1); got != want {
		panic(fmt.Sprintf("swapSwap(0xffffffff00000001) = %#x, want %#x", got, want))
	}
}
