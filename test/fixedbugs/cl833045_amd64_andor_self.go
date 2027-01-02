// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Test that a 32-bit AND or OR is zero-extended when its
// operands become the same value late in compilation.

package main

import "fmt"

// Indexing a string with idx0() yields a constant zero byte,
// but only once the load is lowered, after early constant folding.
func idx0() int { return 0 }

//go:noinline
func andSelf(x uint64) uint64 {
	y := uint32(x)
	k := uint32("\x00"[idx0()])
	return uint64(y & (y + k))
}

//go:noinline
func orSelf(x uint64) uint64 {
	y := uint32(x)
	k := uint32("\x00"[idx0()])
	return uint64(y | (y + k))
}

func main() {
	if got, want := andSelf(0xffffffff00000001), uint64(1); got != want {
		panic(fmt.Sprintf("andSelf(0xffffffff00000001) = %#x, want %#x", got, want))
	}
	if got, want := orSelf(0xffffffff00000001), uint64(1); got != want {
		panic(fmt.Sprintf("orSelf(0xffffffff00000001) = %#x, want %#x", got, want))
	}
}
