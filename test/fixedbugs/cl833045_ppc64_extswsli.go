// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Test that a 32-bit left shift of a doubled int32 is still
// zero-extended when it is converted to uint64.
//
// On ppc64 with GOPPC64>=power9, the zero extension was removed
// because SLW zero-extends its result, but SLW was then rewritten
// to EXTSWSLI, which sign-extends instead.

package main

import "fmt"

//go:noinline
func mul2shl3(x int64) uint64 {
	y := int32(x)
	return uint64(uint32(y*2) << 3)
}

//go:noinline
func addshl3(x int64) uint64 {
	y := int32(x)
	return uint64(uint32(y+y) << 3)
}

//go:noinline
func mul2shl0(x int64) uint64 {
	y := int32(x)
	return uint64(uint32(y*2) << 0)
}

//go:noinline
func mul2shl30(x int64) uint64 {
	y := int32(x)
	return uint64(uint32(y*2) << 30)
}

func main() {
	for _, x := range []int64{-1, -2, -0x40000000, 0x7fffffff, 1, 0, 0x1234567fffffffff} {
		if got, want := mul2shl3(x), uint64(uint32(x)*16); got != want {
			panic(fmt.Sprintf("mul2shl3(%d) = %#x, want %#x", x, got, want))
		}
		if got, want := addshl3(x), uint64(uint32(x)*16); got != want {
			panic(fmt.Sprintf("addshl3(%d) = %#x, want %#x", x, got, want))
		}
		if got, want := mul2shl0(x), uint64(uint32(x)*2); got != want {
			panic(fmt.Sprintf("mul2shl0(%d) = %#x, want %#x", x, got, want))
		}
		if got, want := mul2shl30(x), uint64(uint32(x)<<31); got != want {
			panic(fmt.Sprintf("mul2shl30(%d) = %#x, want %#x", x, got, want))
		}
	}
}
