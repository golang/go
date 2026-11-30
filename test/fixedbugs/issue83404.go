// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import "fmt"

// zero returns 0, but only sccp can prove it, so a shift by zero(n)
// reaches lowering as a shift by 0.
func zero(n int) uint {
	s := uint(0)
	for i := 0; i < n; i++ {
		s *= 3
	}
	return s
}

//go:noinline
func shr64(x uint64, n int) uint64 { return uint64(uint32(x)) >> zero(n) }

//go:noinline
func shr64Masked(x uint64, n int) uint64 { return uint64(uint32(x)) >> (zero(n) & 31) }

//go:noinline
func shrMasked(x uint64, n int) uint64 { return uint64(uint32(x) >> (zero(n) & 31)) }

func main() {
	const x, want uint64 = 0x1234567880000001, 0x80000001
	if got := shr64(x, 3); got != want {
		panic(fmt.Sprintf("shr64: got %#x, want %#x", got, want))
	}
	if got := shr64Masked(x, 3); got != want {
		panic(fmt.Sprintf("shr64Masked: got %#x, want %#x", got, want))
	}
	if got := shrMasked(x, 3); got != want {
		panic(fmt.Sprintf("shrMasked: got %#x, want %#x", got, want))
	}
}
