// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Test truncation to 8 bits of a shifted 32-bit load
// that is also zero-extended to 64 bits.

package main

//go:noinline
func f(p *uint32) (uint64, uint64) {
	x := *p
	return uint64(x), uint64(uint8(x >> 3))
}

func main() {
	x := uint32(0xffffffff)
	a, b := f(&x)
	if a != 0xffffffff || b != 0xff {
		println("got", a, b, "want 4294967295 255")
		panic("FAIL")
	}
}
