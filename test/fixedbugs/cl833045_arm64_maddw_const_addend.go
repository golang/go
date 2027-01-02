// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Test 8-bit multiply-add and multiply-subtract with a constant addend,
// where one factor is a wider load that becomes constant late in compilation.

package main

import "fmt"

// Indexing a constant string with ix yields constant bytes,
// but only once the load is lowered, after early constant folding.
func ix(i int) int { return i }

// one returns 1, by way of a 16-bit load.
func one() uint16 {
	const s = "\x01\x00"
	return uint16(s[ix(0)]) | uint16(s[ix(1)])<<8
}

// ones returns 0xffffffff, by way of a 32-bit load.
func ones() uint32 {
	const s = "\xff\xff\xff\xff"
	return uint32(s[ix(0)]) | uint32(s[ix(1)])<<8 | uint32(s[ix(2)])<<16 | uint32(s[ix(3)])<<24
}

//go:noinline
func add(d *uint8) uint8 {
	return 7 - (-uint8(one()))*(*d) // 7 + 1*d
}

//go:noinline
func sub(d *uint8) uint8 {
	return 7 - uint8(ones())*(*d) // 7 - 255*d = 7 + d
}

func main() {
	d := uint8(5)
	if got, want := add(&d), uint8(12); got != want {
		panic(fmt.Sprintf("add(5) = %d, want %d", got, want))
	}
	if got, want := sub(&d), uint8(12); got != want {
		panic(fmt.Sprintf("sub(5) = %d, want %d", got, want))
	}
}
