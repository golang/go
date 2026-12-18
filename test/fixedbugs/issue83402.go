// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import "math/bits"

//go:noinline
func andNot(p *uint32) uint64 {
	return uint64(*p &^ 128)
}

//go:noinline
func and(p *uint32) uint64 {
	return uint64(*p & 0xffff00ff)
}

// zero returns 0 in a way only sccp can see once it is inlined.
func zero(n int) uint {
	s := uint(0)
	for i := 0; i < n; i++ {
		s *= 3
	}
	return s
}

//go:noinline
func shiftAnd(x uint32, n int) uint64 {
	s := zero(n)
	return uint64(x>>s) & 0xffffff7f
}

//go:noinline
func andShift(x uint32, n int) uint64 {
	s := zero(n)
	return uint64((x & 0xffffff7f) >> s)
}

//go:noinline
func rotateShift(x uint32, n int) uint64 {
	s := zero(n)
	return uint64(bits.RotateLeft32(x, 4)&0xffffff7f) << s
}

//go:noinline
func rotateMovhz(x uint16, n int) uint64 {
	m := ^uint32(zero(n))
	return uint64(bits.RotateLeft32(uint32(x), 24) & m)
}

//go:noinline
func rotateAndConst(x uint32, n int) uint64 {
	m := ^uint32(zero(n))
	return uint64(bits.RotateLeft32(x&0xffff, 24) & m)
}

//go:noinline
func srwZeroDirtyUpper(a, b uint32, n int) uint64 {
	s := zero(n)
	return uint64((a + b) >> s)
}

//go:noinline
func srawZeroDirtyUpper(a, b int32, n int) int64 {
	s := zero(n)
	return int64((a + b) >> s)
}

func main() {
	v := uint32(0x80000000)
	if got := andNot(&v); got != 0x80000000 {
		panic(got)
	}
	if got := and(&v); got != 0x80000000 {
		panic(got)
	}
	if got := shiftAnd(v, 3); got != 0x80000000 {
		panic(got)
	}
	if got := andShift(v, 3); got != 0x80000000 {
		panic(got)
	}
	if got := rotateShift(0x08000000, 3); got != 0x80000000 {
		panic(got)
	}
	if got := rotateMovhz(0x0001, 3); got != 0x01000000 {
		panic(got)
	}
	if got := rotateAndConst(0x00010001, 3); got != 0x01000000 {
		panic(got)
	}
	if got := srwZeroDirtyUpper(0x80000000, 0x80000000, 3); got != 0 {
		panic(got)
	}
	if got := srawZeroDirtyUpper(0x40000000, 0x40000000, 3); got != -0x80000000 {
		panic(got)
	}
}
