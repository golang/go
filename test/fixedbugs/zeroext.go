// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import "unsafe"

func main() {
	v := uint64(1 << 33)
	if F(10, 2, &v) {
		panic("0x200000000 < 5 evaluated to true")
	}
	Check()
}

type myInt32 int32

//go:noinline
func use(int32) {}

//go:noinline
func clobber(p *uint64) { *p = 999 }

//go:noinline
func F(x, y int32, p *uint64) bool {
	use(x / y)
	b := uint64(uint32(myInt32(x) / myInt32(y)))
	cmp := *p < b
	clobber(p)
	return cmp
}

//go:noinline
func growStack(n int) {
	if n > 0 {
		growStack(n - 1)
	}
}

//go:noinline
func id(u uintptr) uintptr { return u }

func Check() {
	var local int
	p := &local
	u := *(*uintptr)(unsafe.Pointer(&p))
	before := id(u)
	growStack(500)
	if before != u {
		panic("uintptr changed across call")
	}
}

// From here on down are just tests for ICEs while developing CL 833045.
// This code is not executed.

func maddwAdd(x uint64, y uint32) uint64 {
	var z uint32
	if (x & 0x55) > 0x56 {
		z = 1
	}
	return uint64(z + y*(z+1))
}

func maddwShift(x uint64, y uint32) uint64 {
	var z uint32
	if (x & 0x55) > 0x56 {
		z = 1
	}
	return uint64(z + y*((z|4)^6))
}

func msubwAdd(x uint64, y uint32) uint64 {
	var z uint32
	if (x & 0x55) > 0x56 {
		z = 1
	}
	return uint64(z - y*^z)
}

func mnegwNeg(x uint64, y uint32) uint64 {
	var z uint32
	if (x & 0x55) > 0x56 {
		z = 1
	}
	return uint64(-((z - y) * (z + 1)))
}

func fromSlot(q *int, c bool, a uint32) uint64 {
	var x uint32
	if c {
		s := "\x00"
		p := q
		if s[0] == 0 {
			p = nil
		}
		slot := p
		x = uint32(*(*uintptr)(unsafe.Pointer(&slot)))
	} else {
		x = a + 1
	}
	return uint64(x)
}

func fromIface(q *int, c bool, a uint32) uint64 {
	var x uint32
	if c {
		s := "\x00"
		p := q
		if s[0] == 0 {
			p = nil
		}
		var iface any = p
		x = uint32((*[2]uintptr)(unsafe.Pointer(&iface))[1])
	} else {
		x = a + 1
	}
	return uint64(x)
}

func nonNil(p **int) bool {
	return *p != nil
}

func eqPtr(p, q **int) bool {
	return *p == *q
}

func neqPtr(p, q **int) bool {
	return *p != *q
}
