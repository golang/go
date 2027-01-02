// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// A sign-extended value stored to, and forwarded from, an unsigned
// slot is spilled and restored at the unsigned type across a call.
// A later sign extension of the restored value must not be removed
// on the grounds that the original value was already sign-extended.
// Fails on arm64 before CL 833045.

package main

import "fmt"

//go:noinline
func sink() {}

//go:noinline
func s16to32(x int64, p *uint32) uint64 {
	*p = uint32(int16(x))
	v := *p
	sink()
	return uint64(int32(v))
}

//go:noinline
func s8to32(x int64, p *uint32) uint64 {
	*p = uint32(int8(x))
	v := *p
	sink()
	return uint64(int32(v))
}

//go:noinline
func s8to16(x int64, p *uint16) uint64 {
	*p = uint16(int8(x))
	v := *p
	sink()
	return uint64(int16(v))
}

//go:noinline
func s32to64(x int64, p *uint32) uint64 {
	*p = uint32(int32(x))
	v := *p
	sink()
	return uint64(int32(v))
}

// Here the slot is signed, but the forwarded value has the
// unsigned type of the conversion.
//go:noinline
func s8toi32(x int64, p *int32) uint64 {
	*p = int32(uint32(int8(x)))
	v := *p
	sink()
	return uint64(v)
}

func main() {
	var u32 uint32
	var u16 uint16
	var i32 int32
	for _, x := range []int64{-1, -2, -0x80, -0x8000, 0x7f, 0x1234} {
		check("s16to32", x, s16to32(x, &u32), uint64(int64(int16(x))))
		check("s8to32", x, s8to32(x, &u32), uint64(int64(int8(x))))
		check("s8to16", x, s8to16(x, &u16), uint64(int64(int8(x))))
		check("s32to64", x, s32to64(x, &u32), uint64(int64(int32(x))))
		check("s8toi32", x, s8toi32(x, &i32), uint64(int64(int8(x))))
	}
}

func check(name string, x int64, got, want uint64) {
	if got != want {
		panic(fmt.Sprintf("%s(%d) = %#x, want %#x", name, x, got, want))
	}
}
