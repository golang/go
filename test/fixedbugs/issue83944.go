// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// The constant rotate rules must not match shifts whose count is at
// least the operand width: both shifts then produce 0.

package main

import "fmt"

var sink int

//go:noinline
func rot64(x uint64, n int) (uint64, uint64, uint64) {
	var a, b uint64
	if n > 0 {
		a = x << ^uint64(0)
		b = x >> 65
		if n > 1 {
			sink++
		}
	} else {
		return 0, 0, 0
	}
	return a | b, a + b, a ^ b
}

//go:noinline
func rot32(x uint32, n int) (uint32, uint32, uint32) {
	var a, b uint32
	if n > 0 {
		a = x << ^uint64(0)
		b = x >> 33
		if n > 1 {
			sink++
		}
	} else {
		return 0, 0, 0
	}
	return a | b, a + b, a ^ b
}

//go:noinline
func rot16(x uint16, n int) (uint16, uint16, uint16) {
	var a, b uint16
	if n > 0 {
		a = x << ^uint64(0)
		b = x >> 17
		if n > 1 {
			sink++
		}
	} else {
		return 0, 0, 0
	}
	return a | b, a + b, a ^ b
}

//go:noinline
func rot8(x uint8, n int) (uint8, uint8, uint8) {
	var a, b uint8
	if n > 0 {
		a = x << ^uint64(0)
		b = x >> 9
		if n > 1 {
			sink++
		}
	} else {
		return 0, 0, 0
	}
	return a | b, a + b, a ^ b
}

func check[T uint8 | uint16 | uint32 | uint64](name string, or, add, xor T) {
	if or != 0 || add != 0 || xor != 0 {
		panic(fmt.Sprintf("%s: or=%#x add=%#x xor=%#x, want 0", name, or, add, xor))
	}
}

func main() {
	or64, add64, xor64 := rot64(0x123456789abcdef1, 1)
	check("rot64", or64, add64, xor64)
	or32, add32, xor32 := rot32(0x12345678, 1)
	check("rot32", or32, add32, xor32)
	or16, add16, xor16 := rot16(0x1234, 1)
	check("rot16", or16, add16, xor16)
	or8, add8, xor8 := rot8(0x12, 1)
	check("rot8", or8, add8, xor8)
}
