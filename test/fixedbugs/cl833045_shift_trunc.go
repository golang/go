// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Fails on ppc64 and ppc64le with CL 833045 patchset 22.

package main

import "fmt"

//go:noinline
func u8(p *uint32) (uint64, uint64) {
	x := *p
	return uint64(x), uint64(uint8(x >> 1))
}

//go:noinline
func s8(p *int32) (int64, int64) {
	x := *p
	return int64(x), int64(int8(x >> 1))
}

func main() {
	x := uint32(0x12345678)
	if _, got := u8(&x); got != 0x3c {
		panic(fmt.Sprintf("u8(%#x) = %#x, want 0x3c", x, got))
	}
	y := int32(-0x102)
	if _, got := s8(&y); got != 0x7f {
		panic(fmt.Sprintf("s8(%#x) = %#x, want 0x7f", y, got))
	}
}
