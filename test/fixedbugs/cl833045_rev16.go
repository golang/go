// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Fails on arm64 with CL 833045 patchset 22.

package main

import "fmt"

//go:noinline
func rev16(p *int32) uint64 {
	y32 := *p
	y64 := uint64(int64(y32))
	a := (uint64(uint32(y32)&0xff00ff00) << 32) >> 40
	b := (y64 & 0x00ff00ff00ff00ff) << 8
	return a | b
}

func main() {
	for _, tc := range []struct {
		in   int32
		want uint64
	}{
		{-0x11223344, 0xff00ff00ddeebccc},
		{-1, 0xff00ff00ffffffff},
		{0, 0},
		{0x12345678, 0x0000000034127856},
	} {
		v := tc.in
		if got := rev16(&v); got != tc.want {
			panic(fmt.Sprintf("rev16(%#x) = %#x, want %#x", v, got, tc.want))
		}
	}
}
