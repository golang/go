// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Issue 82775: on ppc64, a 32-bit shift truncated to 16 bits
// was not truncated.

package main

import "fmt"

//go:noinline
func f(x int32) int32 { return int32(int16(x >> 1)) }

//go:noinline
func g(x uint32) uint32 { return uint32(uint16(x >> 1)) }

func main() {
	if got := f(-1 << 31); got != 0 {
		panic(fmt.Sprintf("f(-1<<31) = %d, want 0", got))
	}
	if got := g(1 << 31); got != 0 {
		panic(fmt.Sprintf("g(1<<31) = %d, want 0", got))
	}
}
