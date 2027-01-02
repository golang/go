// run

//go:build goexperiment.simdstable

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"fmt"
	"os"
	"simd"
)

//go:noinline
func cmpInt8(a, b, c, d simd.Int8s) int {
	e1 := a == b
	e2 := c == d
	if e1 {
		if e2 {
			return 1
		}
		return 2
	}
	if e2 {
		return 3
	}
	return 4
}

//go:noinline
func cmpFloat32(a, b, c, d simd.Float32s) int {
	e1 := a == b
	e2 := c == d
	if e1 {
		if e2 {
			return 1
		}
		return 2
	}
	if e2 {
		return 3
	}
	return 4
}

//go:noinline
func cmpFloat64(a, b, c, d simd.Float64s) int {
	e1 := a == b
	e2 := c == d
	if e1 {
		if e2 {
			return 1
		}
		return 2
	}
	if e2 {
		return 3
	}
	return 4
}

func main() {
	var i0 simd.Int8s
	i1 := simd.BroadcastInt8s(1)
	if got := cmpInt8(i0, i0, i0, i0); got != 1 {
		fmt.Printf("FAIL: cmpInt8 equal/equal = %d, want 1\n", got)
		os.Exit(1)
	}
	if got := cmpInt8(i0, i0, i0, i1); got != 2 {
		fmt.Printf("FAIL: cmpInt8 equal/diff = %d, want 2\n", got)
		os.Exit(1)
	}
	if got := cmpInt8(i0, i1, i0, i0); got != 3 {
		fmt.Printf("FAIL: cmpInt8 diff/equal = %d, want 3\n", got)
		os.Exit(1)
	}
	if got := cmpInt8(i0, i1, i0, i1); got != 4 {
		fmt.Printf("FAIL: cmpInt8 diff/diff = %d, want 4\n", got)
		os.Exit(1)
	}

	var f0 simd.Float32s
	f1 := simd.BroadcastFloat32s(1)
	if got := cmpFloat32(f0, f0, f0, f0); got != 1 {
		fmt.Printf("FAIL: cmpFloat32 equal/equal = %d, want 1\n", got)
		os.Exit(1)
	}
	if got := cmpFloat32(f0, f0, f0, f1); got != 2 {
		fmt.Printf("FAIL: cmpFloat32 equal/diff = %d, want 2\n", got)
		os.Exit(1)
	}

	var d0 simd.Float64s
	d1 := simd.BroadcastFloat64s(1)
	if got := cmpFloat64(d0, d0, d0, d0); got != 1 {
		fmt.Printf("FAIL: cmpFloat64 equal/equal = %d, want 1\n", got)
		os.Exit(1)
	}
	if got := cmpFloat64(d0, d1, d0, d0); got != 3 {
		fmt.Printf("FAIL: cmpFloat64 diff/equal = %d, want 3\n", got)
		os.Exit(1)
	}
}
