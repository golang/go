// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import "fmt"

const big = uint64(1) << 62

//go:noinline
func rsh8(x int8) int8 { return (x >> 1) >> big }

//go:noinline
func rsh16(x int16) int16 { return (x >> 1) >> big }

//go:noinline
func rsh32(x int32) int32 { return (x >> 1) >> big }

//go:noinline
func rsh32wrap(x int32) int32 { return (x >> 1) >> uint64(1<<32) }

//go:noinline
func rsh16u(x uint16) uint16 { return (x >> 1) >> big }

//go:noinline
func lsh16(x int16) int16 { return (x << 1) << big }

func main() {
	bad := false
	check := func(name string, got, want int64) {
		if got != want {
			fmt.Printf("%s = %d, want %d\n", name, got, want)
			bad = true
		}
	}

	// A signed right shift by a count at least as wide as the value
	// yields 0 or -1, depending on the sign.
	check("rsh8(2)", int64(rsh8(2)), 0)
	check("rsh8(-5)", int64(rsh8(-5)), -1)
	check("rsh16(3855)", int64(rsh16(3855)), 0)
	check("rsh16(-5)", int64(rsh16(-5)), -1)
	check("rsh32(2)", int64(rsh32(2)), 0)
	check("rsh32(-5)", int64(rsh32(-5)), -1)
	check("rsh32wrap(2)", int64(rsh32wrap(2)), 0)
	check("rsh32wrap(-5)", int64(rsh32wrap(-5)), -1)

	// Unsigned and left shifts by such a count yield 0.
	check("rsh16u(3855)", int64(rsh16u(3855)), 0)
	check("lsh16(3855)", int64(lsh16(3855)), 0)

	if bad {
		panic("FAIL")
	}
}
