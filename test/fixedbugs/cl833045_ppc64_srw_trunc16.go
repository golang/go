// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Test that a 32-bit shift truncated to 16 bits is still truncated
// when it is live across a call and then extended to 64 bits.

package main

import "fmt"

var (
	usink uint16
	ssink int16
)

//go:noinline
func call() {}

//go:noinline
func zext(x uint32, ok, again bool) uint64 {
	var h uint16
	if ok {
		h = uint16(x >> 9)
		usink = h
		if again {
			call()
		}
	} else {
		return 0
	}
	call()
	return uint64(h)
}

//go:noinline
func sext(x int32, ok, again bool) int64 {
	var h int16
	if ok {
		h = int16(x >> 9)
		ssink = h
		if again {
			call()
		}
	} else {
		return 0
	}
	call()
	return int64(h)
}

func main() {
	// 0xffffffff>>9 is 0x7fffff, whose low 16 bits are 0xffff.
	if got, want := zext(0xffffffff, true, false), uint64(0xffff); got != want {
		panic(fmt.Sprintf("zext: got %#x, want %#x", got, want))
	}
	// 0x7fffffff>>9 is 0x3fffff, whose low 16 bits are -1 as an int16.
	if got, want := sext(0x7fffffff, true, false), int64(-1); got != want {
		panic(fmt.Sprintf("sext: got %d, want %d", got, want))
	}
}
