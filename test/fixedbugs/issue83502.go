// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"fmt"
	"os"
)

const (
	goodVal = 0x12345678
	badVal  = 0xdeadbeef
)

type pair struct {
	buf   [4]uintptr
	after uintptr
}

//go:noinline
func readAt(s []uintptr, x int64, c uint64) uintptr {
	if len(s) < 3 || c != ^uint64(0) {
		return 0
	}
	r := x >> c
	if uint64(r) > 1 {
		return 0
	}
	idx := (r & 0x3ffffffffffffffe) << 1
	return s[idx]
}

//go:noinline
func constShift(x int64) int64 {
	const c = ^uint64(1)
	return ((x >> c) & 1) << 4
}

func main() {
	TestShiftMaskSignedBounds()
}

func TestShiftMaskSignedBounds() {
	if got := constShift(-1); got != 16 {
		fmt.Printf("constShift(-1): got %d, want 16\n", got)
		os.Exit(1)
	}

	p := &pair{buf: [4]uintptr{goodVal}, after: badVal}
	if got := readAt(p.buf[:3], 1, ^uint64(0)); got != goodVal {
		fmt.Printf("readAt(p.buf[:3], 1, ^uint64(0)): got %#x, want %#x (out-of-bounds read)\n", got, uint64(goodVal))
		os.Exit(1)
	}
}
