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

var fence int

func tick() int {
	fence++
	return fence
}

//go:noinline
func makeSlice(doPanic bool) (s []uintptr) {
	defer func() {
		recover()
	}()
	var sink int
	for i := range 4 {
		s, sink = append(s, uintptr(goodVal+i)), tick()
	}
	_ = sink
	if doPanic {
		panic("unwind")
	}
	return
}

//go:noinline
func clobberStack(s []uintptr) uintptr {
	defer func() { recover() }()
	var buf [64]uintptr
	for i := range buf {
		buf[i] = badVal
	}
	if buf[0] == 0 {
		return 0
	}
	return s[0]
}

func main() {
	normal := makeSlice(false)
	if got := clobberStack(normal); got != goodVal {
		fmt.Printf("normal return: got %#x, want %#x\n", got, uint64(goodVal))
		os.Exit(1)
	}

	unwound := makeSlice(true)
	if got := clobberStack(unwound); got != goodVal {
		fmt.Printf("panic/recover return: got %#x, want %#x (dangling stack slice)\n", got, uint64(goodVal))
		os.Exit(1)
	}
}

