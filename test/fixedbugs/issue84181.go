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

//go:noinline
func once(yield func(int) bool) {
	yield(0)
}

func tick() int {
	fence++
	return fence
}

//go:noinline
func makeNamed(doPanic bool) (s []uintptr) {
	for range once {
		defer func() {
			recover()
		}()
	}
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
func makeAnon(doPanic bool) []uintptr {
	for range once {
		defer func() {
			recover()
		}()
	}
	var s []uintptr
	var sink int
	for i := range 4 {
		s, sink = append(s, uintptr(goodVal+i)), tick()
	}
	_ = sink
	if doPanic {
		panic("unwind")
	}
	return s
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
	if got := clobberStack(makeNamed(false)); got != goodVal {
		fmt.Printf("named normal return: got %#x, want %#x\n", got, uint64(goodVal))
		os.Exit(1)
	}
	if got := clobberStack(makeNamed(true)); got != goodVal {
		fmt.Printf("named panic/recover return: got %#x, want %#x\n", got, uint64(goodVal))
		os.Exit(1)
	}
	if got := clobberStack(makeAnon(false)); got != goodVal {
		fmt.Printf("anon normal return: got %#x, want %#x\n", got, uint64(goodVal))
		os.Exit(1)
	}
	if s := makeAnon(true); s != nil {
		fmt.Printf("anon panic/recover return: got len=%d (non-nil), want nil\n", len(s))
		os.Exit(1)
	}
}
