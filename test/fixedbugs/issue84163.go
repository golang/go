// run

//go:build linux || darwin

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Make sure that combining loads and stores doesn't read past the
// end of a slice before the length of the slice has been checked.

package main

import (
	"fmt"
	"syscall"
)

//go:noinline
func copy2(dst *[8]byte, s []byte, p *int, cond bool) {
	if len(s) < 1 {
		return
	}
	x0 := s[0]
	if len(s) >= 2 {
		x1 := s[1]
		*p = 1
		if cond {
			dst[0], dst[1] = x0, x1
		}
	}
}

//go:noinline
func copy4(dst *[8]byte, s []byte, p *int, cond bool) {
	if len(s) < 1 {
		return
	}
	x0 := s[0]
	if len(s) >= 4 {
		x1, x2, x3 := s[1], s[2], s[3]
		*p = 1
		if cond {
			dst[0], dst[1], dst[2], dst[3] = x0, x1, x2, x3
		}
	}
}

//go:noinline
func copy8(dst *[8]byte, s []byte, p *int, cond bool) {
	if len(s) < 1 {
		return
	}
	x0 := s[0]
	if len(s) >= 8 {
		x1, x2, x3, x4, x5, x6, x7 := s[1], s[2], s[3], s[4], s[5], s[6], s[7]
		*p = 1
		if cond {
			dst[0], dst[1], dst[2], dst[3] = x0, x1, x2, x3
			dst[4], dst[5], dst[6], dst[7] = x4, x5, x6, x7
		}
	}
}

func main() {
	// Map two pages, and make the second one inaccessible.
	p := syscall.Getpagesize()
	b, err := syscall.Mmap(-1, 0, 2*p, syscall.PROT_READ|syscall.PROT_WRITE, syscall.MAP_ANON|syscall.MAP_PRIVATE)
	if err != nil {
		panic(err)
	}
	if err := syscall.Mprotect(b[p:], syscall.PROT_NONE); err != nil {
		panic(err)
	}
	b = b[:p:p]
	for i := range 8 {
		b[p-8+i] = byte(i + 1)
	}

	for _, test := range []struct {
		n int
		f func(dst *[8]byte, s []byte, p *int, cond bool)
	}{
		{2, copy2},
		{4, copy4},
		{8, copy8},
	} {
		var x int
		for n := range test.n {
			// Too short, must not write dst or read past the end of b.
			var got [8]byte
			test.f(&got, b[p-n:], &x, true)
			if got != [8]byte{} {
				panic(fmt.Sprintf("copy%d of %d bytes: got %v, want zeros", test.n, n, got))
			}
		}
		var got, want [8]byte
		test.f(&got, b[p-test.n:], &x, true)
		copy(want[:], b[p-test.n:])
		if got != want {
			panic(fmt.Sprintf("copy%d: got %v, want %v", test.n, got, want))
		}
	}
}
