// run -ldflags=-debugtramp=2

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build loong64

// A linker-inserted trampoline clobbers R20 (used as its scratch register).
// The compiler must not assume R12-R15 or R20 survive a write barrier call
// (LoweredWB marks them clobbered), so a live value must not be kept in R20
// across it. See issue 83927.

package main

import (
	"fmt"
	"runtime"
)

type T struct{ p *int }

var sink *T

//go:noinline
func f(t *T, q *int, a, b, c, d, e, g, h, i, j, k, l, m, n, o int) int {
	// Enough integer values are live across the pointer store that,
	// without the fix, one of them would be kept in R20.
	a1, b1, c1, d1 := a*3, b*5, c*7, d*11
	e1, g1, h1, i1 := e*13, g*17, h*19, i*23
	j1, k1, l1, m1 := j*29, k*31, l*37, m*41
	n1, o1 := n*43, o*47
	p1, p2, p3, p4 := a^b, c^d, e^g, h^i
	t.p = q
	v := *t.p
	return (a1 ^ v) + (b1 ^ v) + (c1 ^ v) + (d1 ^ v) + (e1 ^ v) + (g1 ^ v) + (h1 ^ v) +
		(i1 ^ v) + (j1 ^ v) + (k1 ^ v) + (l1 ^ v) + (m1 ^ v) + (n1 ^ v) + (o1 ^ v) +
		(p1 ^ v) + (p2 ^ v) + (p3 ^ v) + (p4 ^ v)
}

func main() {
	// Keep the garbage collector running so that write barriers are enabled.
	go func() {
		for {
			runtime.GC()
		}
	}()

	t := new(T)
	sink = t
	x := new(int)
	const want = 3277
	for n := 0; n < 20000000; n++ {
		if got := f(t, x, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14); got != want {
			panic(fmt.Sprintf("iteration %d: got %d, want %d", n, got, want))
		}
	}
}
