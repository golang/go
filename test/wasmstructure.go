// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Test control flow for the "wasm structure" pass under GOWASM=stackswitch:
// loops with break and continue, many merge points, defer and recover (in
// loops, multiple, and conditional), and irreducible goto loops (which fall
// back to the dispatch loop). It runs on every architecture, but exercises
// the pass only under GOWASM=stackswitch.

package main

import "fmt"

//go:noinline
func irreducible(n int) int {
	s := 0
	if n&1 == 0 {
		goto B
	}
A:
	s += 3
B:
	s += 5
	n--
	if n > 0 {
		goto A
	}
	return s
}

//go:noinline
func breakContinue(n int) int {
	s := 0
outer:
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			switch {
			case j == i:
				continue outer
			case i*j > 50:
				break outer
			case (i+j)%4 == 0:
				continue
			}
			s += i*10 + j
		}
	}
	return s
}

//go:noinline
func fanOut(n int) int {
	s := 0
	switch n % 16 {
	case 0:
		s = 1
	case 1:
		s = 2
	case 2:
		s = 3
	case 3:
		s = 5
	case 4:
		s = 8
	case 5:
		s = 13
	case 6:
		s = 21
	case 7:
		s = 34
	case 8:
		goto L1
	case 9:
		goto L2
	case 10:
		goto L3
	default:
		s = -n
	}
	return s
L1:
	s += 100
L2:
	s += 200
L3:
	s += 300
	return s
}

//go:noinline
func deferLoop(n int) (r int) {
	for i := 0; i < n; i++ {
		defer func() { r = r*2 + i }()
	}
	return 1
}

//go:noinline
func recoverLoop(n int) (count int) {
	for i := 0; i < n; i++ {
		func() {
			defer func() {
				if recover() != nil {
					count++
				}
			}()
			if i%2 == 0 {
				panic(i)
			}
		}()
	}
	return count
}

//go:noinline
func multiDefer(n int) (s string) {
	defer func() { s += "a" }()
	if n > 0 {
		defer func() { s += "b" }()
	}
	defer func() {
		if r := recover(); r != nil {
			s += fmt.Sprint(r)
		}
	}()
	if n > 1 {
		panic("p")
	}
	return "x"
}

func main() {
	check := func(name string, got, want any) {
		if fmt.Sprint(got) != fmt.Sprint(want) {
			panic(fmt.Sprintf("%s = %v, want %v", name, got, want))
		}
	}
	check("irreducible(4)", irreducible(4), 29)
	check("irreducible(5)", irreducible(5), 40)
	check("breakContinue(9)", breakContinue(9), 1541)
	for n, want := range []int{1, 2, 3, 5, 8, 13, 21, 34, 600, 500, 300, -11} {
		check(fmt.Sprintf("fanOut(%d)", n), fanOut(n), want)
	}
	check("deferLoop(4)", deferLoop(4), 50)
	check("recoverLoop(7)", recoverLoop(7), 4)
	check("multiDefer(0)", multiDefer(0), "xa")
	check("multiDefer(1)", multiDefer(1), "xba")
	check("multiDefer(2)", multiDefer(2), "pba")
}
