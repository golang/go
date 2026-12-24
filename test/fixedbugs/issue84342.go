// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// All case expressions of a switch, and all channel operands and
// sent values of a select, are evaluated before the body of any clause.
// A closure in one of them must capture by reference a variable that is
// assigned in a clause that comes earlier in the source.

package main

import "fmt"

var f func() int

func save(fn func() int) bool {
	f = fn
	return false
}

func send(fn func() int) int {
	f = fn
	return 0
}

func pick(fn func() int, c chan int) chan int {
	f = fn
	return c
}

func switchDefault() int {
	x := 1
	switch {
	default:
		x = 7
	case save(func() int { return x }):
	}
	return x
}

func switchTag(b bool) int {
	x := 1
	switch b {
	default:
		x = 7
	case save(func() int { return x }):
	}
	return x
}

func selectDefault(c chan int) int {
	x := 1
	select {
	default:
		x = 7
	case c <- send(func() int { return x }):
	}
	return x
}

func selectRecv(ready, c chan int) int {
	x := 1
	select {
	case x = <-ready:
	case c <- send(func() int { return x }):
	}
	return x
}

func selectRecvOK(ready, c chan int) int {
	x, ok := 1, false
	select {
	case x, ok = <-ready:
	case c <- send(func() int {
		if !ok {
			return -1
		}
		return x
	}):
	}
	return x
}

func selectRecvBody(ready, c chan int) int {
	x := 1
	select {
	case <-ready:
		x = 7
	case <-pick(func() int { return x }, c):
	}
	return x
}

// The channel operand and the received value are in the same clause.
func selectSameClause(ready chan int) int {
	x := 1
	select {
	case x = <-pick(func() int { return x }, ready):
	}
	return x
}

func main() {
	ready := make(chan int, 1)
	c := make(chan int)
	fill := func() chan int {
		ready <- 7
		return ready
	}

	check("switchDefault", switchDefault())
	check("switchTag", switchTag(true))
	check("selectDefault", selectDefault(c))
	check("selectRecv", selectRecv(fill(), c))
	check("selectRecvOK", selectRecvOK(fill(), c))
	check("selectRecvBody", selectRecvBody(fill(), c))
	check("selectSameClause", selectSameClause(fill()))
}

func check(name string, x int) {
	if got := f(); x != 7 || got != 7 {
		panic(fmt.Sprintf("%s: x = %d, f() = %d, want 7, 7", name, x, got))
	}
}
