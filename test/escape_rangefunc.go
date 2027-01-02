// errorcheck -0 -m -l

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Test escape analysis for returns from range-over-func loop bodies
// when the iterator is not inlined, so the loop body closure escapes.
// The results should only be moved to the heap when the function
// could observe them before the iterator returns.

package escape

var sinkYield func(int) bool

func seq(yield func(int) bool) { // ERROR "leaking param: yield"
	sinkYield = yield
	yield(1)
}

// The results are moved to the heap on every call, even if the loop does not run.
func ReturnUnnamed(b bool) int { // ERROR "moved to heap: #rv1"
	if b {
		for x := range seq { // ERROR "func literal escapes to heap" "moved to heap: #state1"
			return x
		}
	}
	return 0
}

// The results are moved to the heap on every call, even if the loop does not run.
func ReturnNamed(b bool) (r int) { // ERROR "moved to heap: r"
	if b {
		for x := range seq { // ERROR "func literal escapes to heap" "moved to heap: #state1"
			return x
		}
	}
	return 0
}

// The results are moved to the heap on every call, even if the loop does not run.
func ReturnMulti(b bool) (int, string) { // ERROR "moved to heap: #rv1" "moved to heap: #rv2"
	if b {
		for x := range seq { // ERROR "func literal escapes to heap" "moved to heap: #state1"
			for y := range seq { // ERROR "func literal escapes to heap" "moved to heap: #state2"
				return x + y, "found"
			}
		}
	}
	return 0, ""
}

// With a defer, a panic from the iterator after the loop body returns
// could be recovered, so the result must be set by the return statement.
func ReturnDefer(b bool) int { // ERROR "moved to heap: #rv1"
	defer func() { recover() }() // ERROR "func literal does not escape"
	if b {
		for x := range seq { // ERROR "func literal escapes to heap" "moved to heap: #state1"
			return x
		}
	}
	return 0
}

var sink func() int

// The named result could be observed via a closure while the iterator runs.
func ReturnNamedUsed(b bool) (r int) { // ERROR "moved to heap: r"
	sink = func() int { return r } // ERROR "func literal escapes to heap"
	if b {
		for x := range seq { // ERROR "func literal escapes to heap" "moved to heap: #state1"
			return x
		}
	}
	return 0
}

type large struct {
	a [8]int
	s string
}

// The results are moved to the heap on every call, even if the loop does not run.
func ReturnLarge(b bool) (large, [4]string, error) { // ERROR "moved to heap: #rv1" "moved to heap: #rv2" "moved to heap: #rv3"
	if b {
		for range seq { // ERROR "func literal escapes to heap" "moved to heap: #state1"
			return large{s: "found"}, [4]string{}, nil
		}
	}
	return large{}, [4]string{}, nil
}

// The results are moved to the heap on every call, even if the loop does not run.
func ReturnGeneric[T any](b bool, v T) (T, bool) { // ERROR "moved to heap: #rv1" "moved to heap: #rv2"
	if b {
		for range seq { // ERROR "func literal escapes to heap" "moved to heap: #state1"
			return v, true
		}
	}
	return v, false
}

var _, _ = ReturnGeneric(true, 1)

// Loops which may run many times per call.
// The results are moved to the heap on every call, even if the loop does not run.
func ReturnInLoop(n int) int { // ERROR "moved to heap: #rv1"
	for range n {
		for x := range seq { // ERROR "func literal escapes to heap" "moved to heap: #state1"
			if x < 0 {
				return x
			}
		}
	}
	return 0
}

// The results are moved to the heap on every call, even if the loop does not run.
func ReturnGoto(n int) int { // ERROR "moved to heap: #rv1"
again:
	for x := range seq { // ERROR "func literal escapes to heap" "moved to heap: #state1"
		if x < 0 {
			return x
		}
	}
	if n--; n > 0 {
		goto again
	}
	return 0
}
