// errorcheck -0 -m

//go:build !goexperiment.newinliner

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Test escape analysis and inlining for returns from range-over-func
// loop bodies when the iterator is inlined.
// The results should not be moved to the heap, each parameter should leak
// only to the result it is returned as, and a small function taking
// the iterator as a parameter should remain inlinable.

package escape

func seq(yield func(int) bool) { // ERROR "can inline seq" "yield does not escape"
	for i := range 3 {
		if !yield(i) {
			return
		}
	}
}

func ReturnParams(p, q *int) (*int, *int) { // ERROR "can inline ReturnParams" "leaking param: p to result #rv1 level=0" "leaking param: q to result #rv2 level=0"
	for x := range seq { // ERROR "can inline ReturnParams-range1" "inlining call to seq" "inlining call to ReturnParams-range1"
		if x == 1 {
			return p, q
		}
	}
	return nil, nil
}

type errT struct{}

func (*errT) Error() string { return "" } // ERROR "can inline \(\*errT\).Error"

func ReturnError(p *int, e *errT) (*int, error) { // ERROR "can inline ReturnError" "leaking param: p to result #rv1 level=0" "leaking param: e to result #rv2 level=0"
	for x := range seq { // ERROR "can inline ReturnError-range1" "inlining call to seq" "inlining call to ReturnError-range1"
		if x == *p {
			return p, nil
		}
		if x == -*p {
			return nil, e
		}
	}
	return nil, nil
}

// The results are moved to the heap on every call, even if the loop does not run.
func Find(s func(func(int) bool), a, b int) (int, int, bool) { // ERROR "can inline Find" "leaking param: s" "moved to heap: #rv1" "moved to heap: #rv2" "moved to heap: #rv3"
	for x := range s { // ERROR "can inline Find-range1" "moved to heap: #state1" "func literal escapes to heap"
		for y := range s { // ERROR "can inline Find-range1-range1" "moved to heap: #state2" "func literal escapes to heap"
			if x == a && y == b {
				return x, y, true
			}
		}
	}
	return 0, 0, false
}

func UseFind() int {
	x, y, _ := Find(seq, 1, 2) // ERROR "inlining call to Find-range1" "inlining call to Find" "inlining call to seq" "func literal does not escape"
	return x + y
}
