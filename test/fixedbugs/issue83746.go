// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

func seq(yield func(int) bool) {
	for i := range 3 {
		if !yield(i) {
			return
		}
	}
}

func main() {
	n := 0
	for x := range seq {
		func() {
		L: // same name as the label below, but in a different scope
			for {
				break L
			}
		}()
		if x == 1 {
			goto L
		}
		n++
	}
	panic("goto L did not leave the loop")
L:
	if n != 1 {
		panic(n)
	}
}
