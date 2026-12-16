// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Test converting a boolean to an integer when the boolean
// simplifies to a single-bit mask only late in compilation.

package main

import "fmt"

//go:noinline
func f(b bool, n int) int {
	// k is always 0, but the compiler proves that only
	// after the generic simplifications have run.
	k := 0
	for i := 0; i < n; i++ {
		if k == 1 {
			k = 2
		}
	}
	t := k == 0 // true
	z := k == 1 // false
	r := 0
	if (b && t) != z {
		r = 1
	}
	return r
}

func main() {
	if got, want := f(false, 1), 0; got != want {
		panic(fmt.Sprintf("f(false, 1) = %d, want %d", got, want))
	}
	if got, want := f(true, 1), 1; got != want {
		panic(fmt.Sprintf("f(true, 1) = %d, want %d", got, want))
	}
}
