// compile

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Fails on loong64 with CL 833045 patchset 22.

package p

func signed(x int64, n int) int {
	k := 0
	for range n {
		k = k * 3
	}
	z := k == 0
	y := x < x
	if z != y {
		return 1
	}
	return 2
}

func unsigned(x uint64, n int) int {
	k := 0
	for range n {
		k = k * 3
	}
	z := k == 0
	y := x < x
	if z != y {
		return 1
	}
	return 2
}
