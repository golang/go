// compile

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Fails on loong64 with CL 833045 patchset 22.

package p

func shift(x int32, n int) int64 {
	k := 0
	for range n {
		k = k * 3
	}
	y := x + int32(k)
	s := uint32(k) + 31
	return int64((x + y) << (s & 31))
}
