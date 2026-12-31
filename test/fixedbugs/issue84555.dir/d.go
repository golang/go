// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package d

import (
	"runtime"

	"./a"
)

func growStack(n int) int {
	var buf [1024]byte
	buf[0] = byte(n)
	if n <= 0 {
		return int(buf[0])
	}
	return growStack(n-1) + int(buf[0])
}

func Run(x int) *int {
	return do[int](x)
}

func do[T any](x int) *T {
	return a.Call(func() *T {
		if x < 0 {
			return nil
		}
		return new(T)
	}, func() {
		_ = growStack(32)
		runtime.GC()
	})
}
