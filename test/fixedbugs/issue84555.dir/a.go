// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package a

import "iter"

func Steps(n int) iter.Seq[int] {
	return func(yield func(int) bool) {
		for i := 0; i < n; i++ {
			if !yield(i) {
				return
			}
		}
	}
}

func Call[T any](fn func() T, hook func()) T {
	return internal[T](fn, hook)
}

func internal[T any](fn func() T, hook func()) T {
	var zero T
	for range Steps(2) {
		hook()
		zero = fn()
	}
	return zero
}
