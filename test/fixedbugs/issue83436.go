// compile

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package p

type Integers interface{ ~int8 | ~uint32 }

func f[T Integers](v T, c bool) T {
	if c {
		return any(int8(-1)).(T)
	}
	return v
}
func g[T Integers](x any, v T) T {
	switch x.(type) {
	case int8:
		return any(int8(-1)).(T)
	}
	return v
}
func h[T Integers](v T, c bool) T {
	var x any = v
	if c {
		x = int8(5)
	}
	switch x.(type) {
	case int8:
		return any(int8(-1)).(T)
	}
	return v
}

var (
	_ = f[uint32]
	_ = g[uint32]
	_ = h[uint32]
)
