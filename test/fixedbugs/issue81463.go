// run -race

//go:build amd64 && cgo && (linux || darwin)

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// The splitload rule for CMPQload gave the split-off 64-bit load the
// type of the other compare operand, here a uint8. The race detector's
// racefuncexit call forced that load to be spilled and restored as a
// uint8, losing all but its low byte.

package main

type leftInt interface {
	uint8 | int32
}

type rightInt interface {
	uint8 | int64
}

func compare[L leftInt, R rightInt](left L, right R) int {
	if int64(left) < int64(right) {
		return 1
	}
	return -1
}

func main() {
	if dispatch(uint8(0), int64(-1)) == 1 {
		panic("bad")
	}
}

func dispatch(l, r any) int {
	if left, ok := l.(int32); ok {
		right := r.(int64)
		return compare(left, right)
	}
	left := l.(uint8)
	switch right := r.(type) {
	case int64:
		return compare(left, right)
	case uint8:
		return compare(left, right)
	default:
		return 0
	}
}
