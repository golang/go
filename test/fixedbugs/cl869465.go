// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"fmt"
	"unsafe"
)

//go:noinline
func growStack(n int) {
	if n > 0 {
		growStack(n - 1)
	}
}

//go:noinline
func id(u uintptr) uintptr { return u }

//go:noinline
func f(i int) (uintptr, uintptr) {
	var local int
	var arr [4]*int
	arr[i] = &local
	u := *(*uintptr)(unsafe.Pointer(&arr[i]))
	before := id(u)
	growStack(500)
	return before, u
}

func main() {
	before, after := f(1)
	if after != before {
		panic(fmt.Sprintf("uintptr = %#x, want %#x", after, before))
	}
}
