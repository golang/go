// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Fails on amd64 with CL 833045 patchset 22.

package main

type myInt32 int32

//go:noinline
func use(int32) {}

//go:noinline
func clobber(p *uint64) { *p = 999 }

//go:noinline
func rem(x, y int32, p *uint64) bool {
	use(x % y)
	b := uint64(uint32(myInt32(x) % myInt32(y)))
	cmp := *p < b
	clobber(p)
	return cmp
}

func main() {
	v := uint64(1 << 33)
	if rem(10, 3, &v) {
		panic("0x200000000 < 10%3 evaluated to true")
	}
}
