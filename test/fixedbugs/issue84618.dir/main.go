// Copyright 2027 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"./a"
	"./b"
	"./c"
	"./d"
)

func main() {
	if a.Y != 2 {
		println("a.Y =", a.Y, "want 2")
		panic("FAIL")
	}
	if b.Y[1] != 2 {
		println("b.Y[1] =", b.Y[1], "want 2")
		panic("FAIL")
	}
	if c.Y != 2 {
		println("c.Y =", c.Y, "want 2")
		panic("FAIL")
	}
	if d.Y != 2 {
		println("d.Y =", d.Y, "want 2")
		panic("FAIL")
	}
}
