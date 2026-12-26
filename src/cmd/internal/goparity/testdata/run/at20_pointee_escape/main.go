// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"fmt"
	"os"
)

type node struct {
	next *node
	val  int
}

//go:noinline
func storeTwoLevels(o, mid, p *node) {
	mid.next = p
	o.next = mid
}

//go:noinline
func clobberStack(depth int) int {
	var pad [32]int
	pad[depth%32] = depth + 1
	if depth <= 0 {
		return pad[0]
	}
	return pad[depth%32] + clobberStack(depth-1)
}

func exercise() int {
	var a, mid, b node
	b.val = 42
	storeTwoLevels(&a, &mid, &b)
	_ = clobberStack(32)
	return a.next.next.val
}

func main() {
	got := exercise()
	if got != 42 {
		fmt.Printf("LAW pointee_escape got=%d want=42\n", got)
		os.Exit(1)
	}
	fmt.Println("pointee ok", got)
	fmt.Println("ok")
}
