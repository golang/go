// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"fmt"
	"os"
	"time"
)

type contextual struct {
	errdefer int
	yield    int
	scope    int
	group    int
	readonly int
	limit    int
}

func group(ch chan int) {
	ch <- 19
}

func errdefer(v int) int { return v + 3 }

func main() {
	yield := 5
	scope := 7
	readonly := 11
	limit := 13
	c := contextual{
		errdefer: errdefer(2),
		yield:    yield,
		scope:    scope,
		group:    17,
		readonly: readonly,
		limit:    limit,
	}
	ch := make(chan int, 1)
	go group(ch)
	var got int
	select {
	case got = <-ch:
	case <-time.After(2 * time.Second):
		fmt.Println("LAW group_call timeout")
		os.Exit(1)
	}
	sum := c.errdefer + c.yield + c.scope + c.group + c.readonly + c.limit + got
	if sum != 77 {
		fmt.Printf("LAW contextual_sum got=%d want=77\n", sum)
		os.Exit(1)
	}
	fmt.Println("contextual ok", sum)
	fmt.Println("ok")
}
