// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"fmt"

	iface1 "issue21282.dir/p1/iface"
	iface2 "issue21282.dir/p2/iface"
)

func main() {
	want := [4]bool{true, true, true, true}
	if got := iface1.Check(); got != want {
		fmt.Printf("p1/iface.Check() = %v, want %v\n", got, want)
	}
	if got := iface2.Check(); got != want {
		fmt.Printf("p2/iface.Check() = %v, want %v\n", got, want)
	}
}
