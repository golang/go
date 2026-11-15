// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Test an 8-bit unsigned remainder by a constant
// when the dividend becomes constant late in compilation.

package main

import "fmt"

// Indexing a string with idx0() yields a constant byte,
// but only once the load is lowered, after early constant folding.
func idx0() int { return 0 }

//go:noinline
func rem() uint8 {
	k := "\x56"[idx0()] // 86
	return k % 84
}

func main() {
	if got, want := rem(), uint8(2); got != want {
		panic(fmt.Sprintf("rem() = %d, want %d", got, want))
	}
}
