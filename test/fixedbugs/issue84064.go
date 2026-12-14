// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Issue 84064: fractional-word Zero on 386 must keep a pointer type on the advanced
// destination pointer so stack copying adjusts it across calls.

package main

import "fmt"

//go:noinline
func growStack(n int) int {
	var pad [256]byte
	if n == 0 {
		return int(pad[0])
	}
	return growStack(n-1) + int(pad[n&255])
}

//go:noinline
func fillAndGrow21(p *[21]byte) {
	growStack(64)
	for i := range p {
		p[i] = 0xaa
	}
}

//go:noinline
func zeroTwice21(p *[21]byte) {
	*p = [21]byte{}
	fillAndGrow21(p)
	*p = [21]byte{}
}

//go:noinline
func fillAndGrow517(p *[517]byte) {
	growStack(64)
	for i := range p {
		p[i] = 0xaa
	}
}

//go:noinline
func zeroTwice517(p *[517]byte) {
	*p = [517]byte{}
	fillAndGrow517(p)
	*p = [517]byte{}
}

func main() {
	done := make(chan struct{})
	go func() {
		var buf21 [21]byte
		zeroTwice21(&buf21)
		for i, b := range buf21 {
			if b != 0 {
				panic(fmt.Sprintf("buf21[%d] = %#x, want 0", i, b))
			}
		}

		var buf517 [517]byte
		zeroTwice517(&buf517)
		for i, b := range buf517 {
			if b != 0 {
				panic(fmt.Sprintf("buf517[%d] = %#x, want 0", i, b))
			}
		}
		close(done)
	}()
	<-done
}
