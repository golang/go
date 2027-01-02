// run

// Copyright 2027 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// The data of a large value converted to an interface is allocated on the
// heap even if the interface does not escape. Make sure that it does not
// point to the stack.

package main

type large struct {
	pad [1024]byte
	p   *int
}

func main() {
	// Use a new goroutine, so that growStack has to move the stack.
	done := make(chan bool)
	go func() {
		defer close(done)
		test()
	}()
	<-done
}

//go:noinline
func test() {
	x := 1
	var i any = large{p: &x}
	growStack(100)
	x = 2
	if got := *i.(large).p; got != 2 {
		println("got", got, "want 2")
		panic("fail")
	}
}

//go:noinline
func growStack(n int) byte {
	var frame [1024]byte
	if n > 0 {
		frame[n] = growStack(n - 1)
	}
	return frame[n/2]
}
