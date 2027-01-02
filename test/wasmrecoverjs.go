// run

//go:build js

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Test that a panic in a js.FuncOf callback can be recovered by a deferred
// call in a frame below the JavaScript call that invoked the callback.
//
// Under GOWASM=stackswitch, the callback runs on a separate continuation for
// the same goroutine, so the recovering frame has no live Wasm frame on the
// continuation the panic unwinds. The recovery must wait until JavaScript
// returns to the outer continuation, and unwind there, rather than escape
// into JavaScript.

package main

import (
	"os"
	"syscall/js"
)

func cross() (r any) {
	defer func() { r = recover() }()
	f := js.FuncOf(func(this js.Value, args []js.Value) any {
		panic("from callback")
	})
	defer f.Release()
	js.Global().Get("Reflect").Call("apply", f, js.Null(), js.Global().Get("Array").New())
	return "not reached"
}

func main() {
	println("recovered:", cross().(string))
	// Exit directly: after this recovery, the default port cannot safely
	// return to the JavaScript event loop.
	os.Exit(0)
}
