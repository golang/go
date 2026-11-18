// run

//go:build js

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Test that a panic in a js.FuncOf callback can be recovered by a deferred
// call in a frame below the JavaScript call that invoked the callback.
//
// Under GOWASM=stackswitch, the callback runs on a new continuation for the
// same goroutine, so the recovering frame has no live Wasm frame on the
// continuation the panic unwinds. The unwind must reach wasm_goentry and
// restart at the recovering frame, as it does without stack switching,
// rather than escape into JavaScript.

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
	// Exit without returning to the JavaScript event loop: the JavaScript
	// frames of the interrupted call are never resumed.
	os.Exit(0)
}
