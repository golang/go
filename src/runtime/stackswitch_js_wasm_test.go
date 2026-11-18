// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build wasm.stackswitch

package runtime_test

import (
	"runtime"
	"syscall/js"
	"testing"
)

// wasmContInUse returns the number of continuations not in the pool, which
// includes any left behind by host calls into Go.
func wasmContInUse() int32 { return runtime.WasmContCreated() - runtime.WasmContPooled() }

// wasmCallJS calls f through JavaScript, so that f runs in a synchronous
// callback on a new host level.
func wasmCallJS(f func()) {
	cb := js.FuncOf(func(js.Value, []js.Value) any {
		f()
		return nil
	})
	defer cb.Release()
	js.Global().Get("Reflect").Call("apply", cb, js.Null(), js.Global().Get("Array").New())
}

// TestWasmCallbackContinuations checks that synchronous js.FuncOf callbacks
// reuse a continuation instead of leaving one behind each time.
func TestWasmCallbackContinuations(t *testing.T) {
	base := runtime.NumGoroutine()
	ch := make(chan int)
	wasmCallJS(func() {}) // warm up the callback path and pool
	waitGoroutines(t, base)
	before := wasmContInUse()
	for i := range 200 {
		wasmCallJS(func() {})
		go func() { ch <- i }() // switch goroutines, suspending this one
		<-ch
	}
	waitGoroutines(t, base)
	if d := wasmContInUse() - before; d > 0 {
		t.Errorf("continuations in use grew by %d over 200 callbacks, want 0", d)
	}
}

// TestWasmCallbackNesting checks that js.FuncOf callbacks can nest past
// wasmContFree's initial capacity of 64, and that nesting again reuses the
// continuations.
func TestWasmCallbackNesting(t *testing.T) {
	const depth = 100
	var nest func(n int) int
	nest = func(n int) int {
		if n == depth {
			return n
		}
		var r int
		wasmCallJS(func() { r = nest(n + 1) })
		return r
	}
	base := runtime.NumGoroutine()
	if got := nest(0); got != depth {
		t.Fatalf("nest(0) = %d, want %d", got, depth)
	}
	waitGoroutines(t, base)
	before := wasmContInUse()
	nest(0)
	waitGoroutines(t, base)
	if d := wasmContInUse() - before; d > 0 {
		t.Errorf("continuations in use grew by %d over %d nested callbacks, want 0", d, depth)
	}
}
