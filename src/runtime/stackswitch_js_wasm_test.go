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

// wasmExportCallExport is provided by wasm_exec.js. It calls the
// testExport0 and testExport exports below from the host, while the calling
// goroutine is running.
//
//go:wasmimport _gotest callExport
func wasmExportCallExport(a int32, b int64) int64

// wasmExportMode selects what testExport does when the host calls it.
var wasmExportMode string

var wasmExportSink []byte

//go:wasmexport testExport0
func wasmExportTest0() {}

//go:wasmexport testExport
func wasmExportTest(a int32, b int64) int64 {
	switch wasmExportMode {
	case "alloc":
		wasmExportSink = make([]byte, 1<<20)
	case "growstack":
		wasmExportGrow(1000)
	case "goroutine":
		ch := make(chan int64)
		go func() { ch <- b }()
		return int64(a) + <-ch
	case "gc":
		runtime.GC()
	}
	return int64(a) + b
}

//go:noinline
func wasmExportGrow(n int) int {
	var buf [256]byte
	if n == 0 {
		return int(buf[0])
	}
	return wasmExportGrow(n-1) + int(buf[1])
}

// TestWasmExportStackSwitch calls a //go:wasmexport function from a host
// import under GOWASM=stackswitch. The export runs in a continuation under a
// nested wasm_host_loop (wasm_export_call), so it may allocate, grow its
// stack, run GC, and switch goroutines.
func TestWasmExportStackSwitch(t *testing.T) {
	for _, mode := range []string{"trivial", "alloc", "growstack", "goroutine", "gc"} {
		t.Run(mode, func(t *testing.T) {
			wasmExportMode = mode
			defer func() { wasmExportMode = "" }()
			if got, want := wasmExportCallExport(1, 2), int64(3); got != want {
				t.Errorf("callExport(1, 2) = %d, want %d", got, want)
			}
		})
	}
}

// wasmContInUse returns the number of continuations not in the pool, which
// includes any left behind by host calls into Go.
func wasmContInUse() int32 { return runtime.WasmContCreated() - runtime.WasmContPooled() }

// TestWasmExportContinuations checks that //go:wasmexport calls made while
// the calling goroutine runs reuse a pooled continuation instead of
// leaving one behind each time.
func TestWasmExportContinuations(t *testing.T) {
	base := runtime.NumGoroutine()
	ch := make(chan int)
	wasmExportCallExport(1, 2) // create the pooled continuation
	waitGoroutines(t, base)
	before := wasmContInUse()
	for i := range 200 {
		wasmExportCallExport(1, 2)
		go func() { ch <- i }() // switch goroutines, suspending this one
		<-ch
	}
	waitGoroutines(t, base)
	if d := wasmContInUse() - before; d > 0 {
		t.Errorf("continuations in use grew by %d over 200 export calls, want 0", d)
	}
}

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
