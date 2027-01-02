// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build wasm.stackswitch

package runtime_test

import (
	"runtime"
	"syscall/js"
	"testing"
	"time"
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
	case "panic":
		panic("export")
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

// wasmRecoverAcross runs f nested in levels JavaScript callbacks and recovers
// any panic in a frame below the outermost call.
//
//go:noinline
func wasmRecoverAcross(levels int, f func()) (r any) {
	defer func() { r = recover() }()
	var call func(n int)
	call = func(n int) {
		if n == 0 {
			f()
			return
		}
		wasmCallJS(func() { call(n - 1) })
	}
	call(levels)
	return "not reached"
}

// checkWasmHostState checks that no recovery is left pending, no unwinding
// is in progress, and the host levels are back to depth.
func checkWasmHostState(t *testing.T, name string, depth int32) {
	t.Helper()
	if d := runtime.WasmUnwindOff(); d != 0 {
		t.Fatalf("%s: wasmUnwindOff = %d, want 0", name, d)
	}
	if n := runtime.WasmUnwindPending(); n != 0 {
		t.Fatalf("%s: wasmUnwindPending = %d, want 0", name, n)
	}
	if d := runtime.WasmHostDepth(); d != depth {
		t.Fatalf("%s: wasmHostDepth = %d, want %d", name, d, depth)
	}
}

// TestWasmRecoverAcrossHost checks recoveries whose recovering frame is below
// one or more host calls into Go: the recovery waits for the host to return to
// the recovering frame's continuation (see runtime.wasmHostLevel). It covers
// js.FuncOf callbacks at one and two levels, a //go:wasmexport function
// called from a host import, and a recovery inside a callback, which needs no
// pending unwind. Each case runs many times, to check that abandoned levels
// leave no state behind.
func TestWasmRecoverAcrossHost(t *testing.T) {
	depth := runtime.WasmHostDepth()
	for range 100 {
		if r := wasmRecoverAcross(1, func() { panic("one") }); r != "one" {
			t.Fatalf("one level: recovered %v, want one", r)
		}
		checkWasmHostState(t, "one level", depth)
		if r := wasmRecoverAcross(2, func() { panic("two") }); r != "two" {
			t.Fatalf("two levels: recovered %v, want two", r)
		}
		checkWasmHostState(t, "two levels", depth)
		r := func() (r any) {
			defer func() { r = recover() }()
			wasmExportMode = "panic"
			defer func() { wasmExportMode = "" }()
			wasmExportCallExport(1, 2)
			return "not reached"
		}()
		if r != "export" {
			t.Fatalf("export: recovered %v, want export", r)
		}
		checkWasmHostState(t, "export", depth)
		// The callback grows the goroutine's stack, which moves the
		// recovering frame, before it panics.
		grown := make(chan any)
		go func() { // a new goroutine starts with a small stack
			grown <- wasmRecoverAcross(1, func() { useStackKB(64); panic("grown") })
		}()
		if r := <-grown; r != "grown" {
			t.Fatalf("after stack growth in a callback: recovered %v, want grown", r)
		}
		checkWasmHostState(t, "stack growth", depth)
		var inner any
		wasmCallJS(func() {
			defer func() { inner = recover() }()
			panic("inner")
		})
		if inner != "inner" {
			t.Fatalf("inside a callback: recovered %v, want inner", inner)
		}
		checkWasmHostState(t, "inside a callback", depth)
	}
	// Callbacks and goroutine switches still work.
	ch := make(chan int)
	wasmCallJS(func() { go func() { ch <- 1 }() })
	if <-ch != 1 {
		t.Fatal("bad value")
	}
}

// TestWasmCallbackAfterAbandon checks that a callback the host makes after
// an abandoned one, before returning to the recovering frame's import, runs
// normally: a pending recovery only affects the host levels on its path. In
// the nested case, the second callback itself recovers a panic across a host
// call, which must not replace the outer pending recovery.
func TestWasmCallbackAfterAbandon(t *testing.T) {
	for _, nested := range []bool{false, true} {
		depth := runtime.WasmHostDepth()
		f := js.Global().Get("Function").New("a", "b", "a(); b();")
		first := js.FuncOf(func(js.Value, []js.Value) any { panic("first") })
		ran := false
		var inner any
		second := js.FuncOf(func(js.Value, []js.Value) any {
			js.Global().Get("Object") // a host import inside the callback
			if nested {
				inner = wasmRecoverAcross(1, func() { panic("inner") })
			}
			ran = true
			return nil
		})
		r := func() (r any) {
			defer func() { r = recover() }()
			f.Invoke(first, second)
			return "not reached"
		}()
		first.Release()
		second.Release()
		if r != "first" {
			t.Errorf("nested=%v: recovered %v, want first", nested, r)
		}
		if !ran {
			t.Errorf("nested=%v: the second callback did not complete", nested)
		}
		if nested && inner != "inner" {
			t.Errorf("nested=%v: second callback recovered %v, want inner", nested, inner)
		}
		checkWasmHostState(t, "after abandon", depth)
		// Go can still return to the JavaScript event loop and be
		// called back from it.
		time.Sleep(time.Millisecond)
	}
}

// wasmRecoverInner recovers a panic of its own.
func wasmRecoverInner() (r any) {
	defer func() { r = recover() }()
	panic("inner")
}

//go:noinline
func wasmGoexitAt(depth int) {
	var pad [64]byte
	if depth > 0 {
		wasmGoexitAt(depth - 1)
		_ = pad
		return
	}
	runtime.Goexit()
}

// TestWasmCallbackAfterAbandonState checks that a callback the host makes
// after an abandoned one does not see the abandoned frames' state: the
// open-coded defer state that runtime.recovery saves for the recovering
// frame, and, after a Goexit in a callback, Goexit's _panic, which is in a
// frame the second callback's stack reuses.
func TestWasmCallbackAfterAbandonState(t *testing.T) {
	f := js.Global().Get("Function").New("a", "b", "a(); b();")
	var funcs []js.Func
	defer func() {
		for _, fn := range funcs {
			fn.Release()
		}
	}()
	invoke := func(a, b func()) {
		fa := js.FuncOf(func(js.Value, []js.Value) any { a(); return nil })
		fb := js.FuncOf(func(js.Value, []js.Value) any { b(); return nil })
		funcs = append(funcs, fa, fb)
		f.Invoke(fa, fb)
	}

	var inner any
	ranDefer := false
	func() {
		defer func() { ranDefer = true }() // left for deferreturn
		defer func() { recover() }()
		invoke(func() { panic("first") }, func() { inner = wasmRecoverInner() })
	}()
	if inner != "inner" || !ranDefer {
		t.Errorf("after a recovery: second callback recovered %v, deferred call ran %v; want inner, true", inner, ranDefer)
	}

	done := make(chan any, 1)
	go func() {
		invoke(func() { wasmGoexitAt(40) }, func() { done <- wasmRecoverInner() })
	}()
	if r := <-done; r != "inner" {
		t.Errorf("after a Goexit: second callback recovered %v, want inner", r)
	}
	// The second callback returned to JavaScript without waiting for this
	// goroutine to be idle, so JavaScript has returned from f.Invoke and
	// the pending Goexit has run.
	checkWasmHostState(t, "after abandon", runtime.WasmHostDepth())
}
