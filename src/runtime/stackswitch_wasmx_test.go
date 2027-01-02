// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build (wasm && wasm.stackswitch) || (wasm32 && wasm32.stackswitch)

package runtime_test

import (
	"bytes"
	"fmt"
	itrace "internal/trace"
	"io"
	"iter"
	"runtime"
	"runtime/trace"
	"sync"
	"testing"
	"time"
	"unsafe"
)

func TestWasmContinuationTable(t *testing.T) {
	size := runtime.WasmContTableSize()
	if size <= 0 {
		t.Fatalf("continuation table size = %d, want > 0", size)
	}
	if old := runtime.WasmContTableGrow(1); old != size {
		t.Fatalf("table.grow returned %d, want previous size %d", old, size)
	}
	if got := runtime.WasmContTableSize(); got != size+1 {
		t.Fatalf("continuation table size = %d, want %d", got, size+1)
	}

	// Keep the goroutines alive together so their slots must be distinct.
	const count = 32
	slots := make(chan int32, count)
	done := make(chan struct{})
	defer close(done)
	for range count {
		go func() {
			slots <- runtime.WasmContSlot()
			<-done
		}()
	}
	seen := make(map[int32]bool)
	for range count {
		slot := <-slots
		if slot <= 0 || slot >= runtime.WasmContTableSize() {
			t.Errorf("goroutine continuation slot %d is outside the table", slot)
		}
		if seen[slot] {
			t.Errorf("goroutines share continuation slot %d", slot)
		}
		seen[slot] = true
	}
}

// blockedSlots starts n goroutines that block until release is closed and
// returns their continuation table slots.
func blockedSlots(n int, release chan struct{}) []int32 {
	slots := make(chan int32)
	for range n {
		go func() {
			slots <- runtime.WasmContSlot()
			<-release
		}()
	}
	s := make([]int32, n)
	for i := range s {
		s[i] = <-slots
	}
	return s
}

// TestWasmContSlotsDistinct checks that live goroutines have distinct slots
// within the table, and that none uses slot 0 (m0.g0's unused zero index).
func TestWasmContSlotsDistinct(t *testing.T) {
	if got := runtime.WasmContSlotOfM0G0(); got != 0 {
		t.Errorf("m0.g0 has slot %d, want 0", got)
	}
	release := make(chan struct{})
	defer close(release)
	slots := append(blockedSlots(100, release), runtime.WasmContSlot())
	size := runtime.WasmContTableSize()
	seen := make(map[int32]bool)
	for _, s := range slots {
		if s == 0 || s >= size {
			t.Errorf("slot %d: want in [1, %d)", s, size)
		}
		if seen[s] {
			t.Errorf("slot %d assigned to two live goroutines", s)
		}
		seen[s] = true
	}
}

// wasmContTableGrown is set once TestWasmContTableGrows has run. Repeated
// runs (-count) skip: each would need more goroutines than the last.
var wasmContTableGrown bool

// TestWasmContTableGrows blocks more goroutines than the table has slots,
// so that their first resumes must grow the table, and checks that every
// slot fits.
func TestWasmContTableGrows(t *testing.T) {
	if wasmContTableGrown {
		t.Skip("table already grown by an earlier run")
	}
	wasmContTableGrown = true
	initSize := runtime.WasmContTableSize()
	release := make(chan struct{})
	defer close(release)
	slots := blockedSlots(int(initSize)+10, release)
	size := runtime.WasmContTableSize()
	if size <= initSize {
		t.Fatalf("table size %d did not grow past %d", size, initSize)
	}
	for _, s := range slots {
		if s >= size {
			t.Fatalf("slot %d does not fit in the table (size %d)", s, size)
		}
	}
}

// TestWasmContReuseAfterExitAndPanic checks that a recycled g and its
// continuation work across normal return, runtime.Goexit, and panic/recover.
func TestWasmContReuseAfterExitAndPanic(t *testing.T) {
	done := make(chan int32, 1)
	for i := range 200 {
		go func(i int) {
			defer func() {
				if r := recover(); r != nil {
					done <- runtime.WasmContSlot()
				}
			}()
			switch i % 3 {
			case 0:
				done <- runtime.WasmContSlot()
			case 1:
				defer func() {
					done <- runtime.WasmContSlot()
				}()
				runtime.Goexit()
			case 2:
				panic("unwind")
			}
		}(i)
		if slot := <-done; slot <= 0 {
			t.Fatalf("iteration %d: invalid slot %d", i, slot)
		}
	}
}

// unwindThrough recurses n times (creating n+1 frames, each with a defer)
// before panicking, so recovery must unwind through n+1 frames with unwind
// handlers.
func unwindThrough(n int, ran *[]int) {
	defer func() { *ran = append(*ran, n) }()
	if n == 0 {
		panic("deep")
	}
	unwindThrough(n-1, ran)
}

// TestWasmUnwindRecover checks that panic unwinding stops at the recovering
// frame after running intermediate defers and leaves wasmUnwindOff zero. It
// covers plain recovery, re-panicking from a defer, modifying a named result
// after recovery, recovering twice in the same frame, and recovering once or
// twice during runtime.Goexit.
func TestWasmUnwindRecover(t *testing.T) {
	var ran []int
	got := func() (r any) {
		defer func() { r = recover() }()
		unwindThrough(3, &ran)
		return "not reached"
	}()
	if got != "deep" || len(ran) != 4 {
		t.Errorf("recover through 4 frames: got %v, ran %v; want deep, [0 1 2 3]", got, ran)
	}

	got = func() (r any) {
		defer func() { r = recover() }()
		func() {
			defer func() { panic(fmt.Sprint("re:", recover())) }()
			panic("first")
		}()
		return nil
	}()
	if got != "re:first" {
		t.Errorf("re-panic from deferred call: got %v, want re:first", got)
	}

	done := make(chan any)
	go func() {
		defer func() { done <- recover() }()
		defer func() { panic("during goexit") }()
		runtime.Goexit()
	}()
	if got := <-done; got != "during goexit" {
		t.Errorf("recover during Goexit: got %v, want during goexit", got)
	}

	// The handler runs the function's exit sequence: the remaining deferred
	// calls, which may modify named results.
	n := func() (n int) {
		defer func() { n *= 10 }()
		defer func() { recover(); n++ }()
		n = 4
		panic("x")
	}()
	if n != 50 {
		t.Errorf("named result after recovery: got %d, want 50", n)
	}

	// A deferred call run by the exit sequence panics, and a later one
	// recovers: the recovery unwinds into the same frame again, from its
	// handler.
	n = func() (n int) {
		defer func() { recover(); n += 100 }()
		defer func() { panic("second") }()
		defer func() { recover(); n++ }()
		panic("first")
	}()
	if n != 101 {
		t.Errorf("second recovery into the same frame: got %d, want 101", n)
	}

	// Two recoveries during one Goexit, each resuming Goexit's defer loop.
	counts := make(chan int)
	go func() {
		count := 0
		defer func() { counts <- count }()
		defer func() {
			if recover() != nil {
				count++
			}
		}()
		defer func() { panic("b") }()
		defer func() {
			if recover() != nil {
				count++
			}
		}()
		defer func() { panic("a") }()
		runtime.Goexit()
	}()
	if c := <-counts; c != 2 {
		t.Errorf("recoveries during Goexit: got %d, want 2", c)
	}

	if d := runtime.WasmUnwindOff(); d != 0 {
		t.Errorf("wasmUnwindOff = %d after recovery, want 0", d)
	}
}

// unwindMultiReturn defers calls in a loop, so that its defers aren't
// open-coded and each of its returns calls deferreturn. runtime.recovery
// resumes it at the first call (_func.deferreturn), whichever return comes
// after the panic, so the unwind handler must run that call's exit sequence.
//
//go:noinline
func unwindMultiReturn(path int) (a, b int) {
	for i := range 2 {
		defer func() { a += 10 * (i + 1) }()
	}
	defer func() {
		if recover() != nil {
			b = -1
		}
	}()
	a = path
	switch path {
	case 0:
		return a, 1
	case 1:
		unwindPanic("path 1")
		return a, 2
	case 2:
		unwindPanic("path 2")
		return a, 3
	}
	unwindPanic("path 3")
	return a, 4
}

//go:noinline
func unwindPanic(s string) { panic(s) }

// TestWasmUnwindRecoverMultiReturn checks the named results of a function
// with several returns after a recovery before each of them.
func TestWasmUnwindRecoverMultiReturn(t *testing.T) {
	for path, want := range [][2]int{{30, 1}, {31, -1}, {32, -1}, {33, -1}} {
		if a, b := unwindMultiReturn(path); a != want[0] || b != want[1] {
			t.Errorf("path %d: got %d, %d; want %d, %d", path, a, b, want[0], want[1])
		}
	}
}

// unwindCallerLine returns the line of the start of the function, and the
// line that a traceback shows for its frame while its unwind handler's exit
// sequence runs a deferred call after a recovery.
func unwindCallerLine() (start, line int) {
	_, _, start, _ = runtime.Caller(0)
	defer func() {
		pcs := make([]uintptr, 10)
		frames := runtime.CallersFrames(pcs[:runtime.Callers(1, pcs)])
		for {
			f, more := frames.Next()
			if f.Function == "runtime_test.unwindCallerLine" {
				line = f.Line
			}
			if !more {
				break
			}
		}
	}()
	defer func() { recover() }()
	unwindPanic("x")
	return start, -1
}

// TestWasmUnwindRecoverTraceback checks that a traceback from a deferred call
// that the unwind handler runs shows the recovering frame at the line of its
// deferreturn call, as without stack switching: the last return statement
// with open-coded defers, or the closing brace without them (-N).
func TestWasmUnwindRecoverTraceback(t *testing.T) {
	start, line := unwindCallerLine()
	if ret, end := start+16, start+17; line != ret && line != end {
		t.Errorf("unwindCallerLine at line %d in a traceback, want %d or %d", line, ret, end)
	}
}

// TestWasmUnwindRecoverStackMove checks that a recovered panic unwinds to the
// right frame after the goroutine's stack moves: the recovering frame's
// FRAMEOFF and wasmUnwindOff are offsets from g.stack.hi, which a stack copy
// keeps equal. It grows the stack (and lets the GC shrink it) between the
// recovering frame's entry and the panic, and grows the stack in a deferred
// call that the recovering frame's unwind handler runs before a second
// recovery into the same frame.
func TestWasmUnwindRecoverStackMove(t *testing.T) {
	type result struct {
		r             any
		moved, shrunk bool
	}
	run := func(f func() result) result {
		c := make(chan result)
		go func() { c <- f() }() // a new goroutine starts with a small stack
		return <-c
	}

	// Grow, then shrink while parked, then panic.
	park := make(chan bool)
	go func() {
		<-park
		runtime.GC()
		runtime.GC()
		park <- true
	}()
	got := run(func() (res result) {
		defer func() { res.r = recover() }()
		var x int // on the stack: only its address as an integer is kept
		before := uintptr(unsafe.Pointer(&x))
		useStackKB(64)
		grown := uintptr(unsafe.Pointer(&x))
		park <- true
		<-park
		res.moved = grown != before
		res.shrunk = uintptr(unsafe.Pointer(&x)) != grown
		panic("moved")
	})
	if got.r != "moved" || !got.moved || !got.shrunk {
		t.Errorf("recover after stack growth and shrinking: got %v, stack grown %v, shrunk %v; want moved, true, true", got.r, got.moved, got.shrunk)
	}

	// The handler's deferreturn runs a deferred call that grows the stack
	// and panics, and a later deferred call recovers into the same frame.
	got = run(func() (res result) {
		n := 0
		defer func() { recover(); n += 100; res.r = n }()
		defer func() { useStackKB(64); panic("second") }()
		defer func() { recover(); n++ }()
		panic("first")
	})
	if got.r != 101 {
		t.Errorf("second recovery into the same frame after stack growth: got %v, want 101", got.r)
	}

	if d := runtime.WasmUnwindOff(); d != 0 {
		t.Errorf("wasmUnwindOff = %d after recovery, want 0", d)
	}
}

// useStackKB uses about n KB of stack, so that the goroutine's stack grows
// beyond its starting size.
//
//go:noinline
func useStackKB(n int) int {
	var buf [1024]byte
	if n == 0 {
		return int(buf[0])
	}
	return useStackKB(n-1) + int(buf[n%len(buf)])
}

// TestWasmGoexitReuse checks that g's exiting by return, runtime.Goexit
// (including a deferred panic recovered during Goexit), or coroutine stop
// (iter.Pull) are reused without growing the continuation table.
func TestWasmGoexitReuse(t *testing.T) {
	seq := func(yield func(int) bool) {
		for i := 0; yield(i); i++ {
		}
	}
	done := make(chan int32, 1)
	round := func() {
		for i := range 4 {
			go func() {
				switch i {
				case 0:
				case 1:
					defer func() { recover() }()
					defer func() { panic("in Goexit") }()
					runtime.Goexit()
				case 2:
					runtime.Goexit()
				case 3:
					next, stop := iter.Pull(iter.Seq[int](seq))
					next()
					stop()
				}
			}()
			go func() { done <- runtime.WasmContSlot() }()
			if slot := <-done; slot <= 0 {
				t.Fatalf("invalid slot %d", slot)
			}
		}
	}
	for range 100 {
		round()
	}
	size := runtime.WasmContTableSize()
	for range 1000 {
		round()
	}
	if got := runtime.WasmContTableSize(); got != size {
		t.Errorf("table grew from %d to %d slots while goroutines were reused", size, got)
	}
}

// waitGoroutines yields until at most n goroutines exist, failing t if
// they don't exit within a minute.
func waitGoroutines(t *testing.T, n int) {
	t.Helper()
	deadline := time.Now().Add(time.Minute)
	for runtime.NumGoroutine() > n {
		if time.Now().After(deadline) {
			t.Fatalf("%d goroutines still running, want at most %d", runtime.NumGoroutine(), n)
		}
		runtime.Gosched()
	}
}

// TestWasmStackGrowth checks that goroutines can grow their stacks many
// times over, across goroutine switches and garbage collections, which may
// shrink the stacks.
func TestWasmStackGrowth(t *testing.T) {
	var wg sync.WaitGroup
	for i := range 20 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range 10 {
				useStackKB(16 * (i%4 + 1))
				runtime.Gosched()
			}
		}()
	}
	for range 10 {
		runtime.GC()
		runtime.Gosched()
	}
	wg.Wait()
}

// TestWasmTraceGoEnd checks that goroutines that exit by returning are traced
// as ending: they exit through runtime.goexit and goexit1, as on other
// architectures, so the trace stays valid.
func TestWasmTraceGoEnd(t *testing.T) {
	var buf bytes.Buffer
	if err := trace.Start(&buf); err != nil {
		t.Fatal(err)
	}
	const n = 10
	base := runtime.NumGoroutine()
	done := make(chan bool)
	for range n {
		go func() { done <- true }()
	}
	for range n {
		<-done
	}
	waitGoroutines(t, base)
	trace.Stop()

	r, err := itrace.NewReader(&buf)
	if err != nil {
		t.Fatal(err)
	}
	ended := 0
	for {
		ev, err := r.ReadEvent()
		if err == io.EOF {
			break
		}
		if err != nil {
			t.Fatalf("invalid trace: %v", err)
		}
		if ev.Kind() != itrace.EventStateTransition {
			continue
		}
		st := ev.StateTransition()
		if st.Resource.Kind != itrace.ResourceGoroutine {
			continue
		}
		if from, to := st.Goroutine(); from != itrace.GoNotExist && to == itrace.GoNotExist {
			ended++
		}
	}
	if ended < n {
		t.Errorf("%d goroutines traced as ending, want at least %d", ended, n)
	}
}

// TestWasmContPool checks that starting goroutines reuse pooled
// continuations and slots from dead goroutines instead of creating new
// ones, both when many goroutines are queued before running (as in
// internal/sync.TestConcurrentCache) and across concurrent bursts.
func TestWasmContPool(t *testing.T) {
	base := runtime.NumGoroutine()

	// Many goroutines started at once, which run one after another.
	created, slots := runtime.WasmContCreated(), runtime.WasmContSlots()
	const n = 20000
	var wg sync.WaitGroup
	wg.Add(n)
	for range n {
		go wg.Done()
	}
	wg.Wait()
	waitGoroutines(t, base)
	if d := runtime.WasmContCreated() - created; d > n/100 {
		t.Errorf("%d goroutines created %d continuations, want at most %d", n, d, n/100)
	}
	// Slots are assigned when goroutines first run, not to every g.
	if d := runtime.WasmContSlots() - slots; d > n/100 {
		t.Errorf("%d goroutines added %d table slots, want at most %d", n, d, n/100)
	}

	// Block m goroutines at once, let them exit into the pool, then block
	// m more to check reuse.
	const m = 500
	release := make(chan struct{})
	blockedSlots(m, release)
	close(release)
	waitGoroutines(t, base)
	if p := runtime.WasmContPooled(); p < m*9/10 {
		t.Errorf("%d continuations in the pool after %d goroutines exited, want at least %d", p, m, m*9/10)
	}
	created = runtime.WasmContCreated()
	release = make(chan struct{})
	blockedSlots(m, release)
	close(release)
	waitGoroutines(t, base)
	if d := runtime.WasmContCreated() - created; d > m/10 {
		t.Errorf("%d goroutines created %d continuations with a populated pool, want at most %d", m, d, m/10)
	}

	// The pooled continuations work across stack growth, panics,
	// runtime.Goexit and garbage collections, which free the Go stacks of
	// dead g's but not their continuations.
	runtime.GC()
	done := make(chan bool)
	for range 100 {
		go func() {
			useStackKB(16)
			done <- true
		}()
		<-done
	}
	TestWasmContReuseAfterExitAndPanic(t)
}
