// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build wasm.stackswitch

package runtime_test

import (
	"bytes"
	itrace "internal/trace"
	"io"
	"iter"
	"runtime"
	"runtime/trace"
	"sync"
	"testing"
	"time"
)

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
