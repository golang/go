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
