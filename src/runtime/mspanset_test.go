// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package runtime_test

import (
	"fmt"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"unsafe"
)

func TestSpanSetPopN(t *testing.T) {
	// Enough entries to span a few blocks, ending mid-block.
	const total = 3*runtime.SpanSetBlockEntries + 100
	backing := make([]uint64, total)
	base := uintptr(unsafe.Pointer(&backing[0]))
	index := func(p unsafe.Pointer) int {
		return int((uintptr(p) - base) / unsafe.Sizeof(backing[0]))
	}

	for _, batch := range []int{1, 2, 7, 32, 64} {
		t.Run(fmt.Sprintf("batch=%d", batch), func(t *testing.T) {
			s := runtime.NewSpanSet()
			defer s.Reset()
			for i := range backing {
				s.Push(unsafe.Pointer(&backing[i]))
			}
			buf := make([]unsafe.Pointer, batch)
			next := 0
			for {
				n := s.PopN(buf)
				if n == 0 {
					break
				}
				if n > batch {
					t.Fatalf("PopN returned %d spans for a buffer of %d", n, batch)
				}
				// Spans come out in the order they went in.
				for _, p := range buf[:n] {
					if got := index(p); got != next {
						t.Fatalf("popped entry %d, want %d", got, next)
					}
					next++
				}
			}
			if next != total {
				t.Fatalf("popped %d entries, want %d", next, total)
			}
			if p := s.Pop(); p != nil {
				t.Fatalf("Pop from an empty set returned entry %d", index(p))
			}
		})
	}

	t.Run("concurrent", func(t *testing.T) {
		const pushers, poppers = 4, 8
		s := runtime.NewSpanSet()
		defer s.Reset()

		var seen [total]atomic.Int32
		var popped atomic.Int64
		var wg sync.WaitGroup
		for i := range pushers {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for j := i; j < total; j += pushers {
					s.Push(unsafe.Pointer(&backing[j]))
				}
			}()
		}
		for i := range poppers {
			wg.Add(1)
			go func() {
				defer wg.Done()
				// Mix single pops with batches of different sizes.
				buf := make([]unsafe.Pointer, 1+i*5)
				for popped.Load() < total {
					var n int
					if i == 0 {
						if buf[0] = s.Pop(); buf[0] != nil {
							n = 1
						}
					} else {
						n = s.PopN(buf)
					}
					if n == 0 {
						runtime.Gosched()
						continue
					}
					for _, p := range buf[:n] {
						seen[index(p)].Add(1)
					}
					popped.Add(int64(n))
				}
			}()
		}
		wg.Wait()
		for i := range seen {
			if n := seen[i].Load(); n != 1 {
				t.Errorf("entry %d popped %d times, want 1", i, n)
			}
		}
	})
	runtime.KeepAlive(backing)
}
