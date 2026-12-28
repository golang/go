// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package lint

import (
	"internal/testenv"
	"sync"
	"testing"
)

func TestPackageIndexAndMemoization(t *testing.T) {
	testenv.MustHaveGoBuild(t)

	src := `package p

import (
	"fmt"
	_ "unsafe"
)

//go:linkname localFn runtime.nanotime
func localFn() int64

//logos:sizeof T
const sz = 8

type T struct {
	x int64
}

func greet(s string) string {
	return fmt.Sprintf("%s", s)
}
`
	in := check(t, KindGo, "p_unsafe.go", src)
	_ = Run(in)

	c := in.cache.Load()
	if c == nil {
		t.Fatal("expected Input.cache to be populated during Run")
	}
	if c.pkgDirs == nil {
		t.Fatal("expected pkgDirs to be memoized during Run")
	}
	if c.locks == nil {
		t.Fatal("expected locks to be memoized across lock rules during Run")
	}
	if c.idx == nil {
		t.Fatal("expected idx to be memoized during Run")
	}
	firstLocks := c.locks
	firstDirs := c.pkgDirs
	firstIdx := c.idx

	if !firstIdx.hasSyntaxImport("unsafe") {
		t.Fatal("expected syntax import of unsafe")
	}
	if !firstIdx.hasDirectImport("fmt") || !firstIdx.hasImportInGraph("fmt") {
		t.Fatal("expected fmt in direct and transitive import sets")
	}
	if firstIdx.hasDirectImport("sync/atomic") {
		t.Fatal("unexpected sync/atomic in direct imports")
	}
	if len(firstIdx.filesWithLinkname) != 1 {
		t.Fatalf("filesWithLinkname = %d, want 1", len(firstIdx.filesWithLinkname))
	}

	for _, wantTrue := range []string{
		"pedantic::unsafe_outside_unsafe_file",
		"correctness::arena_pointer_escape",
		"correctness::linkname_mismatch",
		"slop::printf_format",
	} {
		if !firstIdx.mayMatch(wantTrue) {
			t.Errorf("mayMatch(%q) = false, want true", wantTrue)
		}
	}
	for _, wantFalse := range []string{
		"portability::atomic_plain_int64",
		"concurrency::reentrant_withlock_deadlock",
		"correctness::withlock_leak",
	} {
		if firstIdx.mayMatch(wantFalse) {
			t.Errorf("mayMatch(%q) = true, want false", wantFalse)
		}
	}

	if got := scanDirectives(in); got != firstDirs {
		t.Fatal("expected scanDirectives after Run to reuse memoized directives")
	}
	p2 := &Pass{Pkg: in.Pkg, Info: in.Info, Files: in.Files, Kind: in.Kind, in: in}
	if got := cachedLocks(p2); got != firstLocks {
		t.Fatal("expected cachedLocks on sibling Pass to reuse memoized locks")
	}

	_ = Run(in)
	c2 := in.cache.Load()
	if c2 == nil || c2 == c || c2.locks == firstLocks || c2.pkgDirs == firstDirs || c2.idx == firstIdx {
		t.Fatal("expected second Run(in) to refresh per-run memoized caches")
	}
}

func TestConcurrentInputMemoization(t *testing.T) {
	testenv.MustHaveGoBuild(t)

	src := `package p

import "sync"

type counter struct {
	mu sync.Mutex

	//logos:guardedby mu
	n int
}

//logos:requires c.mu
func (c *counter) inc() {
	c.n++
}
`
	in := check(t, KindGo, "conc.go", src)

	const workers = 16
	dirsOut := make([]*packageDirectives, workers)
	idxOut := make([]*packageIndex, workers)
	locksOut := make([]*lockAudit, workers)

	start := make(chan struct{})
	var wg sync.WaitGroup
	wg.Add(workers)
	for i := range workers {
		go func(slot int) {
			defer wg.Done()
			<-start
			dirsOut[slot] = scanDirectives(in)
			idxOut[slot] = in.index()
			_ = LockFacts(in)
			p := &Pass{Pkg: in.Pkg, Info: in.Info, Files: in.Files, Kind: in.Kind, Policy: in.Policy, in: in}
			locksOut[slot] = cachedLocks(p)
		}(i)
	}
	close(start)
	wg.Wait()

	for i := 1; i < workers; i++ {
		if dirsOut[i] == nil || dirsOut[i] != dirsOut[0] {
			t.Fatalf("worker %d observed distinct packageDirectives pointer", i)
		}
		if idxOut[i] == nil || idxOut[i] != idxOut[0] {
			t.Fatalf("worker %d observed distinct packageIndex pointer", i)
		}
		if locksOut[i] == nil || locksOut[i] != locksOut[0] {
			t.Fatalf("worker %d observed distinct lockAudit pointer", i)
		}
	}
}

func TestPackageIndexLeafAndNilFallback(t *testing.T) {
	testenv.MustHaveGoBuild(t)

	leaf := check(t, KindGo, "leaf.go", "package p\n\nfunc add(a, b int) int { return a + b }\n")
	idx := leaf.index()
	for _, ruleID := range []string{
		"portability::atomic_plain_int64",
		"perf::time_after_in_loop",
		"perf::static_reflect",
		"pedantic::unsafe_outside_unsafe_file",
		"correctness::arena_pointer_escape",
		"correctness::linkname_mismatch",
		"slop::printf_format",
		"concurrency::reentrant_withlock_deadlock",
		"correctness::withlock_leak",
	} {
		if idx.mayMatch(ruleID) {
			t.Errorf("leaf package mayMatch(%q) = true, want false", ruleID)
		}
	}

	nilIn := &Input{}
	nilIdx := nilIn.index()
	if !nilIdx.hasDirectImport("time") || !nilIdx.hasImportInGraph("fmt") || !nilIdx.hasImportedLockFacts {
		t.Fatal("expected nil-Pkg fallback to stay conservative")
	}
}
