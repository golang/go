// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"fmt"
	"os"
)

const (
	goodVal = 0x12345678
	badVal  = 0xdeadbeef
)

type holder struct {
	buf  []uint64
	buf2 []uint64
}

var (
	global holder
	sink   uint64
)

// storeStackSlice initializes a local array with goodVal and assigns a slice
// of it into global.buf via a multi-value assignment whose RHS retargets b
// from &local to &global. Because that slice outlives the call in global.buf,
// backing is supposed to escape to the heap.
//
// In the unfixed compiler, escape.assignList treats "b.buf = b.buf[:]" as a
// no-op self-assignment (isSelfAssign returns true) and drops its escape flow,
// ignoring that retarget() modifies the captured variable b within the same
// multi-assignment. As a result, backing remains stack-allocated and
// global.buf is left pointing into storeStackSlice's dead stack frame.
//
//go:noinline
func storeStackSlice() {
	var backing [32]uint64
	for i := range backing {
		backing[i] = goodVal
	}
	local := holder{buf: backing[:]}
	b := &local
	retarget := func() int {
		b = &global
		return 0
	}
	var dummy int
	b.buf, dummy = b.buf[:], retarget()
	_ = dummy
}

// storeStackSliceNewExpr hides the retargeting call inside new(retarget())'s
// Init list (OADDR with Init), ensuring mayAffectMemory checks Node.Init.
//
//go:noinline
func storeStackSliceNewExpr() {
	var backing [32]uint64
	for i := range backing {
		backing[i] = goodVal
	}
	local := holder{buf: backing[:]}
	b := &local
	retarget := func() int {
		b = &global
		return 0
	}
	var dummy int
	b.buf, dummy = b.buf[:], *new(retarget())
	_ = dummy
}

// storeStackSliceMinMulti hides the retargeting call in the Init list of
// min(retarget2())'s first argument (multiExpr lowers N:1 calls to an ONAME
// with Init: [t0, t1 = retarget2()]), ensuring mayAffectMemory checks Node.Init
// on ONAME/OCONV operands too.
//
//go:noinline
func storeStackSliceMinMulti() {
	var backing [32]uint64
	for i := range backing {
		backing[i] = goodVal
	}
	local := holder{buf: backing[:]}
	b := &local
	retarget2 := func() (int, int) {
		b = &global
		return 0, 1
	}
	var dummy int
	b.buf, dummy = b.buf[:], min(retarget2())
	_ = dummy
}

// storeStackSliceSecondBound retargets b from inside a second self-assignment's
// slice bound after b.buf[:] has already been copied into a temporary.
//
//go:noinline
func storeStackSliceSecondBound() {
	var backing [32]uint64
	for i := range backing {
		backing[i] = goodVal
	}
	local := holder{buf: backing[:], buf2: backing[:]}
	b := &local
	retarget := func() int {
		b = &global
		return 0
	}
	b.buf, b.buf2 = b.buf[:], b.buf2[:retarget()]
}

// storeStackSliceMapLHS retargets m["a"] from another LHS index expression,
// which under -race evaluates m["a"] on LHS before the call and on RHS after.
//
//go:noinline
func storeStackSliceMapLHS() {
	var backing [32]uint64
	for i := range backing {
		backing[i] = goodVal
	}
	local := holder{buf2: backing[:]}
	m := map[string]*holder{"a": &global}
	var arr [2]int
	retarget := func() int {
		m["a"] = &local
		return 0
	}
	m["a"].buf, arr[retarget()] = m["a"].buf2, 0
	_ = arr
}

// safeBaseReassignDirect and safeBaseReassignClosure verify that side-effect-free
// multi-assignments that also reassign the base (directly or via pointer alias)
// preserve Go's two-phase evaluation order and never store stack pointers into global.
//
//go:noinline
func safeBaseReassignDirect() {
	var backing [32]uint64
	for i := range backing {
		backing[i] = goodVal
	}
	local := holder{buf: backing[:]}
	b := &local
	g := &global
	b, b.buf = g, b.buf[:]
	_ = b
}

//go:noinline
func safeBaseReassignClosure() {
	var backing [32]uint64
	for i := range backing {
		backing[i] = goodVal
	}
	local := holder{buf: backing[:]}
	b := &local
	p := &b
	g := &global
	fn := func() {
		*p, b.buf = g, b.buf[:]
	}
	fn()
	_ = b
}

// clobberStack allocates a fresh stack frame filled with badVal (reading
// frame[0] into sink so the writes are not dead-store-eliminated) and checks
// whether any element of global.buf now holds badVal. When backing properly
// escapes to the heap (or global.buf remains empty), frame and global.buf are
// disjoint and clobberStack returns false.
//
// In the unfixed compiler, this frame reuses the stack space vacated by
// storeStackSlice, overwriting the dangling slice in global.buf with badVal
// and returning (badVal, true).
//
//go:noinline
func clobberStack() (uint64, bool) {
	var frame [128]uint64
	for i := range frame {
		frame[i] = badVal
	}
	sink ^= frame[0]
	for _, v := range global.buf {
		if v == badVal {
			return v, true
		}
	}
	if len(global.buf) == 0 {
		return 0, false
	}
	return global.buf[0], false
}

func check(name string, fn func(), wantLen int) {
	global = holder{}
	fn()
	if got, overlapped := clobberStack(); overlapped {
		fmt.Printf("%s: global.buf overlapped subsequent stack frame: got %#x, want %#x\n", name, got, uint64(goodVal))
		os.Exit(1)
	}
	if wantLen >= 0 && len(global.buf) != wantLen {
		fmt.Printf("%s: len(global.buf) = %d, want %d\n", name, len(global.buf), wantLen)
		os.Exit(1)
	}
}

func main() {
	check("storeStackSlice", storeStackSlice, 32)
	check("storeStackSliceNewExpr", storeStackSliceNewExpr, 32)
	check("storeStackSliceMinMulti", storeStackSliceMinMulti, 32)
	check("storeStackSliceSecondBound", storeStackSliceSecondBound, 32)
	// Map evaluation relative to retarget() is unspecified (0 normally, 32 under -race);
	// either way, global.buf must never overlap a dead stack frame.
	check("storeStackSliceMapLHS", storeStackSliceMapLHS, -1)
	check("safeBaseReassignDirect", safeBaseReassignDirect, 0)
	check("safeBaseReassignClosure", safeBaseReassignClosure, 0)
}
