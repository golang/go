// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ssa

import (
	"cmd/compile/internal/types"
	"cmd/internal/src"
	"testing"
)

func TestLogosRefineSmallCSEZeroAllocs(t *testing.T) {
	c := testConfig(t)
	typ := c.config.Types.Int64
	f := c.Fun("entry", Bloc("entry",
		Valu("mem", OpInitMem, types.TypeMem, 0, nil),
		Exit("mem"))).f
	b := f.Entry
	one := b.NewValue0I(src.NoXPos, OpConst64, typ, 1)
	x0 := b.NewValue0I(src.NoXPos, OpConst64, typ, 2)
	z0 := b.NewValue0I(src.NoXPos, OpConst64, typ, 3)

	x, y, z := x0, x0, z0
	adds := make([]*Value, 0, 24)
	for range 8 {
		x = b.NewValue2(src.NoXPos, OpAdd64, typ, x, one)
		y = b.NewValue2(src.NoXPos, OpAdd64, typ, one, y)
		z = b.NewValue2(src.NoXPos, OpAdd64, typ, z, one)
		adds = append(adds, x, y, z)
	}
	CheckFunc(f)

	valueEqClass := make([]ID, f.NumValues())
	memTable := make([]int32, f.NumValues())
	classBuf := make([]*Value, len(adds))
	partBuf := make([]eqclass, 1, 16)

	allocs := testing.AllocsPerRun(100, func() {
		for _, blk := range f.Blocks {
			for _, v := range blk.Values {
				valueEqClass[v.ID] = -v.ID
			}
		}
		clear(memTable)
		copy(classBuf, adds)
		for _, v := range classBuf {
			valueEqClass[v.ID] = 1
		}
		part := partBuf[:1]
		part[0] = classBuf
		refined, _, ok := logosRefineSmallCSE(part, valueEqClass, memTable, 2)
		if !ok || len(refined) == 0 {
			t.Fatal("expected small CSE fast path to refine partition")
		}
	})
	if allocs != 0 {
		t.Fatalf("logosRefineSmallCSE allocated %.2f times per run; want 0", allocs)
	}
}

func TestLogosRefineSmallCSEWideKeysReuseSortBuffers(t *testing.T) {
	c := testConfig(t)
	typ := c.config.Types.Int64
	f := c.Fun("entry",
		Bloc("entry",
			Valu("mem", OpInitMem, types.TypeMem, 0, nil),
			Goto("join")),
		Bloc("join",
			Exit("mem"))).f

	entry := f.Entry
	join := f.Blocks[1]
	for range 9 {
		b := f.NewBlock(BlockPlain)
		b.AddEdgeTo(join)
	}
	arg := entry.NewValue0I(src.NoXPos, OpConst64, typ, 10)
	other := entry.NewValue0I(src.NoXPos, OpConst64, typ, 20)
	args := make([]*Value, len(join.Preds))
	for i := range args {
		args[i] = arg
	}
	phis := make([]*Value, 32)
	for i := range phis {
		phis[i] = join.NewValue0(src.NoXPos, OpPhi, typ)
		phis[i].AddArgs(args...)
	}

	valueEqClass := make([]ID, f.NumValues())
	classBuf := make([]*Value, len(phis))
	partBuf := make([]eqclass, 1, 2)
	wantClasses := 1
	refine := func() {
		for i := range valueEqClass {
			valueEqClass[i] = -ID(i)
		}
		copy(classBuf, phis)
		for _, v := range classBuf {
			valueEqClass[v.ID] = 1
		}
		part := partBuf[:1]
		part[0] = classBuf
		refined, _, ok := logosRefineSmallCSE(part, valueEqClass, nil, 2)
		if !ok || len(refined) != wantClasses {
			t.Fatalf("refined %d classes, want %d", len(refined), wantClasses)
		}
		for _, e := range refined {
			if len(e) != len(phis)/wantClasses {
				t.Fatalf("got class of size %d, want %d", len(e), len(phis)/wantClasses)
			}
		}
	}
	if allocs := testing.AllocsPerRun(20, refine); allocs > 2 {
		t.Fatalf("ordered wide keys allocated %.2f times, want at most 2", allocs)
	}

	// Force an inversion beyond the stack buffer. The sort and the second
	// scan must reuse both grown keys.
	for i := 1; i < len(phis); i += 2 {
		phis[i].SetArg(len(args)-1, other)
	}
	wantClasses = 2
	if allocs := testing.AllocsPerRun(20, refine); allocs > 2 {
		t.Fatalf("unordered wide keys allocated %.2f times, want at most 2", allocs)
	}
}

func TestLogosRefineSmallCSEThresholdsAndWidePhi(t *testing.T) {
	c := testConfig(t)
	typ := c.config.Types.Int64
	f := c.Fun("entry",
		Bloc("entry",
			Valu("mem", OpInitMem, types.TypeMem, 0, nil),
			Goto("join")),
		Bloc("join",
			Exit("mem"))).f

	entry := f.Entry
	join := f.Blocks[1]
	// Add 9 extra predecessors so OpPhi values have 10 arguments (> 8-slot stack buffer).
	for range 9 {
		b := f.NewBlock(BlockPlain)
		b.AddEdgeTo(join)
	}
	c1 := entry.NewValue0I(src.NoXPos, OpConst64, typ, 10)
	c2 := entry.NewValue0I(src.NoXPos, OpConst64, typ, 20)

	sameArgs := make([]*Value, len(join.Preds))
	diffArgs := make([]*Value, len(join.Preds))
	for i := range join.Preds {
		sameArgs[i] = c1
		diffArgs[i] = c1
	}
	diffArgs[len(diffArgs)-1] = c2

	phiA := join.NewValue0(src.NoXPos, OpPhi, typ)
	phiA.AddArgs(sameArgs...)
	phiB := join.NewValue0(src.NoXPos, OpPhi, typ)
	phiB.AddArgs(sameArgs...)
	phiC := join.NewValue0(src.NoXPos, OpPhi, typ)
	phiC.AddArgs(diffArgs...)

	sumSame := join.NewValue2(src.NoXPos, OpSub64, typ, phiA, phiB)
	sumDiff := join.NewValue2(src.NoXPos, OpSub64, typ, phiA, phiC)
	cse(f)
	if sumSame.Args[0] != sumSame.Args[1] {
		t.Fatalf("expected 10-arg identical phis to CSE, got %s", sumSame.LongString())
	}
	if sumDiff.Args[0] == sumDiff.Args[1] {
		t.Fatalf("expected 10-arg distinct phis (differing at arg 9) to stay separate, got %s", sumDiff.LongString())
	}

	// Verify exact maxClass (32) and maxVals (64) threshold boundaries.
	vals := make([]*Value, 33)
	for i := range vals {
		vals[i] = c1
	}
	eq := make([]ID, f.NumValues())
	eq[c1.ID] = 1
	if _, _, ok := logosRefineSmallCSE([]eqclass{vals[:32], vals[:32]}, eq, nil, 2); !ok {
		t.Fatal("rejected partition at exact logosCSESmallMaxClass/MaxVals limit")
	}
	if _, _, overClass := logosRefineSmallCSE([]eqclass{vals[:33]}, eq, nil, 2); overClass {
		t.Fatal("accepted class larger than logosCSESmallMaxClass")
	}
	if _, _, overVals := logosRefineSmallCSE([]eqclass{vals[:32], vals[:32], vals[:1]}, eq, nil, 2); overVals {
		t.Fatal("accepted total values larger than logosCSESmallMaxVals")
	}
}

// The last boundary needs a slot of its own when every member splits off.
func TestLogosRefineSmallCSEAllSingletons(t *testing.T) {
	c := testConfig(t)
	typ := c.config.Types.Int64
	f := c.Fun("entry", Bloc("entry",
		Valu("mem", OpInitMem, types.TypeMem, 0, nil),
		Exit("mem"))).f
	var values [logosCSESmallMaxClass]*Value
	for i := range values {
		arg := f.Entry.NewValue0I(src.NoXPos, OpConst64, typ, int64(i))
		values[i] = f.Entry.NewValue1(src.NoXPos, OpNeg64, typ, arg)
	}
	CheckFunc(f)

	classes := make([]ID, f.NumValues())
	var e [len(values)]*Value
	allocs := testing.AllocsPerRun(100, func() {
		for _, v := range values {
			classes[v.Args[0].ID] = -v.Args[0].ID
			classes[v.ID] = 1
		}
		// Reverse class numbers force the sort before all values split.
		e = values
		part, next, ok := logosRefineSmallCSE([]eqclass{e[:]}, classes, nil, 2)
		if !ok || next != 2 || len(part) != 1 || part[0] != nil {
			t.Fatal("expected one dissolved class and no new classes")
		}
	})
	for _, v := range values {
		if classes[v.ID] != -v.ID {
			t.Fatalf("value %v has class %d, want %d", v, classes[v.ID], -v.ID)
		}
	}
	if allocs != 0 {
		t.Fatalf("refining a maximal class of distinct values allocated %.2f times, want 0", allocs)
	}
}
