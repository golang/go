// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ssa

import (
	"cmd/compile/internal/base"
	"cmd/compile/internal/types"
	"fmt"
	"testing"
)

func logosLICMMode(tb testing.TB, opt int) {
	tb.Helper()
	old := base.Debug.LogosOpt
	base.Debug.LogosOpt = opt
	tb.Cleanup(func() { base.Debug.LogosOpt = old })
}

// TestLogosLICMNestedPreheaderAndTopologicalOrder verifies that when an inner
// loop synthesizes a new preheader block inside an outer loop (because the
// outer header branches directly to the inner header via BlockIf), values
// hoisted into that synthesized preheader are subsequently scanned and hoisted
// out of the outer loop as well, and are emitted in operand-first topological
// order even when listed in reverse order inside the inner loop body.
func TestLogosLICMNestedPreheaderAndTopologicalOrder(t *testing.T) {
	logosLICMMode(t, 1)
	c := testConfig(t)
	i64 := c.config.Types.Int64

	fn := c.Fun("entry",
		Bloc("entry",
			Valu("mem", OpInitMem, types.TypeMem, 0, nil),
			Valu("sp", OpSP, c.config.Types.Uintptr, 0, nil),
			Valu("a", OpConst64, i64, 14, nil),
			Valu("sink", OpArg, i64.PtrTo(), 0, nil),
			Valu("nilptr", OpConstNil, c.config.Types.BytePtr, 0, nil),
			Goto("outer")),
		Bloc("outer",
			Valu("oload", OpLoad, c.config.Types.BytePtr, 0, nil, "sp", "mem"),
			Valu("ocond", OpNeqPtr, c.config.Types.Bool, 0, nil, "oload", "nilptr"),
			If("ocond", "inner", "exit")),
		Bloc("inner",
			Valu("v1", OpAMD64MOVQconst, i64, 26, nil),
			Valu("v2", OpAMD64ADDQ, i64, 0, nil, "v1", "a"),
			Valu("v3", OpAMD64ADDQ, i64, 0, nil, "v2", "a"),
			Valu("iload", OpLoad, c.config.Types.BytePtr, 0, nil, "sp", "mem"),
			Valu("icond", OpNeqPtr, c.config.Types.Bool, 0, nil, "iload", "nilptr"),
			If("icond", "inner", "outer_latch")),
		Bloc("outer_latch",
			Valu("st", OpStore, types.TypeMem, 0, i64, "sink", "v3", "mem"),
			Valu("lload", OpLoad, c.config.Types.BytePtr, 0, nil, "sp", "st"),
			Valu("lcond", OpNeqPtr, c.config.Types.Bool, 0, nil, "lload", "nilptr"),
			If("lcond", "outer", "exit_after")),
		Bloc("exit_after",
			Exit("st")),
		Bloc("exit",
			Exit("mem")),
	)

	// Explicitly place v3, v2, v1 in reverse dependency order inside inner.Values
	// (valid pre-schedule SSA) to exercise operand-first topological emission.
	inner := fn.blocks["inner"]
	v1, v2, v3 := fn.values["v1"], fn.values["v2"], fn.values["v3"]
	inner.Values[0], inner.Values[1], inner.Values[2] = v3, v2, v1

	CheckFunc(fn.f)
	if !logosLICM(fn.f) {
		t.Fatal("expected logosLICM to handle nested reducible loop")
	}
	CheckFunc(fn.f)

	entry := fn.blocks["entry"]
	if v1.Block != entry || v2.Block != entry || v3.Block != entry {
		t.Fatalf("expected v1, v2, v3 to hoist across synthesized inner preheader to entry; got blocks (%v, %v, %v)", v1.Block, v2.Block, v3.Block)
	}

	idxOf := func(target *Value) int {
		for i, v := range entry.Values {
			if v == target {
				return i
			}
		}
		return -1
	}
	i1, i2, i3 := idxOf(v1), idxOf(v2), idxOf(v3)
	if !(i1 >= 0 && i1 < i2 && i2 < i3) {
		t.Fatalf("expected operand-first order v1 < v2 < v3 in entry.Values; got indices (%d, %d, %d)", i1, i2, i3)
	}
}

func buildLogosLICMBenchFunc(c *Conf) *Func {
	i64 := c.config.Types.Int64
	const plainBlocks = 384
	const numLoops = 32

	blocks := make([]bloc, 0, 1+plainBlocks+numLoops*2+1)
	blocks = append(blocks, Bloc("entry",
		Valu("mem", OpInitMem, types.TypeMem, 0, nil),
		Valu("sp", OpSP, c.config.Types.Uintptr, 0, nil),
		Valu("a", OpConst64, i64, 7, nil),
		Valu("nilptr", OpConstNil, c.config.Types.BytePtr, 0, nil),
		Goto("p0"),
	))
	for i := range plainBlocks {
		next := fmt.Sprintf("p%d", i+1)
		if i == plainBlocks-1 {
			next = "loop0"
		}
		blocks = append(blocks, Bloc(fmt.Sprintf("p%d", i),
			Valu(fmt.Sprintf("pv%d", i), OpAMD64ADDQ, i64, 0, nil, "a", "a"),
			Goto(next),
		))
	}
	lastVal := "a"
	for li := range numLoops {
		hdr := fmt.Sprintf("loop%d", li)
		latch := fmt.Sprintf("latch%d", li)
		next := fmt.Sprintf("loop%d", li+1)
		if li == numLoops-1 {
			next = "exit"
		}
		c0 := fmt.Sprintf("l%d_c0", li)
		u1 := fmt.Sprintf("l%d_u1", li)
		u2 := fmt.Sprintf("l%d_u2", li)
		u3 := fmt.Sprintf("l%d_u3", li)
		ld := fmt.Sprintf("l%d_ld", li)
		cd := fmt.Sprintf("l%d_cd", li)
		blocks = append(blocks,
			Bloc(hdr,
				Valu(c0, OpAMD64MOVQconst, i64, int64(li+1), nil),
				Valu(u1, OpAMD64ADDQ, i64, 0, nil, c0, "a"),
				Valu(u2, OpAMD64ADDQ, i64, 0, nil, u1, "a"),
				Valu(u3, OpAMD64ADDQ, i64, 0, nil, u2, "a"),
				Goto(latch),
			),
			Bloc(latch,
				Valu(ld, OpLoad, c.config.Types.BytePtr, 0, nil, "sp", "mem"),
				Valu(cd, OpNeqPtr, c.config.Types.Bool, 0, nil, ld, "nilptr"),
				If(cd, hdr, next),
			),
		)
		lastVal = u3
	}
	blocks = append(blocks, Bloc("exit",
		Valu("sink", OpArg, i64.PtrTo(), 0, nil),
		Valu("st", OpStore, types.TypeMem, 0, i64, "sink", lastVal, "mem"),
		Exit("st"),
	))
	fn := c.Fun("entry", blocks...)
	// Reverse intra-block value order in each loop header so fixed-point takes 4 passes per loop.
	for li := range numLoops {
		hb := fn.blocks[fmt.Sprintf("loop%d", li)]
		hb.Values[0], hb.Values[1], hb.Values[2], hb.Values[3] = hb.Values[3], hb.Values[2], hb.Values[1], hb.Values[0]
	}
	return fn.f
}

func BenchmarkLogosLICMMultiLoopLargeFunc(b *testing.B) {
	logosLICMMode(b, 1)
	c := testConfig(b)
	const batchSize = 16
	batch := make([]*Func, batchSize)

	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; {
		b.StopTimer()
		n := min(batchSize, b.N-i)
		for j := range n {
			batch[j] = buildLogosLICMBenchFunc(c)
		}
		b.StartTimer()
		for j := range n {
			if !logosLICM(batch[j]) {
				b.Fatal("logosLICM returned false")
			}
		}
		i += n
	}
}
