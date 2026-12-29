// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ssa

import (
	"cmd/compile/internal/base"
	"cmd/compile/internal/types"
	"fmt"
	"math"
	"testing"
)

func logosCorrelatedMode(tb testing.TB, enabled int) {
	tb.Helper()
	old := base.Debug.LogosOpt
	base.Debug.LogosOpt = enabled
	tb.Cleanup(func() { base.Debug.LogosOpt = old })
}

func logosCorrelatedDiamond(t *testing.T, op, constOp Op, argType, resultType *types.Type, xs, ys [2]int64, constantRight bool) fun {
	t.Helper()
	c := testConfig(t)
	right := "y"
	if constantRight {
		right = "y0"
	}
	return c.Fun("entry",
		Bloc("entry",
			Valu("mem", OpInitMem, types.TypeMem, 0, nil),
			Valu("condition", OpArg, c.config.Types.Bool, 0, nil),
			Valu("address", OpArg, resultType.PtrTo(), 0, nil),
			Valu("x0", constOp, argType, xs[0], nil),
			Valu("x1", constOp, argType, xs[1], nil),
			Valu("y0", constOp, argType, ys[0], nil),
			Valu("y1", constOp, argType, ys[1], nil),
			If("condition", "left", "right")),
		Bloc("left", Goto("join")),
		Bloc("right", Goto("join")),
		Bloc("join",
			Valu("x", OpPhi, argType, 0, nil, "x0", "x1"),
			Valu("y", OpPhi, argType, 0, nil, "y0", "y1"),
			Valu("result", op, resultType, 0, nil, "x", right),
			Valu("store", OpStore, types.TypeMem, 0, resultType, "address", "result", "mem"),
			Exit("store")))
}

func TestLogosCorrelatedConstants(t *testing.T) {
	logosCorrelatedMode(t, 1)
	c := testConfig(t)
	tests := []struct {
		name                string
		op, constOp         Op
		argType, resultType *types.Type
		xs, ys              [2]int64
		constantRight       bool
		want                int64
	}{
		{"add64", OpAdd64, OpConst64, c.config.Types.Int64, c.config.Types.Int64, [2]int64{1, 2}, [2]int64{3, 2}, false, 4},
		{"add8_wrap", OpAdd8, OpConst8, c.config.Types.Int8, c.config.Types.Int8, [2]int64{127, 126}, [2]int64{1, 2}, false, -128},
		{"add16_wrap", OpAdd16, OpConst16, c.config.Types.Int16, c.config.Types.Int16, [2]int64{32767, 32766}, [2]int64{1, 2}, false, -32768},
		{"add32_wrap", OpAdd32, OpConst32, c.config.Types.Int32, c.config.Types.Int32, [2]int64{1<<31 - 1, 1<<31 - 2}, [2]int64{1, 2}, false, -1 << 31},
		{"add64_wrap", OpAdd64, OpConst64, c.config.Types.Int64, c.config.Types.Int64, [2]int64{1<<63 - 1, 1<<63 - 2}, [2]int64{1, 2}, false, -1 << 63},
		{"sub64", OpSub64, OpConst64, c.config.Types.Int64, c.config.Types.Int64, [2]int64{1, 2}, [2]int64{4, 5}, false, -3},
		{"sub8_wrap", OpSub8, OpConst8, c.config.Types.Int8, c.config.Types.Int8, [2]int64{-128, -127}, [2]int64{1, 2}, false, 127},
		{"mul64", OpMul64, OpConst64, c.config.Types.Int64, c.config.Types.Int64, [2]int64{2, 3}, [2]int64{6, 4}, false, 12},
		{"mul8_wrap", OpMul8, OpConst8, c.config.Types.Int8, c.config.Types.Int8, [2]int64{64, -128}, [2]int64{4, 2}, false, 0},
		{"and_constant", OpAnd64, OpConst64, c.config.Types.Int64, c.config.Types.Int64, [2]int64{0x17, 0x27}, [2]int64{15, 15}, true, 7},
		{"or", OpOr64, OpConst64, c.config.Types.Int64, c.config.Types.Int64, [2]int64{0x10, 0x11}, [2]int64{3, 2}, false, 0x13},
		{"xor", OpXor64, OpConst64, c.config.Types.Int64, c.config.Types.Int64, [2]int64{1, 6}, [2]int64{3, 4}, false, 2},
		{"eq", OpEq64, OpConst64, c.config.Types.Int64, c.config.Types.Bool, [2]int64{1, 2}, [2]int64{2, 1}, false, 0},
		{"neq", OpNeq64, OpConst64, c.config.Types.Int64, c.config.Types.Bool, [2]int64{1, 2}, [2]int64{1, 2}, false, 0},
		{"less_signed", OpLess64, OpConst64, c.config.Types.Int64, c.config.Types.Bool, [2]int64{-1, 0}, [2]int64{0, 1}, false, 1},
		{"less_unsigned", OpLess64U, OpConst64, c.config.Types.UInt64, c.config.Types.Bool, [2]int64{-1, -2}, [2]int64{0, 1}, false, 0},
		{"leq_signed", OpLeq64, OpConst64, c.config.Types.Int64, c.config.Types.Bool, [2]int64{1, 2}, [2]int64{1, 3}, false, 1},
		{"leq_unsigned", OpLeq64U, OpConst64, c.config.Types.UInt64, c.config.Types.Bool, [2]int64{0, 1}, [2]int64{-1, -2}, false, 1},
		{"eq_bool", OpEqB, OpConstBool, c.config.Types.Bool, c.config.Types.Bool, [2]int64{1, 0}, [2]int64{0, 1}, false, 0},
		{"neq_bool", OpNeqB, OpConstBool, c.config.Types.Bool, c.config.Types.Bool, [2]int64{1, 0}, [2]int64{0, 1}, false, 1},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			fn := logosCorrelatedDiamond(t, tc.op, tc.constOp, tc.argType, tc.resultType, tc.xs, tc.ys, tc.constantRight)
			CheckFunc(fn.f)
			logosCorrelatedConstants(fn.f)
			CheckFunc(fn.f)
			v := fn.values["result"]
			if !isConst(v) || v.AuxInt != tc.want {
				t.Fatalf("correlated result = %s; want constant %d", v.LongString(), tc.want)
			}
			if fn.values["store"].Op != OpStore || fn.values["store"].Args[2] != fn.values["mem"] {
				t.Fatal("correlated folding changed the store or its memory order")
			}
		})
	}
}

func TestLogosCorrelatedConstantsConservative(t *testing.T) {
	c := testConfig(t)
	tests := []struct {
		name        string
		op, constOp Op
		typ         *types.Type
		xs, ys      [2]int64
		enabled     int
	}{
		{"different_results", OpAdd64, OpConst64, c.config.Types.Int64, [2]int64{1, 2}, [2]int64{3, 5}, 1},
		{"predecessor_alignment", OpSub64, OpConst64, c.config.Types.Int64, [2]int64{1, 2}, [2]int64{2, 1}, 1},
		{"zero_divisor", OpDiv64, OpConst64, c.config.Types.Int64, [2]int64{1, 2}, [2]int64{0, 0}, 1},
		{"division_excluded", OpDiv64, OpConst64, c.config.Types.Int64, [2]int64{2, 4}, [2]int64{2, 4}, 1},
		{"floating_point_excluded", OpAdd64F, OpConst64F, c.config.Types.Float64,
			[2]int64{int64(math.Float64bits(1)), int64(math.Float64bits(2))},
			[2]int64{int64(math.Float64bits(3)), int64(math.Float64bits(2))}, 1},
		{"disabled", OpAdd64, OpConst64, c.config.Types.Int64, [2]int64{1, 2}, [2]int64{3, 2}, 0},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			logosCorrelatedMode(t, tc.enabled)
			fn := logosCorrelatedDiamond(t, tc.op, tc.constOp, tc.typ, tc.typ, tc.xs, tc.ys, false)
			CheckFunc(fn.f)
			entryValsBefore := len(fn.f.Entry.Values)
			logosCorrelatedConstants(fn.f)
			CheckFunc(fn.f)
			if v := fn.values["result"]; v.Op != tc.op {
				t.Fatalf("unproved result changed: %s", v.LongString())
			}
			if got := len(fn.f.Entry.Values); got != entryValsBefore {
				t.Fatalf("unfolded speculative evaluation polluted Entry.Values: got %d values, want %d", got, entryValsBefore)
			}
		})
	}
}

func TestLogosCorrelatedConstantsNonlocal(t *testing.T) {
	logosCorrelatedMode(t, 1)
	c := testConfig(t)
	i64 := c.config.Types.Int64
	fn := c.Fun("entry",
		Bloc("entry",
			Valu("mem", OpInitMem, types.TypeMem, 0, nil),
			Valu("condition", OpArg, c.config.Types.Bool, 0, nil),
			Valu("other", OpArg, c.config.Types.Bool, 0, nil),
			Valu("address", OpArg, i64.PtrTo(), 0, nil),
			Valu("one", OpConst64, i64, 1, nil),
			Valu("two", OpConst64, i64, 2, nil),
			Valu("three", OpConst64, i64, 3, nil),
			If("condition", "left", "right")),
		Bloc("left", Goto("join")),
		Bloc("right", Goto("join")),
		Bloc("join",
			Valu("x", OpPhi, i64, 0, nil, "one", "two"),
			If("other", "secondleft", "secondright")),
		Bloc("secondleft", Goto("after")),
		Bloc("secondright", Goto("after")),
		Bloc("after",
			Valu("y", OpPhi, i64, 0, nil, "three", "two"),
			Valu("result", OpAdd64, i64, 0, nil, "x", "y"),
			Valu("store", OpStore, types.TypeMem, 0, i64, "address", "result", "mem"),
			Exit("store")))
	CheckFunc(fn.f)
	logosCorrelatedConstants(fn.f)
	CheckFunc(fn.f)
	if v := fn.values["result"]; v.Op != OpAdd64 {
		t.Fatalf("nonlocal phis must stay outside this pass: %s", v.LongString())
	}
}

func TestLogosCorrelatedConstantsLoop(t *testing.T) {
	logosCorrelatedMode(t, 1)
	c := testConfig(t)
	i64 := c.config.Types.Int64
	fn := c.Fun("entry",
		Bloc("entry",
			Valu("mem", OpInitMem, types.TypeMem, 0, nil),
			Valu("condition", OpArg, c.config.Types.Bool, 0, nil),
			Valu("address", OpArg, i64.PtrTo(), 0, nil),
			Valu("one", OpConst64, i64, 1, nil),
			Valu("three", OpConst64, i64, 3, nil),
			Goto("loop")),
		Bloc("loop",
			Valu("x", OpPhi, i64, 0, nil, "one", "nextx"),
			Valu("y", OpPhi, i64, 0, nil, "three", "nexty"),
			Valu("result", OpAdd64, i64, 0, nil, "x", "y"),
			If("condition", "back", "exit")),
		Bloc("back",
			Valu("nextx", OpAdd64, i64, 0, nil, "x", "one"),
			Valu("nexty", OpSub64, i64, 0, nil, "y", "one"),
			Goto("loop")),
		Bloc("exit",
			Valu("store", OpStore, types.TypeMem, 0, i64, "address", "result", "mem"),
			Exit("store")))
	CheckFunc(fn.f)
	logosCorrelatedConstants(fn.f)
	CheckFunc(fn.f)
	if v := fn.values["result"]; v.Op != OpAdd64 {
		t.Fatalf("loop-carried values must not be recursively unfolded: %s", v.LongString())
	}
}

func TestLogosCorrelatedConstantsPredecessorLimit(t *testing.T) {
	logosCorrelatedMode(t, 1)
	for _, n := range []int{7, 8, 9} {
		t.Run(fmt.Sprint(n), func(t *testing.T) {
			c := testConfig(t)
			i64 := c.config.Types.Int64
			var blocks []bloc
			var names, xs, ys []string
			for i := 0; i < n; i++ {
				name := fmt.Sprintf("pred%d", i)
				x := fmt.Sprintf("x%d", i)
				y := fmt.Sprintf("y%d", i)
				names = append(names, name)
				xs = append(xs, x)
				ys = append(ys, y)
				blocks = append(blocks, Bloc(name,
					Valu(x, OpConst64, i64, int64(i), nil),
					Valu(y, OpConst64, i64, int64(100-i), nil),
					Goto("join")))
			}
			blocks = append([]bloc{Bloc("entry",
				Valu("mem", OpInitMem, types.TypeMem, 0, nil),
				Valu("index", OpArg, i64, 0, nil),
				Valu("address", OpArg, i64.PtrTo(), 0, nil),
				ctrl{BlockJumpTable, "index", names})}, blocks...)
			blocks = append(blocks, Bloc("join",
				Valu("x", OpPhi, i64, 0, nil, xs...),
				Valu("y", OpPhi, i64, 0, nil, ys...),
				Valu("result", OpAdd64, i64, 0, nil, "x", "y"),
				Valu("store", OpStore, types.TypeMem, 0, i64, "address", "result", "mem"),
				Exit("store")))
			fn := c.Fun("entry", blocks...)
			CheckFunc(fn.f)
			logosCorrelatedConstants(fn.f)
			CheckFunc(fn.f)
			v := fn.values["result"]
			if n <= 8 {
				if v.Op != OpConst64 || v.AuxInt != 100 {
					t.Fatalf("%d predecessors: result = %s; want constant 100", n, v.LongString())
				}
			} else if v.Op != OpAdd64 {
				t.Fatalf("%d predecessors exceed the work bound: %s", n, v.LongString())
			}
		})
	}
}

func TestLogosCorrelatedConstantsSharedCondSelectDAG(t *testing.T) {
	logosCorrelatedMode(t, 1)
	c := testConfig(t)
	i64 := c.config.Types.Int64
	bTyp := c.config.Types.Bool

	fn := c.Fun("entry",
		Bloc("entry",
			Valu("mem", OpInitMem, types.TypeMem, 0, nil),
			Valu("idx", OpArg, i64, 0, nil),
			Valu("addr", OpArg, i64.PtrTo(), 0, nil),
			Valu("t", OpConstBool, bTyp, 1, nil),
			Valu("f", OpConstBool, bTyp, 0, nil),
			ctrl{BlockJumpTable, "idx", []string{"p0", "p1", "p2", "p3"}}),
		Bloc("p0",
			Valu("a0", OpConst64, i64, 10, nil),
			Valu("b0", OpConst64, i64, 32, nil),
			Goto("join")),
		Bloc("p1",
			Valu("a1", OpConst64, i64, 20, nil),
			Valu("b1", OpConst64, i64, 22, nil),
			Goto("join")),
		Bloc("p2",
			Valu("a2", OpConst64, i64, 99, nil),
			Valu("b2", OpConst64, i64, 15, nil),
			Goto("join")),
		Bloc("p3",
			Valu("a3", OpConst64, i64, 77, nil),
			Valu("b3", OpConst64, i64, 15, nil),
			Goto("join")),
		Bloc("join",
			Valu("pa", OpPhi, i64, 0, nil, "a0", "a1", "a2", "a3"),
			Valu("pb", OpPhi, i64, 0, nil, "b0", "b1", "b2", "b3"),
			Valu("pc", OpPhi, bTyp, 0, nil, "t", "t", "f", "f"),
			Valu("c27", OpConst64, i64, 27, nil),
			Valu("c57", OpConst64, i64, 57, nil),
			Valu("sumAB", OpAdd64, i64, 0, nil, "pa", "pb"),
			Valu("altFixed", OpSub64, i64, 0, nil, "c57", "pb"),
			Valu("sel42", OpCondSelect, i64, 0, nil, "sumAB", "altFixed", "pc"),
			Valu("step1", OpAdd64, i64, 0, nil, "sel42", "pa"),
			Valu("step2", OpAdd64, i64, 0, nil, "step1", "c27"),
			Valu("root69", OpSub64, i64, 0, nil, "step2", "pa"),
			Valu("store", OpStore, types.TypeMem, 0, i64, "addr", "root69", "mem"),
			Exit("store")),
	)

	// Ensure sel42 precedes step1, step2, root69 in join.Values so cascade folding
	// exercises epoch invalidation when sel42 folds first and brings root69 within
	// the 4-hop DAG budget ((Const(42) + pa) + 27 - pa = 69).
	join := fn.blocks["join"]
	ordered := []*Value{
		fn.values["pa"], fn.values["pb"], fn.values["pc"],
		fn.values["c27"], fn.values["c57"],
		fn.values["sumAB"], fn.values["altFixed"], fn.values["sel42"],
		fn.values["step1"], fn.values["step2"], fn.values["root69"],
		fn.values["store"],
	}
	copy(join.Values, ordered)

	CheckFunc(fn.f)
	entryValsBefore := len(fn.f.Entry.Values)
	logosCorrelatedConstants(fn.f)
	CheckFunc(fn.f)

	if v := fn.values["sel42"]; !isConst(v) || v.AuxInt != 42 {
		t.Fatalf("sel42 = %s; want constant 42", v.LongString())
	}
	if v := fn.values["root69"]; !isConst(v) || v.AuxInt != 69 {
		t.Fatalf("root69 = %s; want constant 69", v.LongString())
	}
	if got := len(fn.f.Entry.Values); got != entryValsBefore {
		t.Fatalf("folding mutated Entry.Values unexpectedly: got %d, want %d", got, entryValsBefore)
	}
}

func BenchmarkLogosCorrelatedConstantsDiamondDAG(b *testing.B) {
	logosCorrelatedMode(b, 1)
	c := testConfig(b)
	i64 := c.config.Types.Int64
	bTyp := c.config.Types.Bool

	const nPreds = 8
	var blocks []bloc
	var predNames, xs, ys, cs []string
	for i := range nPreds {
		p := fmt.Sprintf("pred%d", i)
		xn := fmt.Sprintf("x%d", i)
		yn := fmt.Sprintf("y%d", i)
		cn := fmt.Sprintf("c%d", i)
		predNames = append(predNames, p)
		xs = append(xs, xn)
		ys = append(ys, yn)
		cs = append(cs, cn)
		yVal := int64(100 - i)
		if i == nPreds-1 {
			yVal = 999
		}
		blocks = append(blocks, Bloc(p,
			Valu(xn, OpConst64, i64, int64(i), nil),
			Valu(yn, OpConst64, i64, yVal, nil),
			Valu(cn, OpConstBool, bTyp, int64(i&1), nil),
			Goto("join"),
		))
	}

	joinItems := []any{
		Valu("px", OpPhi, i64, 0, nil, xs...),
		Valu("py", OpPhi, i64, 0, nil, ys...),
		Valu("pc", OpPhi, bTyp, 0, nil, cs...),
		Valu("l1a", OpAdd64, i64, 0, nil, "px", "py"),
		Valu("l1b", OpXor64, i64, 0, nil, "px", "py"),
		Valu("l1c", OpNot, bTyp, 0, nil, "pc"),
		Valu("l2a", OpCondSelect, i64, 0, nil, "l1a", "l1b", "pc"),
		Valu("l2b", OpCondSelect, i64, 0, nil, "l1b", "l1a", "l1c"),
		Valu("l2c", OpAdd64, i64, 0, nil, "l1a", "px"),
		Valu("l3a", OpCondSelect, i64, 0, nil, "l2a", "l2b", "pc"),
		Valu("l3b", OpXor64, i64, 0, nil, "l2a", "l2c"),
		Valu("l3c", OpSub64, i64, 0, nil, "l2c", "px"),
	}
	lastRoot := "l3c"
	for r := range 16 {
		rn := fmt.Sprintf("root%d", r)
		if r%2 == 0 {
			joinItems = append(joinItems, Valu(rn, OpCondSelect, i64, 0, nil, "l3a", "l3c", "pc"))
		} else {
			joinItems = append(joinItems, Valu(rn, OpAdd64, i64, 0, nil, "l3c", "l3b"))
		}
		lastRoot = rn
	}
	joinItems = append(joinItems,
		Valu("store", OpStore, types.TypeMem, 0, i64, "addr", lastRoot, "mem"),
		Exit("store"),
	)

	allBlocks := make([]bloc, 0, nPreds+2)
	allBlocks = append(allBlocks, Bloc("entry",
		Valu("mem", OpInitMem, types.TypeMem, 0, nil),
		Valu("idx", OpArg, i64, 0, nil),
		Valu("addr", OpArg, i64.PtrTo(), 0, nil),
		ctrl{BlockJumpTable, "idx", predNames},
	))
	allBlocks = append(allBlocks, blocks...)
	allBlocks = append(allBlocks, Bloc("join", joinItems...))
	fn := c.Fun("entry", allBlocks...)
	CheckFunc(fn.f)

	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		logosCorrelatedConstants(fn.f)
	}
}
