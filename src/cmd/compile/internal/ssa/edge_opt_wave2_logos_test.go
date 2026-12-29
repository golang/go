// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ssa

import (
	"cmd/compile/internal/ir"
	"cmd/compile/internal/types"
	"cmd/internal/src"
	"testing"
)

// TestLogosUnsignedDivModKnownBitsOracle exhaustively verifies soundness of
// foldLogosUnsignedDivMod across representative 8-bit tristate masks (including
// zero-inclusive divisor masks where division by zero is possible).
func TestLogosUnsignedDivModKnownBitsOracle(t *testing.T) {
	setLogosTierFlags(t, 1, 0)
	c := testConfig(t)
	u8 := c.config.Types.UInt8

	type tristate8 struct {
		val, known uint8
	}
	// Cover full unknowns, single-bit masks, high/low intervals, power-of-two
	// multiples, odd constants, and boundary endpoints 0, 1, 127, 128, 255.
	samples := []tristate8{
		{0x00, 0x00}, // ???????? (includes 0)
		{0x00, 0xff}, // 00000000 (exact 0)
		{0x01, 0xff}, // 00000001 (exact 1)
		{0xff, 0xff}, // 11111111 (exact 255)
		{0x80, 0xff}, // 10000000 (exact 128)
		{0x00, 0xf0}, // 0000???? ([0..15])
		{0x0c, 0xfc}, // 000011?? ([12..15])
		{0x10, 0xf0}, // 0001???? ([16..31])
		{0x80, 0x80}, // 1??????? ([128..255])
		{0x04, 0x07}, // ?????100 (non-zero multiple of 4)
		{0x08, 0x0f}, // ????1000 (non-zero multiple of 8)
		{0x03, 0x03}, // ??????11 (mod 4 == 3)
		{0x00, 0x03}, // ??????00 (multiple of 4, includes 0)
		{0x40, 0xc1}, // 01?????0 (even in [64..126])
		{0x41, 0xc1}, // 01?????1 (odd in [65..127])
	}

	evalOracle := func(op Op, xTS, yTS tristate8) (val8, known8 uint8) {
		// Construct a synthetic Value chain enforcing exact tristate facts:
		// argX = (rawX & ^known) | val, so knownBits sees (val, known).
		fn := c.Fun("entry",
			Bloc("entry",
				Valu("mem", OpInitMem, types.TypeMem, 0, nil),
				Valu("rx", OpArg, u8, 0, nil),
				Valu("ry", OpArg, u8, 0, nil),
				Valu("xClear", OpConst8, u8, int64(int8(^xTS.known)), nil),
				Valu("xSet", OpConst8, u8, int64(int8(xTS.val)), nil),
				Valu("x1", OpAnd8, u8, 0, nil, "rx", "xClear"),
				Valu("x", OpOr8, u8, 0, nil, "x1", "xSet"),
				Valu("yClear", OpConst8, u8, int64(int8(^yTS.known)), nil),
				Valu("ySet", OpConst8, u8, int64(int8(yTS.val)), nil),
				Valu("y1", OpAnd8, u8, 0, nil, "ry", "yClear"),
				Valu("y", OpOr8, u8, 0, nil, "y1", "ySet"),
				Valu("res", op, u8, 0, nil, "x", "y"),
				Exit("mem")))

		n := fn.f.NumValues()
		kb := &knownBitsState{
			entries:         fn.f.Cache.allocKnownBitsEntriesSlice(n),
			seenValues:      fn.f.Cache.allocBitset(n),
			reachableBlocks: fn.f.Cache.allocBitset(fn.f.NumBlocks()),
		}
		defer fn.f.Cache.freeKnownBitsEntriesSlice(kb.entries)
		defer fn.f.Cache.freeBitset(kb.seenValues)
		defer fn.f.Cache.freeBitset(kb.reachableBlocks)
		clear(kb.entries)
		clear(kb.seenValues)
		clear(kb.reachableBlocks)
		kb.reachableBlocks.Set(uint32(fn.blocks["entry"].ID))

		v, k := kb.fold(fn.values["res"])
		return uint8(v), uint8(k)
	}

	for _, op := range []Op{OpDiv8u, OpMod8u} {
		for _, xTS := range samples {
			for _, yTS := range samples {
				gotVal, gotKnown := evalOracle(op, xTS, yTS)
				if yTS.val == 0 {
					// Zero is a feasible divisor: must not claim any known bit.
					if gotKnown != 0 {
						t.Fatalf("%s x=(%02x,%02x) y=(%02x,%02x): zero divisor feasible, got known=%02x",
							op, xTS.val, xTS.known, yTS.val, yTS.known, gotKnown)
					}
					continue
				}
				for cx := 0; cx < 256; cx++ {
					if uint8(cx)&xTS.known != xTS.val {
						continue
					}
					for cy := 1; cy < 256; cy++ {
						if uint8(cy)&yTS.known != yTS.val {
							continue
						}
						var concrete uint8
						if op == OpDiv8u {
							concrete = uint8(cx) / uint8(cy)
						} else {
							concrete = uint8(cx) % uint8(cy)
						}
						if concrete&gotKnown != gotVal&gotKnown {
							t.Fatalf("%s unsound on cx=%#02x cy=%#02x (xTS=%02x/%02x yTS=%02x/%02x): concrete=%#02x gotVal=%#02x gotKnown=%#02x",
								op, cx, cy, xTS.val, xTS.known, yTS.val, yTS.known, concrete, gotVal, gotKnown)
						}
					}
				}
			}
		}
	}
}

func TestLogosUnsignedDivModFoldAndProjection(t *testing.T) {
	t.Run("div_fold_and_o1_guard", func(t *testing.T) {
		for _, tc := range []struct {
			name      string
			o2, o3    int
			wantConst bool
		}{
			{"o1_untouched", 0, 0, false},
			{"o2_folded", 1, 0, true},
			{"o3_folded", 0, 1, true},
		} {
			t.Run(tc.name, func(t *testing.T) {
				setLogosTierFlags(t, tc.o2, tc.o3)
				c := testConfig(t)
				u64 := c.config.Types.UInt64
				fn := c.Fun("entry",
					Bloc("entry",
						Valu("mem", OpInitMem, types.TypeMem, 0, nil),
						Valu("x", OpArg, u64, 0, nil),
						Valu("y", OpArg, u64, 0, nil),
						Valu("out", OpArg, u64.PtrTo(), 0, nil),
						Valu("c3", OpConst64, u64, 3, nil),
						Valu("c12", OpConst64, u64, 12, nil),
						Valu("c4", OpConst64, u64, 4, nil),
						Valu("xm", OpAnd64, u64, 0, nil, "x", "c3"),
						Valu("xb", OpOr64, u64, 0, nil, "xm", "c12"), // [12..15]
						Valu("q", OpDiv64u, u64, 0, nil, "xb", "c4"), // always 3
						Valu("st", OpStore, types.TypeMem, 0, u64, "out", "q", "mem"),
						Exit("st")))
				CheckFunc(fn.f)
				knownBits(fn.f)
				CheckFunc(fn.f)

				q := fn.values["q"]
				if tc.wantConst {
					if q.Op != OpCopy || q.Args[0].Op != OpConst64 || q.Args[0].AuxInt != 3 {
						t.Fatalf("expected q folded to Const64 [3], got %s (arg %v)", q.LongString(), q.Args)
					}
				} else if q.Op != OpDiv64u {
					t.Fatalf("expected O1 to leave OpDiv64u untouched, got %s", q.LongString())
				}
			})
		}
	})

	t.Run("mod_bounded_and_2adic_demanded_projection", func(t *testing.T) {
		setLogosTierFlags(t, 1, 0)
		c := testConfig(t)
		u64 := c.config.Types.UInt64
		fn := c.Fun("entry",
			Bloc("entry",
				Valu("mem", OpInitMem, types.TypeMem, 0, nil),
				Valu("x", OpArg, u64, 0, nil),
				Valu("y", OpArg, u64, 0, nil),
				Valu("out1", OpArg, u64.PtrTo(), 0, nil),
				Valu("out2", OpArg, u64.PtrTo(), 0, nil),
				Valu("c15", OpConst64, u64, 15, nil),
				Valu("c16", OpConst64, u64, 16, nil),
				Valu("c3", OpConst64, u64, 3, nil),
				Valu("c7", OpConst64, u64, 7, nil),
				Valu("c8", OpConst64, u64, 8, nil),
				// (x & 15) % (y | 16) -> xMax=15 < yMin=16 -> copyOf(x & 15)
				Valu("xLow", OpAnd64, u64, 0, nil, "x", "c15"),
				Valu("yHigh", OpOr64, u64, 0, nil, "y", "c16"),
				Valu("mod1", OpMod64u, u64, 0, nil, "xLow", "yHigh"),
				// (x % ((y << 3) | 8)) & 7 -> divisor is non-zero multiple of 8,
				// only low 3 bits demanded -> mod2 becomes copyOf(x)!
				Valu("ySh", OpLsh64x64, u64, 0, nil, "y", "c3"),
				Valu("yMul8", OpOr64, u64, 0, nil, "ySh", "c8"),
				Valu("mod2", OpMod64u, u64, 0, nil, "x", "yMul8"),
				Valu("low3", OpAnd64, u64, 0, nil, "mod2", "c7"),
				Valu("st1", OpStore, types.TypeMem, 0, u64, "out1", "mod1", "mem"),
				Valu("st2", OpStore, types.TypeMem, 0, u64, "out2", "low3", "st1"),
				Exit("st2")))
		CheckFunc(fn.f)
		knownBits(fn.f)
		CheckFunc(fn.f)

		if m1 := fn.values["mod1"]; m1.Op != OpCopy || m1.Args[0] != fn.values["xLow"] {
			t.Fatalf("expected dividend-bounded mod1 to project to xLow, got %s", m1.LongString())
		}
		if m2 := fn.values["mod2"]; m2.Op != OpCopy || m2.Args[0] != fn.values["x"] {
			t.Fatalf("expected 2-adic demanded mod2 to project to x, got %s", m2.LongString())
		}
	})
}

func TestLogosLoadForwardingDominatorSubwordAndDSE(t *testing.T) {
	t.Run("dominator_and_subword_slice", func(t *testing.T) {
		setLogosTierFlags(t, 1, 0)
		c := testConfig(t)
		u64 := c.config.Types.UInt64
		u16 := c.config.Types.UInt16
		bTyp := c.config.Types.Bool
		pos := testEdgePos(c, 20)
		symA := &ir.Name{}
		symB := &ir.Name{}

		fn := c.Fun("entry",
			Bloc("entry",
				Valu("mem0", OpInitMem, types.TypeMem, 0, nil),
				Valu("sp", OpSP, c.config.Types.Uintptr, 0, nil),
				Valu("cond", OpArg, bTyp, 0, nil),
				Valu("val", OpArg, u64, 0, nil),
				Valu("other", OpArg, u64, 0, nil),
				Valu("out", OpArg, u16.PtrTo(), 0, nil),
				Valu("la0", OpLocalAddr, u64.PtrTo(), 0, symA, "sp", "mem0"),
				Valu("stA", OpStore, types.TypeMem, 0, u64, "la0", "val", "mem0"),
				// Disjoint local store creating a new mem token and distinct OpLocalAddr for symA.
				Valu("lb0", OpLocalAddr, u64.PtrTo(), 0, symB, "sp", "stA"),
				Valu("stB", OpStore, types.TypeMem, 0, u64, "lb0", "other", "stA"),
				If("cond", "left", "right")),
			Bloc("left", Goto("join")),
			Bloc("right", Goto("join")),
			Bloc("join",
				// Distinct OpLocalAddr for symA reading byte offset 2 as uint16 across diamond.
				Valu("la1", OpLocalAddr, u64.PtrTo(), 0, symA, "sp", "stB"),
				Valu("off2", OpOffPtr, u16.PtrTo(), 2, nil, "la1"),
				Valu("ld16", OpLoad, u16, 0, nil, "off2", "stB"),
				Valu("stOut", OpStore, types.TypeMem, 0, u16, "out", "ld16", "stB"),
				Exit("stOut")))
		for _, b := range fn.f.Blocks {
			for _, v := range b.Values {
				v.Pos = pos
			}
		}
		CheckFunc(fn.f)
		lateLoadForwardingLogos(fn.f)
		CheckFunc(fn.f)

		ld := fn.values["ld16"]
		if ld.Op != OpTrunc64to16 {
			t.Fatalf("expected sub-word load to become OpTrunc64to16, got %s", ld.LongString())
		}
		if ld.Args[0].Op != OpRsh64Ux64 || ld.Args[0].AuxInt != 1 || ld.Args[0].Args[0] != fn.values["val"] || ld.Args[0].Args[1].AuxInt != 16 {
			t.Fatalf("expected bounded OpRsh64Ux64(val, 16), got %s", ld.Args[0].LongString())
		}
	})

	t.Run("late_loadfwd_unlocks_dse", func(t *testing.T) {
		setLogosTierFlags(t, 1, 0)
		c := testConfig(t)
		u64 := c.config.Types.UInt64
		sym := &ir.Name{}
		fn := c.Fun("entry",
			Bloc("entry",
				Valu("mem0", OpInitMem, types.TypeMem, 0, nil),
				Valu("sp", OpSP, c.config.Types.Uintptr, 0, nil),
				Valu("v1", OpArg, u64, 0, nil),
				Valu("v2", OpArg, u64, 0, nil),
				Valu("out", OpArg, u64.PtrTo(), 0, nil),
				Valu("la0", OpLocalAddr, u64.PtrTo(), 0, sym, "sp", "mem0"),
				Valu("st1", OpStore, types.TypeMem, 0, u64, "la0", "v1", "mem0"),
				Valu("la1", OpLocalAddr, u64.PtrTo(), 0, sym, "sp", "st1"),
				Valu("ld", OpLoad, u64, 0, nil, "la1", "st1"),
				Valu("st2", OpStore, types.TypeMem, 0, u64, "la1", "v2", "st1"),
				Valu("stOut", OpStore, types.TypeMem, 0, u64, "out", "ld", "st2"),
				Exit("stOut")))
		CheckFunc(fn.f)
		lateLoadForwardingLogos(fn.f)
		dse(fn.f)
		CheckFunc(fn.f)

		if ld := fn.values["ld"]; ld.Op != OpCopy || ld.Args[0] != fn.values["v1"] {
			t.Fatalf("expected ld forwarded to v1, got %s", ld.LongString())
		}
		if st1 := fn.values["st1"]; st1.Op != OpCopy {
			t.Fatalf("expected overwritten st1 eliminated by dse after load forwarding, got %s", st1.LongString())
		}
	})
}

func TestLogosPhioptDominatorDiamondStrengthen(t *testing.T) {
	for _, tc := range []struct {
		name        string
		o2, o3      int
		wantConvert bool
	}{
		{"o1_conservative", 0, 0, false},
		{"o2_strengthened", 1, 0, true},
		{"o3_strengthened", 0, 1, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			setLogosTierFlags(t, tc.o2, tc.o3)
			c := testConfig(t)
			bTyp := c.config.Types.Bool
			i64 := c.config.Types.Int64

			// Non-empty diamond: b0 branches to join (false) or subIf -> subLeft/subRight -> armEnd -> join (true),
			// simulating a bounds check or nested condition inside the if body.
			fn := c.Fun("entry",
				Bloc("entry",
					Valu("mem", OpInitMem, types.TypeMem, 0, nil),
					Valu("cond", OpArg, bTyp, 0, nil),
					Valu("inner", OpArg, bTyp, 0, nil),
					Valu("prev", OpArg, bTyp, 0, nil),
					Valu("outB", OpArg, bTyp.PtrTo(), 0, nil),
					Valu("outI", OpArg, i64.PtrTo(), 0, nil),
					Valu("t", OpConstBool, bTyp, 1, nil),
					Valu("f", OpConstBool, bTyp, 0, nil),
					Valu("one", OpConst64, i64, 1, nil),
					Valu("zero", OpConst64, i64, 0, nil),
					If("cond", "subIf", "join")),
				Bloc("subIf",
					If("inner", "subLeft", "subRight")),
				Bloc("subLeft", Goto("armEnd")),
				Bloc("subRight", Goto("armEnd")),
				Bloc("armEnd",
					Valu("nonDom", OpNot, bTyp, 0, nil, "inner"),
					Goto("join")),
				Bloc("join",
					// Preds: [entry (cond==false), armEnd (cond==true)]
					Valu("flag1", OpPhi, bTyp, 0, nil, "f", "t"),
					Valu("flag2", OpPhi, bTyp, 0, nil, "t", "f"),
					Valu("orPhi", OpPhi, bTyp, 0, nil, "prev", "t"),
					Valu("andNotPhi", OpPhi, bTyp, 0, nil, "prev", "f"),
					Valu("intPhi", OpPhi, i64, 0, nil, "zero", "one"),
					Valu("unsafePhi", OpPhi, bTyp, 0, nil, "f", "nonDom"),
					Valu("b1", OpOrB, bTyp, 0, nil, "flag1", "flag2"),
					Valu("b2", OpOrB, bTyp, 0, nil, "b1", "orPhi"),
					Valu("b3", OpOrB, bTyp, 0, nil, "b2", "andNotPhi"),
					Valu("b4", OpOrB, bTyp, 0, nil, "b3", "unsafePhi"),
					Valu("stB", OpStore, types.TypeMem, 0, bTyp, "outB", "b4", "mem"),
					Valu("stI", OpStore, types.TypeMem, 0, i64, "outI", "intPhi", "stB"),
					Exit("stI")))
			CheckFunc(fn.f)
			phiopt(fn.f)
			CheckFunc(fn.f)

			// unsafePhi uses nonDom defined inside armEnd (does not dominate entry), so it MUST stay OpPhi.
			if u := fn.values["unsafePhi"]; u.Op != OpPhi {
				t.Fatalf("non-dominating operand must never be hoisted out of OpPhi: %s", u.LongString())
			}

			if tc.wantConvert {
				if fn.values["flag1"].Op != OpCopy {
					t.Fatalf("flag1 = %s, want OpCopy", fn.values["flag1"].LongString())
				}
				if fn.values["flag2"].Op != OpNot {
					t.Fatalf("second boolean Phi flag2 = %s, want OpNot (no single-Phi break)", fn.values["flag2"].LongString())
				}
				if fn.values["orPhi"].Op != OpOrB {
					t.Fatalf("orPhi = %s, want OpOrB", fn.values["orPhi"].LongString())
				}
				if fn.values["andNotPhi"].Op != OpAndB {
					t.Fatalf("andNotPhi = %s, want OpAndB", fn.values["andNotPhi"].LongString())
				}
				if fn.values["intPhi"].Op != OpZeroExt8to64 {
					t.Fatalf("intPhi = %s, want OpZeroExt8to64", fn.values["intPhi"].LongString())
				}
			} else {
				// Upstream O1 converts flag1 then breaks out of the block loop, leaving flag2/orPhi/intPhi as OpPhi.
				if fn.values["orPhi"].Op != OpPhi || fn.values["intPhi"].Op != OpPhi {
					t.Fatalf("expected O1 to keep orPhi/intPhi as OpPhi, got %s / %s",
						fn.values["orPhi"].LongString(), fn.values["intPhi"].LongString())
				}
			}
		})
	}
}

func TestLogosNestedLICMAndSIMDGuard(t *testing.T) {
	for _, tc := range []struct {
		name          string
		o2, o3        int
		wantOuterExit bool
	}{
		{"o1_leaf_only", 0, 0, false},
		{"o2_nested_hoist", 1, 0, true},
		{"o3_nested_hoist", 0, 1, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			setLogosTierFlags(t, tc.o2, tc.o3)
			c := testConfig(t)
			u64 := c.config.Types.UInt64
			bTyp := c.config.Types.Bool
			vec := types.TypeVec128
			pos := c.config.ctxt.PosTable.XPos(src.MakePos(src.NewFileBase("licm.go", "/licm.go"), 10, 1))

			fn := c.Fun("entry",
				Bloc("entry",
					Valu("mem", OpInitMem, types.TypeMem, 0, nil),
					Valu("a", OpArg, u64, 0, nil),
					Valu("b", OpArg, u64, 0, nil),
					Valu("varg", OpArg, vec, 0, nil),
					Valu("outerCond", OpArg, bTyp, 0, nil),
					Valu("innerCond", OpArg, bTyp, 0, nil),
					Valu("out", OpArg, u64.PtrTo(), 0, nil),
					Valu("zero", OpConst64, u64, 0, nil),
					Goto("outerHdr")),
				Bloc("outerHdr",
					Valu("iPhi", OpPhi, u64, 0, nil, "zero", "iNext"),
					If("outerCond", "outerPreInner", "exit")),
				Bloc("outerPreInner",
					Valu("outerInv", OpAMD64ADDQ, u64, 0, nil, "a", "b"),
					Goto("innerHdr")),
				Bloc("innerHdr",
					Valu("jPhi", OpPhi, u64, 0, nil, "iPhi", "jNext"),
					If("innerCond", "innerBody", "outerLatch")),
				Bloc("innerBody",
					// Dependent solely on entry args and outerInv: invariant across BOTH inner and outer loops!
					Valu("deepInv", OpAMD64MULQ, u64, 0, nil, "outerInv", "a"),
					// SIMD-typed value: must NEVER be hoisted across potential CPU-feature guards!
					Valu("simdVal", OpAMD64ADDQ, vec, 0, nil, "varg", "varg"),
					Valu("jNext", OpAMD64ADDQ, u64, 0, nil, "jPhi", "deepInv"),
					Goto("innerHdr")),
				Bloc("outerLatch",
					Valu("iNext", OpAMD64ADDQ, u64, 0, nil, "jPhi", "outerInv"),
					Goto("outerHdr")),
				Bloc("exit",
					Valu("st", OpStore, types.TypeMem, 0, u64, "out", "iPhi", "mem"),
					Exit("st")))
			for _, b := range fn.f.Blocks {
				for _, v := range b.Values {
					v.Pos = pos
				}
			}
			CheckFunc(fn.f)
			licm(fn.f)
			CheckFunc(fn.f)

			// SIMD vector operation must remain in innerBody at every tier.
			if sv := fn.values["simdVal"]; sv.Block != fn.blocks["innerBody"] {
				t.Fatalf("SIMD value hoisted from innerBody to %s", sv.Block)
			}

			entry := fn.blocks["entry"]
			if tc.wantOuterExit {
				if fn.values["outerInv"].Block != entry || fn.values["deepInv"].Block != entry {
					t.Fatalf("expected outerInv and deepInv hoisted to entry, got %s and %s",
						fn.values["outerInv"].Block, fn.values["deepInv"].Block)
				}
			} else {
				if fn.values["outerInv"].Block == entry || fn.values["deepInv"].Block == entry {
					t.Fatalf("expected O1 leaf-only LICM not to hoist into entry, got %s and %s",
						fn.values["outerInv"].Block, fn.values["deepInv"].Block)
				}
			}
		})
	}
}

func TestLogosCorrelatedMultiHopDAGAndCondSelect(t *testing.T) {
	for _, tc := range []struct {
		name      string
		o2, o3    int
		wantConst bool
	}{
		{"o2_disabled", 1, 0, false},
		{"o3_folded", 0, 1, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			setLogosTierFlags(t, tc.o2, tc.o3)
			c := testConfig(t)
			i64 := c.config.Types.Int64
			bTyp := c.config.Types.Bool

			// Edge 0: x=10, y=24, sel=true  -> (2*x + 4) - y = 0; CondSelect(2*x, y, sel) = 20
			// Edge 1: x=20, y=44, sel=false -> (2*x + 4) - y = 0; CondSelect(y, 20, sel) = 20
			// Neither 2*x ({20, 40}) nor 2*x+4 ({24, 44}) is constant across edges!
			fn := c.Fun("entry",
				Bloc("entry",
					Valu("mem", OpInitMem, types.TypeMem, 0, nil),
					Valu("cond", OpArg, bTyp, 0, nil),
					Valu("out1", OpArg, i64.PtrTo(), 0, nil),
					Valu("out2", OpArg, i64.PtrTo(), 0, nil),
					Valu("x0", OpConst64, i64, 10, nil),
					Valu("x1", OpConst64, i64, 20, nil),
					Valu("y0", OpConst64, i64, 24, nil),
					Valu("y1", OpConst64, i64, 44, nil),
					Valu("c2", OpConst64, i64, 2, nil),
					Valu("c4", OpConst64, i64, 4, nil),
					Valu("c20", OpConst64, i64, 20, nil),
					Valu("bt", OpConstBool, bTyp, 1, nil),
					Valu("bf", OpConstBool, bTyp, 0, nil),
					If("cond", "left", "right")),
				Bloc("left", Goto("join")),
				Bloc("right", Goto("join")),
				Bloc("join",
					Valu("x", OpPhi, i64, 0, nil, "x0", "x1"),
					Valu("y", OpPhi, i64, 0, nil, "y0", "y1"),
					Valu("sel", OpPhi, bTyp, 0, nil, "bt", "bf"),
					Valu("twoX", OpMul64, i64, 0, nil, "x", "c2"),
					Valu("twoXPlus4", OpAdd64, i64, 0, nil, "twoX", "c4"),
					Valu("diff", OpSub64, i64, 0, nil, "twoXPlus4", "y"),
					Valu("picked", OpCondSelect, i64, 0, nil, "twoX", "c20", "sel"),
					Valu("st1", OpStore, types.TypeMem, 0, i64, "out1", "diff", "mem"),
					Valu("st2", OpStore, types.TypeMem, 0, i64, "out2", "picked", "st1"),
					Exit("st2")))
			CheckFunc(fn.f)
			logosCorrelatedConstants(fn.f)
			CheckFunc(fn.f)

			if tc.wantConst {
				if d := fn.values["diff"]; d.Op != OpConst64 || d.AuxInt != 0 {
					t.Fatalf("expected multi-hop diff folded to Const64 [0], got %s", d.LongString())
				}
				if p := fn.values["picked"]; p.Op != OpConst64 || p.AuxInt != 20 {
					t.Fatalf("expected correlated CondSelect folded to Const64 [20], got %s", p.LongString())
				}
			} else {
				if fn.values["diff"].Op != OpSub64 || fn.values["picked"].Op != OpCondSelect {
					t.Fatalf("expected O2 not to run O3 correlated folding")
				}
			}
		})
	}
}
