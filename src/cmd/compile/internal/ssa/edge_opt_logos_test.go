// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ssa

import (
	"cmd/compile/internal/base"
	"cmd/compile/internal/types"
	"cmd/internal/obj"
	"cmd/internal/src"
	"testing"
)

func setLogosTierFlags(t *testing.T, o2, o3 int) {
	t.Helper()
	oldO2, oldO3 := base.Debug.LogosO2, base.Debug.LogosOpt
	base.Debug.LogosO2 = o2
	base.Debug.LogosOpt = o3
	t.Cleanup(func() {
		base.Debug.LogosO2 = oldO2
		base.Debug.LogosOpt = oldO3
	})
}

func testEdgePos(c *Conf, line uint) src.XPos {
	return c.config.ctxt.PosTable.XPos(src.MakePos(src.NewFileBase("edge.go", "/edge.go"), line, 1))
}

func TestLogosMemcombineAddXorAndNarrowShifts(t *testing.T) {
	for _, tc := range []struct {
		name        string
		o2, o3      int
		op1, op2    Op
		op3         Op
		shiftOp     Op
		shiftConst  Op
		shiftWidth  string
		wantCombine bool
	}{
		{"o1_add_rejected", 0, 0, OpAdd32, OpAdd32, OpAdd32, OpLsh32x64, OpConst64, "u64", false},
		{"o2_add_tree", 1, 0, OpAdd32, OpAdd32, OpAdd32, OpLsh32x64, OpConst64, "u64", true},
		{"o2_xor_tree", 1, 0, OpXor32, OpXor32, OpXor32, OpLsh32x64, OpConst64, "u64", true},
		{"o2_mixed_or_add_xor", 1, 0, OpOr32, OpAdd32, OpXor32, OpLsh32x32, OpConst32, "u32", true},
		{"o3_mixed_x8_shift", 0, 1, OpAdd32, OpXor32, OpOr32, OpLsh32x8, OpConst8, "u8", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			setLogosTierFlags(t, tc.o2, tc.o3)
			c := testConfig(t)
			c.config.unalignedOK = true
			u8 := c.config.Types.UInt8
			u32 := c.config.Types.UInt32
			u64 := c.config.Types.UInt64
			ptr := u8.PtrTo()
			shiftTyp := u64
			switch tc.shiftWidth {
			case "u32":
				shiftTyp = u32
			case "u8":
				shiftTyp = u8
			}
			pos := testEdgePos(c, 10)

			fun := c.Fun("entry",
				Bloc("entry",
					Valu("mem", OpInitMem, types.TypeMem, 0, nil),
					Valu("p0", OpArg, ptr, 0, c.Temp(ptr)),
					Valu("out", OpArg, u32.PtrTo(), 0, c.Temp(u32.PtrTo())),
					Valu("p1", OpOffPtr, ptr, 1, nil, "p0"),
					Valu("p2", OpOffPtr, ptr, 2, nil, "p0"),
					Valu("p3", OpOffPtr, ptr, 3, nil, "p0"),
					Valu("l0", OpLoad, u8, 0, nil, "p0", "mem"),
					Valu("l1", OpLoad, u8, 0, nil, "p1", "mem"),
					Valu("l2", OpLoad, u8, 0, nil, "p2", "mem"),
					Valu("l3", OpLoad, u8, 0, nil, "p3", "mem"),
					Valu("z0", OpZeroExt8to32, u32, 0, nil, "l0"),
					Valu("z1", OpZeroExt8to32, u32, 0, nil, "l1"),
					Valu("z2", OpZeroExt8to32, u32, 0, nil, "l2"),
					Valu("z3", OpZeroExt8to32, u32, 0, nil, "l3"),
					Valu("c8", tc.shiftConst, shiftTyp, 8, nil),
					Valu("c16", tc.shiftConst, shiftTyp, 16, nil),
					Valu("c24", tc.shiftConst, shiftTyp, 24, nil),
					Valu("s1", tc.shiftOp, u32, 0, nil, "z1", "c8"),
					Valu("s2", tc.shiftOp, u32, 0, nil, "z2", "c16"),
					Valu("s3", tc.shiftOp, u32, 0, nil, "z3", "c24"),
					Valu("a01", tc.op1, u32, 0, nil, "z0", "s1"),
					Valu("a23", tc.op2, u32, 0, nil, "s2", "s3"),
					Valu("root", tc.op3, u32, 0, nil, "a01", "a23"),
					Valu("st", OpStore, types.TypeMem, 0, u32, "out", "root", "mem"),
					Exit("st"),
				),
			)
			for _, v := range fun.f.Blocks[0].Values {
				v.Pos = pos
			}
			CheckFunc(fun.f)
			memcombine(fun.f)
			deadcode(fun.f)
			CheckFunc(fun.f)

			var loads32 int
			for _, v := range fun.f.Blocks[0].Values {
				if v.Op == OpLoad && v.Type.Size() == 4 {
					loads32++
				}
			}
			if got := loads32 == 1; got != tc.wantCombine {
				t.Fatalf("combined 32-bit load = %t (count=%d), want %t", got, loads32, tc.wantCombine)
			}
		})
	}
}

func TestLogosMemcombineRejectsSignedNegativeShiftConst8(t *testing.T) {
	setLogosTierFlags(t, 1, 0)
	c := testConfig(t)
	c.config.unalignedOK = true
	u8 := c.config.Types.UInt8
	u16 := c.config.Types.UInt16
	ptr := u8.PtrTo()
	pos := testEdgePos(c, 20)
	// OpConst8 AuxInt = -8 represents uint8(248), which shifts out to 0 rather than << 8.
	fun := c.Fun("entry",
		Bloc("entry",
			Valu("mem", OpInitMem, types.TypeMem, 0, nil),
			Valu("p0", OpArg, ptr, 0, c.Temp(ptr)),
			Valu("out", OpArg, u16.PtrTo(), 0, c.Temp(u16.PtrTo())),
			Valu("p1", OpOffPtr, ptr, 1, nil, "p0"),
			Valu("l0", OpLoad, u8, 0, nil, "p0", "mem"),
			Valu("l1", OpLoad, u8, 0, nil, "p1", "mem"),
			Valu("z0", OpZeroExt8to16, u16, 0, nil, "l0"),
			Valu("z1", OpZeroExt8to16, u16, 0, nil, "l1"),
			Valu("cbad", OpConst8, u8, -8, nil),
			Valu("s1", OpLsh16x8, u16, 0, nil, "z1", "cbad"),
			Valu("root", OpOr16, u16, 0, nil, "z0", "s1"),
			Valu("st", OpStore, types.TypeMem, 0, u16, "out", "root", "mem"),
			Exit("st"),
		),
	)
	for _, v := range fun.f.Blocks[0].Values {
		v.Pos = pos
	}
	CheckFunc(fun.f)
	memcombine(fun.f)
	CheckFunc(fun.f)
	if fun.values["root"].Op == OpCopy {
		t.Fatal("memcombine combined out-of-range uint8(248) shift count")
	}
}

func TestLogosMemcombineStoresNarrowShift(t *testing.T) {
	setLogosTierFlags(t, 1, 0)
	c := testConfig(t)
	c.config.unalignedOK = true
	u8 := c.config.Types.UInt8
	u16 := c.config.Types.UInt16
	ptr := u8.PtrTo()
	pos := testEdgePos(c, 30)

	fun := c.Fun("entry",
		Bloc("entry",
			Valu("mem", OpInitMem, types.TypeMem, 0, nil),
			Valu("p0", OpArg, ptr, 0, c.Temp(ptr)),
			Valu("val", OpArg, u16, 0, c.Temp(u16)),
			Valu("p1", OpOffPtr, ptr, 1, nil, "p0"),
			Valu("c8", OpConst8, u8, 8, nil),
			Valu("t0", OpTrunc16to8, u8, 0, nil, "val"),
			Valu("shr", OpRsh16Ux8, u16, 0, nil, "val", "c8"),
			Valu("t1", OpTrunc16to8, u8, 0, nil, "shr"),
			Valu("st0", OpStore, types.TypeMem, 0, u8, "p0", "t0", "mem"),
			Valu("st1", OpStore, types.TypeMem, 0, u8, "p1", "t1", "st0"),
			Exit("st1"),
		),
	)
	for _, v := range fun.f.Blocks[0].Values {
		v.Pos = pos
	}
	CheckFunc(fun.f)
	memcombine(fun.f)
	deadcode(fun.f)
	CheckFunc(fun.f)

	var stores16 int
	for _, v := range fun.f.Blocks[0].Values {
		if v.Op == OpStore && v.Aux.(*types.Type).Size() == 2 {
			stores16++
		}
	}
	if stores16 != 1 {
		t.Fatalf("combined 16-bit store count = %d, want 1", stores16)
	}
}

func TestLogosBranchElimTwoPhiSwapAndInlMark(t *testing.T) {
	// 1. Two-phi swap on amd64: stays branched at O1, fuses into CondSelect at O2 and O3.
	for _, tc := range []struct {
		name     string
		o2, o3   int
		wantFuse bool
	}{
		{"o1_keeps_branch", 0, 0, false},
		{"o2_fuses_2phi_swap", 1, 0, true},
		{"o3_fuses_2phi_swap", 0, 1, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			setLogosTierFlags(t, tc.o2, tc.o3)
			c := testConfig(t)
			c.config.haveCondSelect = true
			boolType := c.config.Types.Bool
			i64 := c.config.Types.Int64
			ptr := i64.PtrTo()

			fun := c.Fun("entry",
				Bloc("entry",
					Valu("mem", OpInitMem, types.TypeMem, 0, nil),
					Valu("p", OpArg, ptr, 0, c.Temp(ptr)),
					Valu("a", OpArg, i64, 0, c.Temp(i64)),
					Valu("b", OpArg, i64, 0, c.Temp(i64)),
					Valu("cmp", OpLess64, boolType, 0, nil, "b", "a"),
					If("cmp", "swap", "keep")),
				Bloc("swap",
					Valu("mark", OpInlMark, types.TypeVoid, 0, nil, "mem"),
					Goto("join")),
				Bloc("keep",
					Goto("join")),
				Bloc("join",
					Valu("min", OpPhi, i64, 0, nil, "b", "a"),
					Valu("max", OpPhi, i64, 0, nil, "a", "b"),
					Valu("sum", OpSub64, i64, 0, nil, "max", "min"),
					Valu("st", OpStore, types.TypeMem, 0, i64, "p", "sum", "mem"),
					Exit("st")),
			)
			CheckFunc(fun.f)
			branchelim(fun.f)
			deadcode(fun.f)
			CheckFunc(fun.f)

			var condSelects int
			for _, b := range fun.f.Blocks {
				for _, v := range b.Values {
					if v.Op == OpCondSelect {
						condSelects++
					}
				}
			}
			if got := condSelects == 2; got != tc.wantFuse {
				t.Fatalf("condSelects = %d, wantFuse = %t", condSelects, tc.wantFuse)
			}
		})
	}

	// 2. Diamond arm with OpInlMark + 3 instructions fuses at O2.
	setLogosTierFlags(t, 1, 0)
	c := testConfig(t)
	c.config.haveCondSelect = true
	boolType := c.config.Types.Bool
	i64 := c.config.Types.Int64
	ptr := i64.PtrTo()
	fun := c.Fun("entry",
		Bloc("entry",
			Valu("mem", OpInitMem, types.TypeMem, 0, nil),
			Valu("p", OpArg, ptr, 0, c.Temp(ptr)),
			Valu("cond", OpArg, boolType, 0, c.Temp(boolType)),
			Valu("x", OpArg, i64, 0, c.Temp(i64)),
			Valu("c1", OpConst64, i64, 1, nil),
			If("cond", "arm", "join")),
		Bloc("arm",
			Valu("mark", OpInlMark, types.TypeVoid, 0, nil, "mem"),
			Valu("v1", OpAdd64, i64, 0, nil, "x", "c1"),
			Valu("v2", OpXor64, i64, 0, nil, "v1", "c1"),
			Valu("v3", OpAdd64, i64, 0, nil, "v2", "c1"),
			Goto("join")),
		Bloc("join",
			Valu("res", OpPhi, i64, 0, nil, "x", "v3"),
			Valu("st", OpStore, types.TypeMem, 0, i64, "p", "res", "mem"),
			Exit("st")),
	)
	CheckFunc(fun.f)
	branchelim(fun.f)
	deadcode(fun.f)
	CheckFunc(fun.f)
	if fun.values["res"].Op != OpCondSelect {
		t.Fatalf("O2 diamond with OpInlMark + 3 ops did not fuse: %s", fun.values["res"].LongString())
	}
}

func TestLogosKnownBitsIntervalComparisonsAndProjections(t *testing.T) {
	setLogosTierFlags(t, 1, 0)
	c := testConfig(t)
	boolType := c.config.Types.Bool
	u64 := c.config.Types.UInt64
	i8 := c.config.Types.Int8
	ptr := u64.PtrTo()

	fun := c.Fun("entry",
		Bloc("entry",
			Valu("mem", OpInitMem, types.TypeMem, 0, nil),
			Valu("p", OpArg, ptr, 0, c.Temp(ptr)),
			Valu("pb", OpArg, boolType.PtrTo(), 0, c.Temp(boolType.PtrTo())),
			Valu("x", OpArg, u64, 0, c.Temp(u64)),
			Valu("sx", OpArg, i8, 0, c.Temp(i8)),
			Valu("flag", OpArg, boolType, 0, c.Temp(boolType)),
			Valu("m15", OpConst64, u64, 15, nil),
			Valu("c16", OpConst64, u64, 16, nil),
			Valu("m255", OpConst64, u64, 0xff, nil),
			Valu("m65535", OpConst64, u64, 0xffff, nil),
			Valu("low4", OpAnd64, u64, 0, nil, "x", "m15"),
			Valu("uLessTrue", OpLess64U, boolType, 0, nil, "low4", "c16"),
			Valu("uLessFalse", OpLess64U, boolType, 0, nil, "c16", "low4"),
			Valu("sm15", OpConst8, i8, 15, nil),
			Valu("smNeg", OpConst8, i8, -16, nil),
			Valu("sPos", OpAnd8, i8, 0, nil, "sx", "sm15"),
			Valu("sNeg", OpOr8, i8, 0, nil, "sx", "smNeg"),
			Valu("sLessTrue", OpLess8, boolType, 0, nil, "sNeg", "sPos"),
			Valu("low8", OpAnd64, u64, 0, nil, "x", "m255"),
			Valu("projAnd", OpAnd64, u64, 0, nil, "low8", "m65535"),
			Valu("orBase", OpOr64, u64, 0, nil, "x", "m65535"),
			Valu("projOr", OpOr64, u64, 0, nil, "orBase", "m255"),
			Valu("csArm1", OpAnd64, u64, 0, nil, "x", "m15"),
			Valu("csArm2", OpAnd64, u64, 0, nil, "projAnd", "m15"),
			Valu("cs", OpCondSelect, u64, 0, nil, "csArm1", "csArm2", "flag"),
			Valu("csLess", OpLess64U, boolType, 0, nil, "cs", "c16"),
			Valu("sum", OpAdd64, u64, 0, nil, "projAnd", "projOr"),
			Valu("b1", OpAndB, boolType, 0, nil, "uLessTrue", "sLessTrue"),
			Valu("b2", OpAndB, boolType, 0, nil, "b1", "csLess"),
			Valu("b3", OpOrB, boolType, 0, nil, "b2", "uLessFalse"),
			Valu("st1", OpStore, types.TypeMem, 0, u64, "p", "sum", "mem"),
			Valu("st2", OpStore, types.TypeMem, 0, boolType, "pb", "b3", "st1"),
			Exit("st2"),
		),
	)
	CheckFunc(fun.f)
	knownBits(fun.f)
	CheckFunc(fun.f)

	for _, name := range []string{"uLessTrue", "sLessTrue", "csLess"} {
		v := fun.values[name]
		if v.Op != OpCopy || v.Args[0].Op != OpConstBool || v.Args[0].AuxInt != 1 {
			t.Errorf("%s = %s, want copy of true", name, v.LongString())
		}
	}
	if v := fun.values["uLessFalse"]; v.Op != OpCopy || v.Args[0].Op != OpConstBool || v.Args[0].AuxInt != 0 {
		t.Errorf("uLessFalse = %s, want copy of false", v.LongString())
	}
	if v := fun.values["projAnd"]; v.Op != OpCopy || v.Args[0] != fun.values["low8"] {
		t.Errorf("projAnd = %s, want copy of low8", v.LongString())
	}
	if v := fun.values["projOr"]; v.Op != OpCopy || v.Args[0] != fun.values["orBase"] {
		t.Errorf("projOr = %s, want copy of orBase", v.LongString())
	}
}

func TestLogosKnownBitsMulFactsAndOracle(t *testing.T) {
	setLogosTierFlags(t, 0, 1)
	c := testConfig(t)
	u64 := c.config.Types.UInt64
	u8 := c.config.Types.UInt8
	ptr := u64.PtrTo()

	fun := c.Fun("entry",
		Bloc("entry",
			Valu("mem", OpInitMem, types.TypeMem, 0, nil),
			Valu("p", OpArg, ptr, 0, c.Temp(ptr)),
			Valu("p8", OpArg, u8.PtrTo(), 0, c.Temp(u8.PtrTo())),
			Valu("x", OpArg, u64, 0, c.Temp(u64)),
			Valu("y", OpArg, u64, 0, c.Temp(u64)),
			Valu("x8", OpArg, u8, 0, c.Temp(u8)),
			Valu("y8", OpArg, u8, 0, c.Temp(u8)),
			// ((x<<2)|4) * ((y<<3)|8) -> low 5 bits 0, bit 5 == 1 -> & 63 == 32
			Valu("c2", OpConst64, u64, 2, nil),
			Valu("c3", OpConst64, u64, 3, nil),
			Valu("c4", OpConst64, u64, 4, nil),
			Valu("c8", OpConst64, u64, 8, nil),
			Valu("c63", OpConst64, u64, 63, nil),
			Valu("xl", OpLsh64x64, u64, 0, nil, "x", "c2"),
			Valu("xo", OpOr64, u64, 0, nil, "xl", "c4"),
			Valu("yl", OpLsh64x64, u64, 0, nil, "y", "c3"),
			Valu("yo", OpOr64, u64, 0, nil, "yl", "c8"),
			Valu("prod", OpMul64, u64, 0, nil, "xo", "yo"),
			Valu("low6", OpAnd64, u64, 0, nil, "prod", "c63"),
			// (x&7) * (y&7) <= 49 < 64 -> &^ 63 == 0
			Valu("c7", OpConst64, u64, 7, nil),
			Valu("nhi", OpConst64, u64, ^int64(63), nil),
			Valu("xa", OpAnd64, u64, 0, nil, "x", "c7"),
			Valu("ya", OpAnd64, u64, 0, nil, "y", "c7"),
			Valu("smallProd", OpMul64, u64, 0, nil, "xa", "ya"),
			Valu("hiBits", OpAnd64, u64, 0, nil, "smallProd", "nhi"),
			// Wrapping 8-bit control: (x8&31)*(y8&31) max 961 > 255 -> bit 7 is NOT known 0
			Valu("m31", OpConst8, u8, 31, nil),
			Valu("m128", OpConst8, u8, -128, nil),
			Valu("x8a", OpAnd8, u8, 0, nil, "x8", "m31"),
			Valu("y8a", OpAnd8, u8, 0, nil, "y8", "m31"),
			Valu("wrapProd", OpMul8, u8, 0, nil, "x8a", "y8a"),
			Valu("wrapBit7", OpAnd8, u8, 0, nil, "wrapProd", "m128"),
			Valu("out", OpAdd64, u64, 0, nil, "low6", "hiBits"),
			Valu("st1", OpStore, types.TypeMem, 0, u64, "p", "out", "mem"),
			Valu("st2", OpStore, types.TypeMem, 0, u8, "p8", "wrapBit7", "st1"),
			Exit("st2"),
		),
	)
	CheckFunc(fun.f)
	knownBits(fun.f)
	CheckFunc(fun.f)

	if v := fun.values["low6"]; v.Op != OpCopy || v.Args[0].Op != OpConst64 || v.Args[0].AuxInt != 32 {
		t.Errorf("low6 = %s, want copy of 32", v.LongString())
	}
	if v := fun.values["hiBits"]; v.Op != OpCopy || v.Args[0].Op != OpConst64 || v.Args[0].AuxInt != 0 {
		t.Errorf("hiBits = %s, want copy of 0", v.LongString())
	}
	if v := fun.values["wrapBit7"]; v.Op == OpCopy && isConst(v.Args[0]) {
		t.Errorf("wrapBit7 unexpectedly folded to constant %s despite 8-bit wraparound", v.Args[0].LongString())
	}
}

func TestLogosSCCPExtendedLatticeAndMonotoneAbsorbers(t *testing.T) {
	setLogosTierFlags(t, 1, 0)
	c := testConfig(t)
	boolType := c.config.Types.Bool
	u8 := c.config.Types.UInt8
	u16 := c.config.Types.UInt16
	u32 := c.config.Types.UInt32
	u64 := c.config.Types.UInt64
	f64 := c.config.Types.Float64
	intTyp := c.config.Types.Int

	fA := float64ToAuxInt(1.5)
	fB := float64ToAuxInt(2.5)
	fun := c.Fun("entry",
		Bloc("entry",
			Valu("mem", OpInitMem, types.TypeMem, 0, nil),
			Valu("dyn", OpArg, u64, 0, c.Temp(u64)),
			Valu("dyn16", OpArg, u16, 0, c.Temp(u16)),
			Valu("dyn32", OpArg, u32, 0, c.Temp(u32)),
			Valu("out", OpArg, u64.PtrTo(), 0, c.Temp(u64.PtrTo())),
			Valu("outB", OpArg, boolType.PtrTo(), 0, c.Temp(boolType.PtrTo())),
			Valu("outI", OpArg, intTyp.PtrTo(), 0, c.Temp(intTyp.PtrTo())),
			Valu("c0", OpConst64, u64, 0, nil),
			Valu("c0_32", OpConst32, u32, 0, nil),
			Valu("all16", OpConst16, u16, -1, nil),
			Valu("rotIn", OpConst8, u8, 0x12, nil),
			Valu("rotK", OpConst8, u8, 4, nil),
			Valu("rot", OpRotateLeft8, u8, 0, nil, "rotIn", "rotK"),
			Valu("ctzIn", OpConst32, u32, 0x40, nil),
			Valu("ctzNZ", OpCtz32NonZero, intTyp, 0, nil, "ctzIn"),
			Valu("shIn", OpConst64, u64, 3, nil),
			Valu("shK", OpConst32, u32, 5, nil),
			Valu("sh", OpLsh64x32, u64, 0, nil, "shIn", "shK"),
			Valu("neqA", OpConst32, u32, 7, nil),
			Valu("neqB", OpConst32, u32, 9, nil),
			Valu("neqI", OpNeq32, boolType, 0, nil, "neqA", "neqB"),
			Valu("fa", OpConst64F, f64, fA, nil),
			Valu("fb", OpConst64F, f64, fB, nil),
			Valu("neqNan", OpNeq64F, boolType, 0, nil, "fa", "fb"),
			Valu("andZero", OpAnd64, u64, 0, nil, "dyn", "c0"),
			Valu("orOnes", OpOr16, u16, 0, nil, "dyn16", "all16"),
			Valu("mulZero", OpMul32, u32, 0, nil, "dyn32", "c0_32"),
			Valu("rotZ", OpZeroExt8to64, u64, 0, nil, "rot"),
			Valu("orOnesZ", OpZeroExt16to64, u64, 0, nil, "orOnes"),
			Valu("mulZeroZ", OpZeroExt32to64, u64, 0, nil, "mulZero"),
			Valu("s1", OpAdd64, u64, 0, nil, "rotZ", "sh"),
			Valu("s2", OpAdd64, u64, 0, nil, "s1", "andZero"),
			Valu("s3", OpAdd64, u64, 0, nil, "s2", "orOnesZ"),
			Valu("s4", OpAdd64, u64, 0, nil, "s3", "mulZeroZ"),
			Valu("nb", OpAndB, boolType, 0, nil, "neqI", "neqNan"),
			Valu("st1", OpStore, types.TypeMem, 0, u64, "out", "s4", "mem"),
			Valu("st2", OpStore, types.TypeMem, 0, boolType, "outB", "nb", "st1"),
			Valu("st3", OpStore, types.TypeMem, 0, intTyp, "outI", "ctzNZ", "st2"),
			Exit("st3"),
		),
	)
	CheckFunc(fun.f)
	sccp(fun.f)
	CheckFunc(fun.f)

	// rot(0x12, 4) = 0x21 (33); sh(3<<5) = 96; andZero = 0; orOnesZ = 65535; mulZeroZ = 0 -> total = 65664
	if v := fun.values["s4"]; v.Op != OpConst64 || v.AuxInt != 65664 {
		t.Errorf("s4 = %s, want Const64 65664", v.LongString())
	}
	if v := fun.values["nb"]; v.Op != OpConstBool || v.AuxInt != 1 {
		t.Errorf("nb = %s, want ConstBool true", v.LongString())
	}
	if v := fun.values["ctzNZ"]; !isConst(v) || v.AuxInt != 6 {
		t.Errorf("ctzNZ = %s, want Const 6", v.LongString())
	}
}

func TestLogosCorrelatedConstantsUnaryIntrinsicAndShifts(t *testing.T) {
	setLogosTierFlags(t, 0, 1)
	c := testConfig(t)
	boolType := c.config.Types.Bool
	u64 := c.config.Types.UInt64
	u8 := c.config.Types.UInt8
	intTyp := c.config.Types.Int

	fun := c.Fun("entry",
		Bloc("entry",
			Valu("mem", OpInitMem, types.TypeMem, 0, nil),
			Valu("cond", OpArg, boolType, 0, c.Temp(boolType)),
			Valu("pI", OpArg, intTyp.PtrTo(), 0, c.Temp(intTyp.PtrTo())),
			Valu("p8", OpArg, u8.PtrTo(), 0, c.Temp(u8.PtrTo())),
			Valu("p64", OpArg, u64.PtrTo(), 0, c.Temp(u64.PtrTo())),
			Valu("c2", OpConst64, u64, 2, nil),
			Valu("c8", OpConst64, u64, 8, nil),
			Valu("s3", OpConst64, u64, 3, nil),
			Valu("s1", OpConst64, u64, 1, nil),
			Valu("t1", OpConst64, u64, 0x105, nil),
			Valu("t2", OpConst64, u64, 0x205, nil),
			If("cond", "left", "right")),
		Bloc("left", Goto("join")),
		Bloc("right", Goto("join")),
		Bloc("join",
			Valu("pow2", OpPhi, u64, 0, nil, "c2", "c8"),
			Valu("shAmt", OpPhi, u64, 0, nil, "s3", "s1"),
			Valu("tagged", OpPhi, u64, 0, nil, "t1", "t2"),
			Valu("pop", OpPopCount64, intTyp, 0, nil, "pow2"),
			Valu("shifted", OpLsh64x64, u64, 0, nil, "pow2", "shAmt"),
			Valu("lowByte", OpTrunc64to8, u8, 0, nil, "tagged"),
			Valu("st1", OpStore, types.TypeMem, 0, intTyp, "pI", "pop", "mem"),
			Valu("st2", OpStore, types.TypeMem, 0, u8, "p8", "lowByte", "st1"),
			Valu("st3", OpStore, types.TypeMem, 0, u64, "p64", "shifted", "st2"),
			Exit("st3")),
	)
	CheckFunc(fun.f)
	logosCorrelatedConstants(fun.f)
	CheckFunc(fun.f)

	if v := fun.values["pop"]; !isConst(v) || v.AuxInt != 1 {
		t.Errorf("pop = %s, want Const 1", v.LongString())
	}
	if v := fun.values["shifted"]; v.Op != OpConst64 || v.AuxInt != 16 {
		t.Errorf("shifted = %s, want Const64 16", v.LongString())
	}
	if v := fun.values["lowByte"]; v.Op != OpConst8 || v.AuxInt != 5 {
		t.Errorf("lowByte = %s, want Const8 5", v.LongString())
	}
}

func TestLogosKnownBitsDemandedThenMaskProjection(t *testing.T) {
	for _, tc := range []struct {
		name   string
		o2, o3 int
	}{
		{"o2", 1, 0},
		{"o3", 0, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			setLogosTierFlags(t, tc.o2, tc.o3)
			c := testConfig(t)
			u64 := c.config.Types.UInt64
			p64 := u64.PtrTo()

			fun := c.Fun("entry",
				Bloc("entry",
					Valu("mem0", OpInitMem, types.TypeMem, 0, nil),
					Valu("base", OpArg, p64, 0, c.Temp(p64)),
					Valu("out", OpArg, p64, 0, c.Temp(p64)),
					Valu("x", OpArg, u64, 0, c.Temp(u64)),
					Valu("y", OpArg, u64, 0, c.Temp(u64)),
					Valu("m255", OpConst64, u64, 0xff, nil),
					Valu("mff00", OpConst64, u64, 0xff00, nil),
					Valu("m65535", OpConst64, u64, 0xffff, nil),
					Valu("m15", OpConst64, u64, 0x0f, nil),
					Valu("c8", OpConst64, u64, 8, nil),
					Valu("c4", OpConst64, u64, 4, nil),
					Valu("inLsh", OpAnd64, u64, 0, nil, "x", "m255"),
					Valu("lsh", OpLsh64x64, u64, 0, nil, "inLsh", "c8"),
					Valu("outLsh", OpAnd64, u64, 0, nil, "lsh", "m65535"),
					Valu("inRsh", OpAnd64, u64, 0, nil, "y", "m255"),
					Valu("rsh", OpRsh64Ux64, u64, 0, nil, "inRsh", "c4"),
					Valu("outRsh", OpAnd64, u64, 0, nil, "rsh", "m15"),
					Valu("innerOr", OpOr64, u64, 0, nil, "x", "mff00"),
					Valu("shROr", OpRsh64Ux64, u64, 0, nil, "innerOr", "c8"),
					Valu("outerOr", OpOr64, u64, 0, nil, "shROr", "m255"),
					Valu("mem1", OpZero, types.TypeMem, 8, u64, "base", "mem0"),
					Valu("zld", OpLoad, u64, 0, nil, "base", "mem1"),
					Valu("orZero", OpOr64, u64, 0, nil, "x", "zld"),
					Valu("sum1", OpAdd64, u64, 0, nil, "outLsh", "outRsh"),
					Valu("sum2", OpAdd64, u64, 0, nil, "sum1", "orZero"),
					Valu("sum3", OpAdd64, u64, 0, nil, "sum2", "outerOr"),
					Valu("st", OpStore, types.TypeMem, 0, u64, "out", "sum3", "mem1"),
					Exit("st"),
				),
			)
			CheckFunc(fun.f)
			knownBits(fun.f)
			CheckFunc(fun.f)

			if v := fun.values["inLsh"]; v.Op != OpCopy || v.Args[0] != fun.values["x"] {
				t.Fatalf("inLsh = %s, want copy of x", v.LongString())
			}
			if v := fun.values["outLsh"]; v.Op != OpAnd64 {
				t.Fatalf("outLsh = %s, want OpAnd64 preserved after inner mask removal", v.LongString())
			}
			if v := fun.values["inRsh"]; v.Op != OpCopy || v.Args[0] != fun.values["y"] {
				t.Fatalf("inRsh = %s, want copy of y", v.LongString())
			}
			if v := fun.values["outRsh"]; v.Op != OpAnd64 {
				t.Fatalf("outRsh = %s, want OpAnd64 preserved after inner mask removal", v.LongString())
			}
			if v := fun.values["innerOr"]; v.Op != OpCopy || v.Args[0] != fun.values["x"] {
				t.Fatalf("innerOr = %s, want copy of x", v.LongString())
			}
			if v := fun.values["outerOr"]; v.Op != OpOr64 {
				t.Fatalf("outerOr = %s, want OpOr64 preserved after inner fill removal", v.LongString())
			}
			if v := fun.values["orZero"]; v.Op != OpCopy || v.Args[0] != fun.values["x"] {
				t.Fatalf("orZero = %s, want copy of x from zero-forwarded load", v.LongString())
			}
		})
	}
}

func TestLogosBranchElimPreservesCPUFeatureGuards(t *testing.T) {
	setLogosTierFlags(t, 0, 1)
	c := testConfig(t)
	c.config.haveCondSelect = true
	boolType := c.config.Types.Bool
	i64 := c.config.Types.Int64
	ptr := i64.PtrTo()
	cpuSym := &obj.LSym{Name: "internal/cpu.X86"}

	fun := c.Fun("entry",
		Bloc("entry",
			Valu("mem", OpInitMem, types.TypeMem, 0, nil),
			Valu("sb", OpSB, c.config.Types.Uintptr, 0, nil),
			Valu("p", OpArg, ptr, 0, c.Temp(ptr)),
			Valu("x", OpArg, i64, 0, c.Temp(i64)),
			Valu("c1", OpConst64, i64, 1, nil),
			Valu("cpuAddr", OpAddr, boolType.PtrTo(), 0, cpuSym, "sb"),
			Valu("cpuOff", OpOffPtr, boolType.PtrTo(), 64, nil, "cpuAddr"),
			Valu("hasFeat", OpLoad, boolType, 0, nil, "cpuOff", "mem"),
			If("hasFeat", "fast", "join")),
		Bloc("fast",
			Valu("fastVal", OpAdd64, i64, 0, nil, "x", "c1"),
			Goto("join")),
		Bloc("join",
			Valu("res", OpPhi, i64, 0, nil, "x", "fastVal"),
			Valu("st", OpStore, types.TypeMem, 0, i64, "p", "res", "mem"),
			Exit("st")),
	)
	CheckFunc(fun.f)
	branchelim(fun.f)
	CheckFunc(fun.f)
	if fun.blocks["entry"].Kind != BlockIf || fun.values["res"].Op != OpPhi {
		t.Fatalf("CPU feature branch was speculatively fused: entry=%s res=%s", fun.blocks["entry"].Kind, fun.values["res"].LongString())
	}
}
