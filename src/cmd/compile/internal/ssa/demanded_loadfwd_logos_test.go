// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ssa

import (
	"cmd/compile/internal/types"
	"testing"
)

func TestLogosDemandedBitsTruncAndMaskChain(t *testing.T) {
	enableLogosKnownBits(t)
	c := testConfig(t)
	u64 := c.config.Types.UInt64
	u8 := c.config.Types.UInt8

	fun := c.Fun("entry", Bloc("entry",
		Valu("mem", OpInitMem, types.TypeMem, 0, nil),
		Valu("ptr", OpArg, types.NewPtr(u8), 0, nil),
		Valu("x", OpArg, u64, 0, nil),
		Valu("cOr", OpConst64, u64, 0x0100, nil),
		Valu("cXor", OpConst64, u64, 0x2200, nil),
		Valu("cAnd", OpConst64, u64, 0x0fff, nil),
		Valu("or1", OpOr64, u64, 0, nil, "x", "cOr"),
		Valu("xor1", OpXor64, u64, 0, nil, "or1", "cXor"),
		Valu("and1", OpAnd64, u64, 0, nil, "xor1", "cAnd"),
		Valu("trunc", OpTrunc64to8, u8, 0, nil, "and1"),
		Valu("store", OpStore, types.TypeMem, 0, u8, "ptr", "trunc", "mem"),
		Ret("store"),
	))

	CheckFunc(fun.f)
	knownBits(fun.f)
	CheckFunc(fun.f)

	for _, name := range []string{"or1", "xor1", "and1"} {
		v := fun.values[name]
		if v.Op != OpCopy {
			t.Errorf("%s.Op = %v, want OpCopy", name, v.Op)
		}
	}
	cur := fun.values["trunc"].Args[0]
	for cur.Op == OpCopy {
		cur = cur.Args[0]
	}
	if cur != fun.values["x"] {
		t.Fatalf("trunc ultimately reads %v (%v), want x", cur, cur.Op)
	}
}

func TestLogosDemandedBitsSymmetricOrPreservesOuter(t *testing.T) {
	enableLogosKnownBits(t)
	c := testConfig(t)
	u16 := c.config.Types.UInt16

	fun := c.Fun("entry", Bloc("entry",
		Valu("mem", OpInitMem, types.TypeMem, 0, nil),
		Valu("ptr", OpArg, types.NewPtr(u16), 0, nil),
		Valu("x", OpArg, u16, 0, nil),
		Valu("mask", OpConst16, u16, int64(int16(-256)), nil), // 0xff00
		Valu("inner", OpOr16, u16, 0, nil, "x", "mask"),
		Valu("outer", OpOr16, u16, 0, nil, "inner", "mask"),
		Valu("store", OpStore, types.TypeMem, 0, u16, "ptr", "outer", "mem"),
		Ret("store"),
	))

	CheckFunc(fun.f)
	knownBits(fun.f)
	CheckFunc(fun.f)

	if inner := fun.values["inner"]; inner.Op != OpCopy || inner.Args[0] != fun.values["x"] {
		t.Fatalf("inner = %v (%v), want OpCopy(x)", inner, inner.Op)
	}
	if outer := fun.values["outer"]; outer.Op != OpOr16 {
		t.Fatalf("outer.Op = %v, want OpOr16 preserved", outer.Op)
	}
}

func TestLogosDemandedBitsAddSubHighBitsIgnored(t *testing.T) {
	enableLogosKnownBits(t)
	c := testConfig(t)
	u64 := c.config.Types.UInt64
	u8 := c.config.Types.UInt8

	fun := c.Fun("entry", Bloc("entry",
		Valu("mem", OpInitMem, types.TypeMem, 0, nil),
		Valu("ptr", OpArg, types.NewPtr(u8), 0, nil),
		Valu("x", OpArg, u64, 0, nil),
		Valu("y", OpArg, u64, 0, nil),
		Valu("z", OpArg, u64, 0, nil),
		Valu("s8", OpConst64, u64, 8, nil),
		Valu("s12", OpConst64, u64, 12, nil),
		Valu("ysh", OpLsh64x64, u64, 0, nil, "y", "s8"),
		Valu("zsh", OpLsh64x64, u64, 0, nil, "z", "s12"),
		Valu("add", OpAdd64, u64, 0, nil, "x", "ysh"),
		Valu("sub", OpSub64, u64, 0, nil, "add", "zsh"),
		Valu("trunc", OpTrunc64to8, u8, 0, nil, "sub"),
		Valu("store", OpStore, types.TypeMem, 0, u8, "ptr", "trunc", "mem"),
		Ret("store"),
	))

	CheckFunc(fun.f)
	knownBits(fun.f)
	CheckFunc(fun.f)

	for _, name := range []string{"add", "sub"} {
		if v := fun.values[name]; v.Op != OpCopy {
			t.Errorf("%s.Op = %v, want OpCopy", name, v.Op)
		}
	}
}

func TestLogosDemandedBitsNonNegativeRshToUnsigned(t *testing.T) {
	enableLogosKnownBits(t)
	c := testConfig(t)
	i64 := c.config.Types.Int64
	u64 := c.config.Types.UInt64

	fun := c.Fun("entry", Bloc("entry",
		Valu("mem", OpInitMem, types.TypeMem, 0, nil),
		Valu("ptr", OpArg, types.NewPtr(i64), 0, nil),
		Valu("x", OpArg, i64, 0, nil),
		Valu("k", OpArg, u64, 0, nil),
		Valu("posMask", OpConst64, i64, 0x7fffffffffffffff, nil),
		Valu("nonneg", OpAnd64, i64, 0, nil, "x", "posMask"),
		Valu("rsh", OpRsh64x64, i64, 0, nil, "nonneg", "k"),
		Valu("store", OpStore, types.TypeMem, 0, i64, "ptr", "rsh", "mem"),
		Ret("store"),
	))

	CheckFunc(fun.f)
	knownBits(fun.f)
	CheckFunc(fun.f)

	if got := fun.values["rsh"].Op; got != OpRsh64Ux64 {
		t.Fatalf("rsh.Op = %v, want OpRsh64Ux64", got)
	}
}

func TestLogosDemandedBitsExhaustive8BitOracle(t *testing.T) {
	// Exhaustively verify all 65,536 (x, y) 8-bit input pairs across the
	// demanded-bit rewrite identities (Or/Xor/And/Add/Sub under low-nibble mask).
	const d uint8 = 0x0f
	for x := 0; x < 256; x++ {
		for y := 0; y < 256; y++ {
			xb, yb := uint8(x), uint8(y)
			orig := ((((xb | 0x50) ^ 0xa0) & 0xbf) + (yb << 4) - (xb << 5)) & d
			rewritten := xb & d
			if orig != rewritten {
				t.Fatalf("oracle mismatch at x=%#x y=%#x: orig=%#x rewritten=%#x", xb, yb, orig, rewritten)
			}
		}
	}
}

func TestLogosLoadForwardingStoreZeroAndAliasStop(t *testing.T) {
	enableLogosKnownBits(t)

	t.Run("store-across-disjoint-field", func(t *testing.T) {
		c := testConfig(t)
		i64 := c.config.Types.Int64
		p64 := types.NewPtr(i64)

		fun := c.Fun("entry", Bloc("entry",
			Valu("mem0", OpInitMem, types.TypeMem, 0, nil),
			Valu("base", OpArg, p64, 0, nil),
			Valu("outPtr", OpArg, p64, 0, nil),
			Valu("x", OpArg, i64, 0, nil),
			Valu("y", OpArg, i64, 0, nil),
			Valu("f0", OpOffPtr, p64, 0, nil, "base"),
			Valu("f1", OpOffPtr, p64, 8, nil, "base"),
			Valu("mem1", OpStore, types.TypeMem, 0, i64, "f0", "x", "mem0"),
			Valu("mem2", OpStore, types.TypeMem, 0, i64, "f1", "y", "mem1"),
			Valu("ld", OpLoad, i64, 0, nil, "f0", "mem2"),
			Valu("mem3", OpStore, types.TypeMem, 0, i64, "outPtr", "ld", "mem2"),
			Ret("mem3"),
		))

		CheckFunc(fun.f)
		knownBits(fun.f)
		CheckFunc(fun.f)

		ld := fun.values["ld"]
		if ld.Op != OpCopy || ld.Args[0] != fun.values["x"] {
			t.Fatalf("ld = %v (%v), want OpCopy(x)", ld, ld.Op)
		}
	})

	t.Run("zero-init-forwarding", func(t *testing.T) {
		c := testConfig(t)
		i64 := c.config.Types.Int64
		p64 := types.NewPtr(i64)

		fun := c.Fun("entry", Bloc("entry",
			Valu("mem0", OpInitMem, types.TypeMem, 0, nil),
			Valu("base", OpArg, p64, 0, nil),
			Valu("outPtr", OpArg, p64, 0, nil),
			Valu("y", OpArg, i64, 0, nil),
			Valu("mem1", OpZero, types.TypeMem, 16, i64, "base", "mem0"),
			Valu("f1", OpOffPtr, p64, 8, nil, "base"),
			Valu("mem2", OpStore, types.TypeMem, 0, i64, "f1", "y", "mem1"),
			Valu("f0", OpOffPtr, p64, 0, nil, "base"),
			Valu("ld", OpLoad, i64, 0, nil, "f0", "mem2"),
			Valu("mem3", OpStore, types.TypeMem, 0, i64, "outPtr", "ld", "mem2"),
			Ret("mem3"),
		))

		CheckFunc(fun.f)
		knownBits(fun.f)
		CheckFunc(fun.f)

		ld := fun.values["ld"]
		if ld.Op != OpCopy || ld.Args[0].Op != OpConst64 || ld.Args[0].AuxInt != 0 {
			t.Fatalf("ld = %v (%v), want OpCopy(Const64 [0])", ld, ld.Op)
		}
	})

	t.Run("may-alias-stop", func(t *testing.T) {
		c := testConfig(t)
		i64 := c.config.Types.Int64
		p64 := types.NewPtr(i64)

		fun := c.Fun("entry", Bloc("entry",
			Valu("mem0", OpInitMem, types.TypeMem, 0, nil),
			Valu("ptrA", OpArg, p64, 0, nil),
			Valu("ptrB", OpArg, p64, 0, nil),
			Valu("outPtr", OpArg, p64, 0, nil),
			Valu("x", OpArg, i64, 0, nil),
			Valu("y", OpArg, i64, 0, nil),
			Valu("mem1", OpStore, types.TypeMem, 0, i64, "ptrA", "x", "mem0"),
			Valu("mem2", OpStore, types.TypeMem, 0, i64, "ptrB", "y", "mem1"),
			Valu("ld", OpLoad, i64, 0, nil, "ptrA", "mem2"),
			Valu("mem3", OpStore, types.TypeMem, 0, i64, "outPtr", "ld", "mem2"),
			Ret("mem3"),
		))

		CheckFunc(fun.f)
		knownBits(fun.f)
		CheckFunc(fun.f)

		if ld := fun.values["ld"]; ld.Op != OpLoad {
			t.Fatalf("may-alias load unexpectedly forwarded to %v (%v)", ld, ld.Op)
		}
	})
}
