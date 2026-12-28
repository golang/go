// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ssa

import (
	"cmd/compile/internal/base"
	"cmd/compile/internal/types"
	"math"
	"math/bits"
)

func logosO2Enabled() bool {
	return base.Debug.LogosO2 > 0 || base.Debug.LogosOpt > 0
}

func logosO3Enabled() bool {
	return base.Debug.LogosOpt > 0
}

func logosConstInt(f *Func, typ *types.Type, val int64) *Value {
	switch typ.Size() {
	case 1:
		return f.ConstInt8(typ, int8(val))
	case 2:
		return f.ConstInt16(typ, int16(val))
	case 4:
		return f.ConstInt32(typ, int32(val))
	case 8:
		return f.ConstInt64(typ, val)
	default:
		f.Fatalf("unexpected integer constant type: %v", typ)
		return nil
	}
}

func logosUnsignedConstShift(v *Value) (uint64, bool) {
	switch v.Op {
	case OpConst8:
		return uint64(uint8(v.AuxInt)), true
	case OpConst16:
		return uint64(uint16(v.AuxInt)), true
	case OpConst32:
		return uint64(uint32(v.AuxInt)), true
	case OpConst64:
		return uint64(v.AuxInt), true
	default:
		return 0, false
	}
}

// logosEvalConstOp directly evaluates pure scalar operations on constant SSA
// values without allocating temporary SSA values or relying on multi-step
// generic rewrites (such as narrow shifts or mod-width zero rotates).
func logosEvalConstOp(f *Func, v *Value, args ...*Value) lattice {
	switch v.Op {
	case OpNeg8, OpNeg16, OpNeg32, OpNeg64:
		return lattice{constant, logosConstInt(f, v.Type, -args[0].AuxInt)}
	case OpCom8, OpCom16, OpCom32, OpCom64:
		return lattice{constant, logosConstInt(f, v.Type, ^args[0].AuxInt)}
	case OpNot:
		return lattice{constant, f.ConstBool(v.Type, args[0].AuxInt == 0)}
	case OpCvtBoolToUint8:
		var b int8
		if args[0].AuxInt != 0 {
			b = 1
		}
		return lattice{constant, f.ConstInt8(v.Type, b)}
	case OpTrunc16to8, OpTrunc32to8, OpTrunc64to8,
		OpTrunc32to16, OpTrunc64to16, OpTrunc64to32:
		return lattice{constant, logosConstInt(f, v.Type, args[0].AuxInt)}
	case OpZeroExt8to16, OpZeroExt8to32, OpZeroExt8to64:
		return lattice{constant, logosConstInt(f, v.Type, int64(uint8(args[0].AuxInt)))}
	case OpZeroExt16to32, OpZeroExt16to64:
		return lattice{constant, logosConstInt(f, v.Type, int64(uint16(args[0].AuxInt)))}
	case OpZeroExt32to64:
		return lattice{constant, logosConstInt(f, v.Type, int64(uint32(args[0].AuxInt)))}
	case OpSignExt8to16, OpSignExt8to32, OpSignExt8to64:
		return lattice{constant, logosConstInt(f, v.Type, int64(int8(args[0].AuxInt)))}
	case OpSignExt16to32, OpSignExt16to64:
		return lattice{constant, logosConstInt(f, v.Type, int64(int16(args[0].AuxInt)))}
	case OpSignExt32to64:
		return lattice{constant, logosConstInt(f, v.Type, int64(int32(args[0].AuxInt)))}

	case OpBitLen8:
		return lattice{constant, logosConstInt(f, v.Type, int64(bits.Len8(uint8(args[0].AuxInt))))}
	case OpBitLen16:
		return lattice{constant, logosConstInt(f, v.Type, int64(bits.Len16(uint16(args[0].AuxInt))))}
	case OpBitLen32:
		return lattice{constant, logosConstInt(f, v.Type, int64(bits.Len32(uint32(args[0].AuxInt))))}
	case OpBitLen64:
		return lattice{constant, logosConstInt(f, v.Type, int64(bits.Len64(uint64(args[0].AuxInt))))}

	case OpPopCount8:
		return lattice{constant, logosConstInt(f, v.Type, int64(bits.OnesCount8(uint8(args[0].AuxInt))))}
	case OpPopCount16:
		return lattice{constant, logosConstInt(f, v.Type, int64(bits.OnesCount16(uint16(args[0].AuxInt))))}
	case OpPopCount32:
		return lattice{constant, logosConstInt(f, v.Type, int64(bits.OnesCount32(uint32(args[0].AuxInt))))}
	case OpPopCount64:
		return lattice{constant, logosConstInt(f, v.Type, int64(bits.OnesCount64(uint64(args[0].AuxInt))))}

	case OpCtz8:
		return lattice{constant, logosConstInt(f, v.Type, int64(bits.TrailingZeros8(uint8(args[0].AuxInt))))}
	case OpCtz16:
		return lattice{constant, logosConstInt(f, v.Type, int64(bits.TrailingZeros16(uint16(args[0].AuxInt))))}
	case OpCtz32:
		return lattice{constant, logosConstInt(f, v.Type, int64(bits.TrailingZeros32(uint32(args[0].AuxInt))))}
	case OpCtz64:
		return lattice{constant, logosConstInt(f, v.Type, int64(bits.TrailingZeros64(uint64(args[0].AuxInt))))}

	case OpCtz8NonZero:
		x := uint8(args[0].AuxInt)
		if x == 0 {
			return lattice{bottom, nil}
		}
		return lattice{constant, logosConstInt(f, v.Type, int64(bits.TrailingZeros8(x)))}
	case OpCtz16NonZero:
		x := uint16(args[0].AuxInt)
		if x == 0 {
			return lattice{bottom, nil}
		}
		return lattice{constant, logosConstInt(f, v.Type, int64(bits.TrailingZeros16(x)))}
	case OpCtz32NonZero:
		x := uint32(args[0].AuxInt)
		if x == 0 {
			return lattice{bottom, nil}
		}
		return lattice{constant, logosConstInt(f, v.Type, int64(bits.TrailingZeros32(x)))}
	case OpCtz64NonZero:
		x := uint64(args[0].AuxInt)
		if x == 0 {
			return lattice{bottom, nil}
		}
		return lattice{constant, logosConstInt(f, v.Type, int64(bits.TrailingZeros64(x)))}

	case OpBswap16, OpBswap32, OpBswap64:
		val, _ := logosBswap(v.Op, args[0].AuxInt)
		return lattice{constant, logosConstInt(f, v.Type, val)}

	case OpRotateLeft8:
		k := int(args[1].AuxInt & 7)
		return lattice{constant, logosConstInt(f, v.Type, int64(bits.RotateLeft8(uint8(args[0].AuxInt), k)))}
	case OpRotateLeft16:
		k := int(args[1].AuxInt & 15)
		return lattice{constant, logosConstInt(f, v.Type, int64(bits.RotateLeft16(uint16(args[0].AuxInt), k)))}
	case OpRotateLeft32:
		k := int(args[1].AuxInt & 31)
		return lattice{constant, logosConstInt(f, v.Type, int64(bits.RotateLeft32(uint32(args[0].AuxInt), k)))}
	case OpRotateLeft64:
		k := int(args[1].AuxInt & 63)
		return lattice{constant, logosConstInt(f, v.Type, int64(bits.RotateLeft64(uint64(args[0].AuxInt), k)))}

	case OpNeq8:
		return lattice{constant, f.ConstBool(v.Type, int8(args[0].AuxInt) != int8(args[1].AuxInt))}
	case OpNeq16:
		return lattice{constant, f.ConstBool(v.Type, int16(args[0].AuxInt) != int16(args[1].AuxInt))}
	case OpNeq32:
		return lattice{constant, f.ConstBool(v.Type, int32(args[0].AuxInt) != int32(args[1].AuxInt))}
	case OpNeq64:
		return lattice{constant, f.ConstBool(v.Type, args[0].AuxInt != args[1].AuxInt)}
	case OpNeq32F:
		a := float32(math.Float64frombits(uint64(args[0].AuxInt)))
		b := float32(math.Float64frombits(uint64(args[1].AuxInt)))
		return lattice{constant, f.ConstBool(v.Type, a != b)}
	case OpNeq64F:
		a := math.Float64frombits(uint64(args[0].AuxInt))
		b := math.Float64frombits(uint64(args[1].AuxInt))
		return lattice{constant, f.ConstBool(v.Type, a != b)}

	case OpLsh8x8, OpLsh8x16, OpLsh8x32, OpLsh8x64:
		sh, ok := logosUnsignedConstShift(args[1])
		if !ok {
			return lattice{bottom, nil}
		}
		var out uint8
		if sh < 8 {
			out = uint8(args[0].AuxInt) << sh
		}
		return lattice{constant, logosConstInt(f, v.Type, int64(out))}
	case OpLsh16x8, OpLsh16x16, OpLsh16x32, OpLsh16x64:
		sh, ok := logosUnsignedConstShift(args[1])
		if !ok {
			return lattice{bottom, nil}
		}
		var out uint16
		if sh < 16 {
			out = uint16(args[0].AuxInt) << sh
		}
		return lattice{constant, logosConstInt(f, v.Type, int64(out))}
	case OpLsh32x8, OpLsh32x16, OpLsh32x32, OpLsh32x64:
		sh, ok := logosUnsignedConstShift(args[1])
		if !ok {
			return lattice{bottom, nil}
		}
		var out uint32
		if sh < 32 {
			out = uint32(args[0].AuxInt) << sh
		}
		return lattice{constant, logosConstInt(f, v.Type, int64(out))}
	case OpLsh64x8, OpLsh64x16, OpLsh64x32, OpLsh64x64:
		sh, ok := logosUnsignedConstShift(args[1])
		if !ok {
			return lattice{bottom, nil}
		}
		var out uint64
		if sh < 64 {
			out = uint64(args[0].AuxInt) << sh
		}
		return lattice{constant, logosConstInt(f, v.Type, int64(out))}

	case OpRsh8Ux8, OpRsh8Ux16, OpRsh8Ux32, OpRsh8Ux64:
		sh, ok := logosUnsignedConstShift(args[1])
		if !ok {
			return lattice{bottom, nil}
		}
		var out uint8
		if sh < 8 {
			out = uint8(args[0].AuxInt) >> sh
		}
		return lattice{constant, logosConstInt(f, v.Type, int64(out))}
	case OpRsh16Ux8, OpRsh16Ux16, OpRsh16Ux32, OpRsh16Ux64:
		sh, ok := logosUnsignedConstShift(args[1])
		if !ok {
			return lattice{bottom, nil}
		}
		var out uint16
		if sh < 16 {
			out = uint16(args[0].AuxInt) >> sh
		}
		return lattice{constant, logosConstInt(f, v.Type, int64(out))}
	case OpRsh32Ux8, OpRsh32Ux16, OpRsh32Ux32, OpRsh32Ux64:
		sh, ok := logosUnsignedConstShift(args[1])
		if !ok {
			return lattice{bottom, nil}
		}
		var out uint32
		if sh < 32 {
			out = uint32(args[0].AuxInt) >> sh
		}
		return lattice{constant, logosConstInt(f, v.Type, int64(out))}
	case OpRsh64Ux8, OpRsh64Ux16, OpRsh64Ux32, OpRsh64Ux64:
		sh, ok := logosUnsignedConstShift(args[1])
		if !ok {
			return lattice{bottom, nil}
		}
		var out uint64
		if sh < 64 {
			out = uint64(args[0].AuxInt) >> sh
		}
		return lattice{constant, logosConstInt(f, v.Type, int64(out))}

	case OpRsh8x8, OpRsh8x16, OpRsh8x32, OpRsh8x64:
		sh, ok := logosUnsignedConstShift(args[1])
		if !ok {
			return lattice{bottom, nil}
		}
		if sh >= 8 {
			sh = 7
		}
		return lattice{constant, logosConstInt(f, v.Type, int64(int8(args[0].AuxInt)>>sh))}
	case OpRsh16x8, OpRsh16x16, OpRsh16x32, OpRsh16x64:
		sh, ok := logosUnsignedConstShift(args[1])
		if !ok {
			return lattice{bottom, nil}
		}
		if sh >= 16 {
			sh = 15
		}
		return lattice{constant, logosConstInt(f, v.Type, int64(int16(args[0].AuxInt)>>sh))}
	case OpRsh32x8, OpRsh32x16, OpRsh32x32, OpRsh32x64:
		sh, ok := logosUnsignedConstShift(args[1])
		if !ok {
			return lattice{bottom, nil}
		}
		if sh >= 32 {
			sh = 31
		}
		return lattice{constant, logosConstInt(f, v.Type, int64(int32(args[0].AuxInt)>>sh))}
	case OpRsh64x8, OpRsh64x16, OpRsh64x32, OpRsh64x64:
		sh, ok := logosUnsignedConstShift(args[1])
		if !ok {
			return lattice{bottom, nil}
		}
		if sh >= 64 {
			sh = 63
		}
		return lattice{constant, logosConstInt(f, v.Type, args[0].AuxInt>>sh)}
	}
	return computeLattice(f, v, args...)
}
