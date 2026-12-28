// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ssa

// logosSCCPPossibleConst admits only pure scalar operations. Constants become
// visible after the final generic rewrite pass when SCCP removes infeasible
// edges, so these operations must participate in its def-use worklist too.
func logosSCCPPossibleConst(v *Value) bool {
	if !logosO2Enabled() {
		return false
	}
	switch v.Op {
	case OpBitLen8, OpBitLen16, OpBitLen32, OpBitLen64,
		OpPopCount8, OpPopCount16, OpPopCount32, OpPopCount64,
		OpCtz8NonZero, OpCtz16NonZero, OpCtz32NonZero, OpCtz64NonZero,
		OpBswap16, OpBswap32, OpBswap64,
		OpRotateLeft8, OpRotateLeft16, OpRotateLeft32, OpRotateLeft64,
		OpNeq8, OpNeq16, OpNeq32, OpNeq64, OpNeq32F, OpNeq64F,
		OpLsh64x32, OpLsh64x16, OpLsh64x8,
		OpLsh32x32, OpLsh32x16, OpLsh32x8,
		OpLsh16x32, OpLsh16x16, OpLsh16x8,
		OpLsh8x32, OpLsh8x16, OpLsh8x8,
		OpRsh64x32, OpRsh64x16, OpRsh64x8,
		OpRsh32x32, OpRsh32x16, OpRsh32x8,
		OpRsh16x32, OpRsh16x16, OpRsh16x8,
		OpRsh8x32, OpRsh8x16, OpRsh8x8,
		OpRsh64Ux32, OpRsh64Ux16, OpRsh64Ux8,
		OpRsh32Ux32, OpRsh32Ux16, OpRsh32Ux8,
		OpRsh16Ux32, OpRsh16Ux16, OpRsh16Ux8,
		OpRsh8Ux32, OpRsh8Ux16, OpRsh8Ux8,
		OpAndB, OpOrB:
		return true
	case OpCondSelect:
		return v.Type.IsInteger() || v.Type.IsBoolean()
	default:
		return false
	}
}

// logosSCCPLattice extends the existing lattice without changing the function.
// Every transfer is monotone: operands can move from top to a constant and
// then to bottom, including when a newly reachable loop edge changes a phi.
func (t *worklist) logosSCCPLattice(v *Value) lattice {
	switch v.Op {
	case OpBitLen8, OpBitLen16, OpBitLen32, OpBitLen64,
		OpPopCount8, OpPopCount16, OpPopCount32, OpPopCount64,
		OpCtz8NonZero, OpCtz16NonZero, OpCtz32NonZero, OpCtz64NonZero,
		OpBswap16, OpBswap32, OpBswap64:
		x := t.getLatticeCell(v.Args[0])
		if x.tag == constant {
			return logosEvalConstOp(t.f, v, x.val)
		}
		return lattice{x.tag, nil}
	case OpRotateLeft8, OpRotateLeft16, OpRotateLeft32, OpRotateLeft64,
		OpNeq8, OpNeq16, OpNeq32, OpNeq64, OpNeq32F, OpNeq64F,
		OpLsh64x32, OpLsh64x16, OpLsh64x8,
		OpLsh32x32, OpLsh32x16, OpLsh32x8,
		OpLsh16x32, OpLsh16x16, OpLsh16x8,
		OpLsh8x32, OpLsh8x16, OpLsh8x8,
		OpRsh64x32, OpRsh64x16, OpRsh64x8,
		OpRsh32x32, OpRsh32x16, OpRsh32x8,
		OpRsh16x32, OpRsh16x16, OpRsh16x8,
		OpRsh8x32, OpRsh8x16, OpRsh8x8,
		OpRsh64Ux32, OpRsh64Ux16, OpRsh64Ux8,
		OpRsh32Ux32, OpRsh32Ux16, OpRsh32Ux8,
		OpRsh16Ux32, OpRsh16Ux16, OpRsh16Ux8,
		OpRsh8Ux32, OpRsh8Ux16, OpRsh8Ux8:
		x := t.getLatticeCell(v.Args[0])
		y := t.getLatticeCell(v.Args[1])
		if x.tag == constant && y.tag == constant {
			return logosEvalConstOp(t.f, v, x.val, y.val)
		}
		if x.tag == bottom || y.tag == bottom {
			return lattice{bottom, nil}
		}
		return lattice{top, nil}
	case OpCondSelect:
		condition := t.getLatticeCell(v.Args[2])
		if condition.tag == top {
			// Waiting preserves monotonicity even if an arm changes before
			// the condition is visited. The condition's uses reschedule us.
			return lattice{top, nil}
		}
		if condition.tag == constant {
			if condition.val.AuxInt != 0 {
				return t.getLatticeCell(v.Args[0])
			}
			return t.getLatticeCell(v.Args[1])
		}
		// An unknown condition can select either arm. Meet their lattices
		// with the same optimistic rules as a phi over executable edges.
		x := t.getLatticeCell(v.Args[0])
		y := t.getLatticeCell(v.Args[1])
		if x.tag == top {
			return y
		}
		if y.tag == top || equals(x, y) {
			return x
		}
		return lattice{bottom, nil}
	case OpAndB, OpOrB:
		x := t.getLatticeCell(v.Args[0])
		y := t.getLatticeCell(v.Args[1])
		if x.tag == top || y.tag == top {
			// Check top before controlling constants: returning a constant
			// here could otherwise move back to top when a loop phi changes.
			return lattice{top, nil}
		}
		identity := int64(1)
		if v.Op == OpOrB {
			identity = 0
		}
		if x.tag == constant {
			if x.val.AuxInt != identity {
				return x
			}
			return y
		}
		if y.tag == constant {
			if y.val.AuxInt != identity {
				return y
			}
			return x
		}
	}
	return lattice{bottom, nil}
}

// logosSCCPBinaryFallback handles partial-constant binary lattice transfers
// with strict top-first monotonicity for absorbing integer operators.
func (t *worklist) logosSCCPBinaryFallback(val *Value, lt1, lt2 lattice) lattice {
	if logosO2Enabled() {
		switch val.Op {
		case OpAnd8, OpAnd16, OpAnd32, OpAnd64,
			OpMul8, OpMul16, OpMul32, OpMul64:
			if lt1.tag == top || lt2.tag == top {
				return lattice{top, nil}
			}
			width := uint(val.Type.Size() * 8)
			if width == 0 || width > 64 {
				return lattice{bottom, nil}
			}
			mask := ^uint64(0) >> (64 - width)
			if (lt1.tag == constant && uint64(lt1.val.AuxInt)&mask == 0) ||
				(lt2.tag == constant && uint64(lt2.val.AuxInt)&mask == 0) {
				return lattice{constant, logosConstInt(t.f, val.Type, 0)}
			}
			return lattice{bottom, nil}
		case OpOr8, OpOr16, OpOr32, OpOr64:
			if lt1.tag == top || lt2.tag == top {
				return lattice{top, nil}
			}
			width := uint(val.Type.Size() * 8)
			if width == 0 || width > 64 {
				return lattice{bottom, nil}
			}
			mask := ^uint64(0) >> (64 - width)
			if (lt1.tag == constant && uint64(lt1.val.AuxInt)&mask == mask) ||
				(lt2.tag == constant && uint64(lt2.val.AuxInt)&mask == mask) {
				return lattice{constant, logosConstInt(t.f, val.Type, -1)}
			}
			return lattice{bottom, nil}
		}
	}
	if lt1.tag == bottom || lt2.tag == bottom {
		return lattice{bottom, nil}
	}
	return lattice{top, nil}
}
