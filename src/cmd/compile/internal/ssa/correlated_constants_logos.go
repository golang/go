// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ssa

const (
	logosCorrelatedMaxPredecessors = 8
	logosCorrelatedMaxDAGDepth     = 4
)

// logosCorrelatedConstants folds an integer or Boolean operation when it has
// the same constant result on every incoming edge. Valid SSA aligns the
// arguments of same-block phis by predecessor, so their values must be paired
// by that index. Evaluating their independent sets of possible values would
// lose this fact.
//
// Pure non-dividing scalar expressions up to logosCorrelatedMaxDAGDepth hops
// above same-block phis (including OpCondSelect) are evaluated per incoming
// edge; loops and cross-block phis are never unfolded.
func logosCorrelatedConstants(f *Func) {
	if !logosO3Enabled() {
		return
	}
	for _, b := range f.Blocks {
		if len(b.Preds) < 2 || len(b.Preds) > logosCorrelatedMaxPredecessors {
			continue
		}
	values:
		for _, v := range b.Values {
			if !logosCorrelatedCandidateRoot(v) || !logosHasSameBlockPhi(v, b, logosCorrelatedMaxDAGDepth) {
				continue
			}
			var result lattice
			for i := range b.Preds {
				folded := logosCorrelatedEvalEdge(f, v, b, i, logosCorrelatedMaxDAGDepth)
				if folded.tag != constant || (i != 0 && !equals(result, folded)) {
					continue values
				}
				result = folded
			}
			v.reset(result.val.Op)
			v.AuxInt = result.val.AuxInt
			if f.pass.debug > 0 {
				f.Warnl(v.Pos, "correlated constant %v: %v", v, v.AuxInt)
			}
		}
	}
}

func logosCorrelatedCandidateRoot(v *Value) bool {
	if logosCorrelatedUnaryOp(v.Op) || logosCorrelatedOp(v.Op) {
		return true
	}
	return v.Op == OpCondSelect && (v.Type.IsInteger() || v.Type.IsBoolean())
}

func logosHasSameBlockPhi(v *Value, b *Block, depth int) bool {
	for v.Op == OpCopy && depth > 0 {
		v = v.Args[0]
		depth--
	}
	if v.Op == OpPhi {
		return v.Block == b
	}
	if v.Block != b || depth <= 0 || !logosCorrelatedCandidateRoot(v) {
		return false
	}
	for _, a := range v.Args {
		if logosHasSameBlockPhi(a, b, depth-1) {
			return true
		}
	}
	return false
}

func logosCorrelatedConstLeaf(v *Value) *Value {
	for hops := 0; hops < logosCorrelatedMaxDAGDepth && v.Op == OpCopy; hops++ {
		v = v.Args[0]
	}
	switch v.Op {
	case OpConst8, OpConst16, OpConst32, OpConst64, OpConstBool:
		return v
	default:
		return nil
	}
}

func logosCorrelatedEvalEdge(f *Func, v *Value, b *Block, predecessor, depth int) lattice {
	if c := logosCorrelatedConstLeaf(v); c != nil {
		return lattice{constant, c}
	}
	for v.Op == OpCopy && depth > 0 {
		v = v.Args[0]
		depth--
		if c := logosCorrelatedConstLeaf(v); c != nil {
			return lattice{constant, c}
		}
	}
	if v.Op == OpPhi {
		if v.Block != b {
			return lattice{bottom, nil}
		}
		if c := logosCorrelatedConstLeaf(v.Args[predecessor]); c != nil {
			return lattice{constant, c}
		}
		return lattice{bottom, nil}
	}
	if v.Block != b || depth <= 0 {
		return lattice{bottom, nil}
	}
	if logosCorrelatedUnaryOp(v.Op) {
		x := logosCorrelatedEvalEdge(f, v.Args[0], b, predecessor, depth-1)
		if x.tag != constant {
			return lattice{bottom, nil}
		}
		return logosEvalConstOp(f, v, x.val)
	}
	if logosCorrelatedOp(v.Op) {
		x := logosCorrelatedEvalEdge(f, v.Args[0], b, predecessor, depth-1)
		if x.tag != constant {
			return lattice{bottom, nil}
		}
		y := logosCorrelatedEvalEdge(f, v.Args[1], b, predecessor, depth-1)
		if y.tag != constant {
			return lattice{bottom, nil}
		}
		return logosEvalConstOp(f, v, x.val, y.val)
	}
	if v.Op == OpCondSelect && (v.Type.IsInteger() || v.Type.IsBoolean()) {
		cond := logosCorrelatedEvalEdge(f, v.Args[2], b, predecessor, depth-1)
		if cond.tag != constant || cond.val.Op != OpConstBool {
			return lattice{bottom, nil}
		}
		if cond.val.AuxInt != 0 {
			return logosCorrelatedEvalEdge(f, v.Args[0], b, predecessor, depth-1)
		}
		return logosCorrelatedEvalEdge(f, v.Args[1], b, predecessor, depth-1)
	}
	return lattice{bottom, nil}
}

func logosCorrelatedUnaryOp(op Op) bool {
	switch op {
	case OpNeg8, OpNeg16, OpNeg32, OpNeg64,
		OpCom8, OpCom16, OpCom32, OpCom64,
		OpNot, OpCvtBoolToUint8,
		OpTrunc16to8, OpTrunc32to8, OpTrunc64to8,
		OpTrunc32to16, OpTrunc64to16, OpTrunc64to32,
		OpZeroExt8to16, OpZeroExt8to32, OpZeroExt8to64,
		OpZeroExt16to32, OpZeroExt16to64, OpZeroExt32to64,
		OpSignExt8to16, OpSignExt8to32, OpSignExt8to64,
		OpSignExt16to32, OpSignExt16to64, OpSignExt32to64,
		OpBitLen8, OpBitLen16, OpBitLen32, OpBitLen64,
		OpPopCount8, OpPopCount16, OpPopCount32, OpPopCount64,
		OpCtz8, OpCtz16, OpCtz32, OpCtz64,
		OpCtz8NonZero, OpCtz16NonZero, OpCtz32NonZero, OpCtz64NonZero,
		OpBswap16, OpBswap32, OpBswap64:
		return true
	default:
		return false
	}
}

func logosCorrelatedOp(op Op) bool {
	switch op {
	case OpAdd8, OpAdd16, OpAdd32, OpAdd64,
		OpSub8, OpSub16, OpSub32, OpSub64,
		OpMul8, OpMul16, OpMul32, OpMul64,
		OpAnd8, OpAnd16, OpAnd32, OpAnd64, OpAndB,
		OpOr8, OpOr16, OpOr32, OpOr64, OpOrB,
		OpXor8, OpXor16, OpXor32, OpXor64,
		OpEq8, OpEq16, OpEq32, OpEq64, OpEqB,
		OpNeq8, OpNeq16, OpNeq32, OpNeq64, OpNeqB,
		OpLess8, OpLess16, OpLess32, OpLess64,
		OpLess8U, OpLess16U, OpLess32U, OpLess64U,
		OpLeq8, OpLeq16, OpLeq32, OpLeq64,
		OpLeq8U, OpLeq16U, OpLeq32U, OpLeq64U,
		OpRotateLeft8, OpRotateLeft16, OpRotateLeft32, OpRotateLeft64,
		OpLsh8x8, OpLsh8x16, OpLsh8x32, OpLsh8x64,
		OpLsh16x8, OpLsh16x16, OpLsh16x32, OpLsh16x64,
		OpLsh32x8, OpLsh32x16, OpLsh32x32, OpLsh32x64,
		OpLsh64x8, OpLsh64x16, OpLsh64x32, OpLsh64x64,
		OpRsh8Ux8, OpRsh8Ux16, OpRsh8Ux32, OpRsh8Ux64,
		OpRsh16Ux8, OpRsh16Ux16, OpRsh16Ux32, OpRsh16Ux64,
		OpRsh32Ux8, OpRsh32Ux16, OpRsh32Ux32, OpRsh32Ux64,
		OpRsh64Ux8, OpRsh64Ux16, OpRsh64Ux32, OpRsh64Ux64,
		OpRsh8x8, OpRsh8x16, OpRsh8x32, OpRsh8x64,
		OpRsh16x8, OpRsh16x16, OpRsh16x32, OpRsh16x64,
		OpRsh32x8, OpRsh32x16, OpRsh32x32, OpRsh32x64,
		OpRsh64x8, OpRsh64x16, OpRsh64x32, OpRsh64x64:
		return true
	default:
		return false
	}
}
