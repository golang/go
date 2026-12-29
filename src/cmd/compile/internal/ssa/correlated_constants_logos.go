// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ssa

import (
	"cmd/compile/internal/types"
	"math/bits"
	"sync"
)

const (
	logosCorrelatedMaxPredecessors = 8
	logosCorrelatedMaxDAGDepth     = 4
	logosCorrelatedStackBlockVals  = 64
	logosCorrelatedStackHashSlots  = 128 // power of two >= 2 * logosCorrelatedStackBlockVals
)

var correlatedMemoPool sync.Pool

type correlatedConst struct {
	op  Op
	aux int64
	ok  bool
}

type correlatedPhiMemo struct {
	epoch        uint32
	minTrueDepth uint8
	maxFailDepth uint8
}

type correlatedEvalMemo struct {
	epoch        uint32
	op           Op
	minOkDepth   uint8
	maxFailDepth uint8
	aux          int64
}

type correlatedHashSlot struct {
	epoch uint32
	id    ID
	idx   int32
}

type correlatedMemoState struct {
	phiStack  [logosCorrelatedStackBlockVals]correlatedPhiMemo
	evalStack [logosCorrelatedStackBlockVals * logosCorrelatedMaxPredecessors]correlatedEvalMemo
	hashStack [logosCorrelatedStackHashSlots]correlatedHashSlot

	valIdx     []int32
	phiMemo    []correlatedPhiMemo
	evalMemo   []correlatedEvalMemo
	useHash    bool
	blockEpoch uint32
	phiEpoch   uint32
	evalEpoch  uint32
	blockVals  int
}

func (m *correlatedMemoState) bumpBlockEpoch() {
	m.blockEpoch++
	if m.blockEpoch == 0 {
		clear(m.hashStack[:])
		m.blockEpoch = 1
	}
}

func (m *correlatedMemoState) bumpPhiEpoch() {
	m.phiEpoch++
	if m.phiEpoch == 0 {
		clear(m.phiMemo)
		m.phiEpoch = 1
	}
}

func (m *correlatedMemoState) bumpEvalEpoch() {
	m.evalEpoch++
	if m.evalEpoch == 0 {
		clear(m.evalMemo)
		m.evalEpoch = 1
	}
}

func (m *correlatedMemoState) prepareBlock(f *Func, b *Block) {
	nb := len(b.Values)
	m.blockVals = nb
	if nb <= logosCorrelatedStackBlockVals {
		m.useHash = true
		m.bumpBlockEpoch()
		mask := uint32(logosCorrelatedStackHashSlots - 1)
		for i, v := range b.Values {
			slot := (uint32(v.ID) * 2654435761) & mask
			for m.hashStack[slot].epoch == m.blockEpoch {
				slot = (slot + 1) & mask
			}
			m.hashStack[slot] = correlatedHashSlot{
				epoch: m.blockEpoch,
				id:    v.ID,
				idx:   int32(i),
			}
		}
		m.phiMemo = m.phiStack[:nb]
		m.evalMemo = m.evalStack[:len(b.Preds)*nb]
	} else {
		m.useHash = false
		numVals := f.NumValues()
		if cap(m.valIdx) < numVals {
			m.valIdx = make([]int32, numVals)
		} else {
			m.valIdx = m.valIdx[:numVals]
		}
		for i, v := range b.Values {
			if int(v.ID) < len(m.valIdx) {
				m.valIdx[v.ID] = int32(i)
			}
		}
		if cap(m.phiMemo) < nb {
			m.phiMemo = make([]correlatedPhiMemo, nb)
		} else {
			m.phiMemo = m.phiMemo[:nb]
		}
		needEval := len(b.Preds) * nb
		if cap(m.evalMemo) < needEval {
			m.evalMemo = make([]correlatedEvalMemo, needEval)
		} else {
			m.evalMemo = m.evalMemo[:needEval]
		}
	}
	m.bumpPhiEpoch()
	m.bumpEvalEpoch()
}

func (m *correlatedMemoState) indexInBlock(v *Value, b *Block) (int, bool) {
	if m.useHash {
		mask := uint32(logosCorrelatedStackHashSlots - 1)
		slot := (uint32(v.ID) * 2654435761) & mask
		for m.hashStack[slot].epoch == m.blockEpoch {
			if m.hashStack[slot].id == v.ID {
				idx := int(m.hashStack[slot].idx)
				return idx, idx >= 0 && idx < m.blockVals && idx < len(b.Values) && b.Values[idx] == v
			}
			slot = (slot + 1) & mask
		}
		return 0, false
	}
	if int(v.ID) >= len(m.valIdx) {
		return 0, false
	}
	idx := int(m.valIdx[v.ID])
	if idx < 0 || idx >= m.blockVals || idx >= len(b.Values) || b.Values[idx] != v {
		return 0, false
	}
	return idx, true
}

// logosCorrelatedConstants folds an integer or Boolean operation when it has
// the same constant result on every incoming edge. Valid SSA aligns the
// arguments of same-block phis by predecessor, so their values must be paired
// by that index. Evaluating their independent sets of possible values would
// lose this fact.
//
// Pure non-dividing scalar expressions up to logosCorrelatedMaxDAGDepth hops
// above same-block phis (including OpCondSelect) are evaluated per incoming
// edge without allocating intermediate SSA values; loops and cross-block phis
// are never unfolded.
func logosCorrelatedConstants(f *Func) {
	if !logosO3Enabled() {
		return
	}
	var state *correlatedMemoState
	defer func() {
		if state != nil {
			correlatedMemoPool.Put(state)
		}
	}()
	for _, b := range f.Blocks {
		if len(b.Preds) < 2 || len(b.Preds) > logosCorrelatedMaxPredecessors {
			continue
		}
		hasCandidate := false
		for _, v := range b.Values {
			if logosCorrelatedCandidateRoot(v) {
				hasCandidate = true
				break
			}
		}
		if !hasCandidate {
			continue
		}
		if state == nil {
			if pooled := correlatedMemoPool.Get(); pooled != nil {
				state = pooled.(*correlatedMemoState)
			} else {
				state = new(correlatedMemoState)
			}
		}
		state.prepareBlock(f, b)
	values:
		for _, v := range b.Values {
			if !logosCorrelatedCandidateRoot(v) || !logosHasSameBlockPhiMemo(v, b, logosCorrelatedMaxDAGDepth, state) {
				continue
			}
			var result correlatedConst
			for i := range b.Preds {
				folded := logosCorrelatedEvalEdgeConst(v, b, i, logosCorrelatedMaxDAGDepth, state)
				if !folded.ok || (i != 0 && (folded.op != result.op || folded.aux != result.aux)) {
					continue values
				}
				result = folded
			}
			v.reset(result.op)
			v.AuxInt = result.aux
			state.bumpPhiEpoch()
			state.bumpEvalEpoch()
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
	return logosHasSameBlockPhiMemo(v, b, depth, nil)
}

func logosHasSameBlockPhiMemo(v *Value, b *Block, depth int, state *correlatedMemoState) bool {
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
	var pm *correlatedPhiMemo
	if state != nil {
		if idx, ok := state.indexInBlock(v, b); ok {
			pm = &state.phiMemo[idx]
			if pm.epoch == state.phiEpoch {
				if pm.minTrueDepth != 0 && int(pm.minTrueDepth) <= depth {
					return true
				}
				if int(pm.maxFailDepth) >= depth {
					return false
				}
			}
		}
	}
	found := false
	for _, a := range v.Args {
		if logosHasSameBlockPhiMemo(a, b, depth-1, state) {
			found = true
			break
		}
	}
	if pm != nil {
		if pm.epoch != state.phiEpoch {
			*pm = correlatedPhiMemo{epoch: state.phiEpoch}
		}
		if found {
			if pm.minTrueDepth == 0 || uint8(depth) < pm.minTrueDepth {
				pm.minTrueDepth = uint8(depth)
			}
		} else if uint8(depth) > pm.maxFailDepth {
			pm.maxFailDepth = uint8(depth)
		}
	}
	return found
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
	c := logosCorrelatedEvalEdgeConst(v, b, predecessor, depth, nil)
	if !c.ok {
		return lattice{bottom, nil}
	}
	if c.op == OpConstBool {
		return lattice{constant, f.ConstBool(v.Type, c.aux != 0)}
	}
	return lattice{constant, logosConstInt(f, v.Type, c.aux)}
}

func logosCorrelatedIntConst(typ *types.Type, val int64) correlatedConst {
	switch typ.Size() {
	case 1:
		return correlatedConst{op: OpConst8, aux: int64(int8(val)), ok: true}
	case 2:
		return correlatedConst{op: OpConst16, aux: int64(int16(val)), ok: true}
	case 4:
		return correlatedConst{op: OpConst32, aux: int64(int32(val)), ok: true}
	case 8:
		return correlatedConst{op: OpConst64, aux: val, ok: true}
	default:
		return correlatedConst{}
	}
}

func logosCorrelatedBoolConst(c bool) correlatedConst {
	if c {
		return correlatedConst{op: OpConstBool, aux: 1, ok: true}
	}
	return correlatedConst{op: OpConstBool, aux: 0, ok: true}
}

func logosCorrelatedUnsignedShift(c correlatedConst) (uint64, bool) {
	switch c.op {
	case OpConst8:
		return uint64(uint8(c.aux)), true
	case OpConst16:
		return uint64(uint16(c.aux)), true
	case OpConst32:
		return uint64(uint32(c.aux)), true
	case OpConst64:
		return uint64(c.aux), true
	default:
		return 0, false
	}
}

func logosEvalCorrelatedUnary(v *Value, x correlatedConst) correlatedConst {
	a := x.aux
	switch v.Op {
	case OpNeg8, OpNeg16, OpNeg32, OpNeg64:
		return logosCorrelatedIntConst(v.Type, -a)
	case OpCom8, OpCom16, OpCom32, OpCom64:
		return logosCorrelatedIntConst(v.Type, ^a)
	case OpNot:
		return logosCorrelatedBoolConst(a == 0)
	case OpCvtBoolToUint8:
		if a != 0 {
			return correlatedConst{op: OpConst8, aux: 1, ok: true}
		}
		return correlatedConst{op: OpConst8, aux: 0, ok: true}
	case OpTrunc16to8, OpTrunc32to8, OpTrunc64to8,
		OpTrunc32to16, OpTrunc64to16, OpTrunc64to32:
		return logosCorrelatedIntConst(v.Type, a)
	case OpZeroExt8to16, OpZeroExt8to32, OpZeroExt8to64:
		return logosCorrelatedIntConst(v.Type, int64(uint8(a)))
	case OpZeroExt16to32, OpZeroExt16to64:
		return logosCorrelatedIntConst(v.Type, int64(uint16(a)))
	case OpZeroExt32to64:
		return logosCorrelatedIntConst(v.Type, int64(uint32(a)))
	case OpSignExt8to16, OpSignExt8to32, OpSignExt8to64:
		return logosCorrelatedIntConst(v.Type, int64(int8(a)))
	case OpSignExt16to32, OpSignExt16to64:
		return logosCorrelatedIntConst(v.Type, int64(int16(a)))
	case OpSignExt32to64:
		return logosCorrelatedIntConst(v.Type, int64(int32(a)))
	case OpBitLen8:
		return logosCorrelatedIntConst(v.Type, int64(bits.Len8(uint8(a))))
	case OpBitLen16:
		return logosCorrelatedIntConst(v.Type, int64(bits.Len16(uint16(a))))
	case OpBitLen32:
		return logosCorrelatedIntConst(v.Type, int64(bits.Len32(uint32(a))))
	case OpBitLen64:
		return logosCorrelatedIntConst(v.Type, int64(bits.Len64(uint64(a))))
	case OpPopCount8:
		return logosCorrelatedIntConst(v.Type, int64(bits.OnesCount8(uint8(a))))
	case OpPopCount16:
		return logosCorrelatedIntConst(v.Type, int64(bits.OnesCount16(uint16(a))))
	case OpPopCount32:
		return logosCorrelatedIntConst(v.Type, int64(bits.OnesCount32(uint32(a))))
	case OpPopCount64:
		return logosCorrelatedIntConst(v.Type, int64(bits.OnesCount64(uint64(a))))
	case OpCtz8:
		return logosCorrelatedIntConst(v.Type, int64(bits.TrailingZeros8(uint8(a))))
	case OpCtz16:
		return logosCorrelatedIntConst(v.Type, int64(bits.TrailingZeros16(uint16(a))))
	case OpCtz32:
		return logosCorrelatedIntConst(v.Type, int64(bits.TrailingZeros32(uint32(a))))
	case OpCtz64:
		return logosCorrelatedIntConst(v.Type, int64(bits.TrailingZeros64(uint64(a))))
	case OpCtz8NonZero:
		u := uint8(a)
		if u == 0 {
			return correlatedConst{}
		}
		return logosCorrelatedIntConst(v.Type, int64(bits.TrailingZeros8(u)))
	case OpCtz16NonZero:
		u := uint16(a)
		if u == 0 {
			return correlatedConst{}
		}
		return logosCorrelatedIntConst(v.Type, int64(bits.TrailingZeros16(u)))
	case OpCtz32NonZero:
		u := uint32(a)
		if u == 0 {
			return correlatedConst{}
		}
		return logosCorrelatedIntConst(v.Type, int64(bits.TrailingZeros32(u)))
	case OpCtz64NonZero:
		u := uint64(a)
		if u == 0 {
			return correlatedConst{}
		}
		return logosCorrelatedIntConst(v.Type, int64(bits.TrailingZeros64(u)))
	case OpBswap16, OpBswap32, OpBswap64:
		val, _ := logosBswap(v.Op, a)
		return logosCorrelatedIntConst(v.Type, val)
	default:
		return correlatedConst{}
	}
}

func logosEvalCorrelatedBinary(v *Value, x, y correlatedConst) correlatedConst {
	a, b := x.aux, y.aux
	switch v.Op {
	case OpAdd8, OpAdd16, OpAdd32, OpAdd64:
		return logosCorrelatedIntConst(v.Type, a+b)
	case OpSub8, OpSub16, OpSub32, OpSub64:
		return logosCorrelatedIntConst(v.Type, a-b)
	case OpMul8, OpMul16, OpMul32, OpMul64:
		return logosCorrelatedIntConst(v.Type, a*b)
	case OpAnd8, OpAnd16, OpAnd32, OpAnd64:
		return logosCorrelatedIntConst(v.Type, a&b)
	case OpAndB:
		return logosCorrelatedBoolConst(a != 0 && b != 0)
	case OpOr8, OpOr16, OpOr32, OpOr64:
		return logosCorrelatedIntConst(v.Type, a|b)
	case OpOrB:
		return logosCorrelatedBoolConst(a != 0 || b != 0)
	case OpXor8, OpXor16, OpXor32, OpXor64:
		return logosCorrelatedIntConst(v.Type, a^b)
	case OpEq8:
		return logosCorrelatedBoolConst(int8(a) == int8(b))
	case OpEq16:
		return logosCorrelatedBoolConst(int16(a) == int16(b))
	case OpEq32:
		return logosCorrelatedBoolConst(int32(a) == int32(b))
	case OpEq64:
		return logosCorrelatedBoolConst(a == b)
	case OpEqB:
		return logosCorrelatedBoolConst((a != 0) == (b != 0))
	case OpNeq8:
		return logosCorrelatedBoolConst(int8(a) != int8(b))
	case OpNeq16:
		return logosCorrelatedBoolConst(int16(a) != int16(b))
	case OpNeq32:
		return logosCorrelatedBoolConst(int32(a) != int32(b))
	case OpNeq64:
		return logosCorrelatedBoolConst(a != b)
	case OpNeqB:
		return logosCorrelatedBoolConst((a != 0) != (b != 0))
	case OpLess8:
		return logosCorrelatedBoolConst(int8(a) < int8(b))
	case OpLess16:
		return logosCorrelatedBoolConst(int16(a) < int16(b))
	case OpLess32:
		return logosCorrelatedBoolConst(int32(a) < int32(b))
	case OpLess64:
		return logosCorrelatedBoolConst(a < b)
	case OpLess8U:
		return logosCorrelatedBoolConst(uint8(a) < uint8(b))
	case OpLess16U:
		return logosCorrelatedBoolConst(uint16(a) < uint16(b))
	case OpLess32U:
		return logosCorrelatedBoolConst(uint32(a) < uint32(b))
	case OpLess64U:
		return logosCorrelatedBoolConst(uint64(a) < uint64(b))
	case OpLeq8:
		return logosCorrelatedBoolConst(int8(a) <= int8(b))
	case OpLeq16:
		return logosCorrelatedBoolConst(int16(a) <= int16(b))
	case OpLeq32:
		return logosCorrelatedBoolConst(int32(a) <= int32(b))
	case OpLeq64:
		return logosCorrelatedBoolConst(a <= b)
	case OpLeq8U:
		return logosCorrelatedBoolConst(uint8(a) <= uint8(b))
	case OpLeq16U:
		return logosCorrelatedBoolConst(uint16(a) <= uint16(b))
	case OpLeq32U:
		return logosCorrelatedBoolConst(uint32(a) <= uint32(b))
	case OpLeq64U:
		return logosCorrelatedBoolConst(uint64(a) <= uint64(b))
	case OpRotateLeft8:
		return logosCorrelatedIntConst(v.Type, int64(bits.RotateLeft8(uint8(a), int(b&7))))
	case OpRotateLeft16:
		return logosCorrelatedIntConst(v.Type, int64(bits.RotateLeft16(uint16(a), int(b&15))))
	case OpRotateLeft32:
		return logosCorrelatedIntConst(v.Type, int64(bits.RotateLeft32(uint32(a), int(b&31))))
	case OpRotateLeft64:
		return logosCorrelatedIntConst(v.Type, int64(bits.RotateLeft64(uint64(a), int(b&63))))
	case OpLsh8x8, OpLsh8x16, OpLsh8x32, OpLsh8x64:
		sh, ok := logosCorrelatedUnsignedShift(y)
		if !ok {
			return correlatedConst{}
		}
		var out uint8
		if sh < 8 {
			out = uint8(a) << sh
		}
		return logosCorrelatedIntConst(v.Type, int64(out))
	case OpLsh16x8, OpLsh16x16, OpLsh16x32, OpLsh16x64:
		sh, ok := logosCorrelatedUnsignedShift(y)
		if !ok {
			return correlatedConst{}
		}
		var out uint16
		if sh < 16 {
			out = uint16(a) << sh
		}
		return logosCorrelatedIntConst(v.Type, int64(out))
	case OpLsh32x8, OpLsh32x16, OpLsh32x32, OpLsh32x64:
		sh, ok := logosCorrelatedUnsignedShift(y)
		if !ok {
			return correlatedConst{}
		}
		var out uint32
		if sh < 32 {
			out = uint32(a) << sh
		}
		return logosCorrelatedIntConst(v.Type, int64(out))
	case OpLsh64x8, OpLsh64x16, OpLsh64x32, OpLsh64x64:
		sh, ok := logosCorrelatedUnsignedShift(y)
		if !ok {
			return correlatedConst{}
		}
		var out uint64
		if sh < 64 {
			out = uint64(a) << sh
		}
		return logosCorrelatedIntConst(v.Type, int64(out))
	case OpRsh8Ux8, OpRsh8Ux16, OpRsh8Ux32, OpRsh8Ux64:
		sh, ok := logosCorrelatedUnsignedShift(y)
		if !ok {
			return correlatedConst{}
		}
		var out uint8
		if sh < 8 {
			out = uint8(a) >> sh
		}
		return logosCorrelatedIntConst(v.Type, int64(out))
	case OpRsh16Ux8, OpRsh16Ux16, OpRsh16Ux32, OpRsh16Ux64:
		sh, ok := logosCorrelatedUnsignedShift(y)
		if !ok {
			return correlatedConst{}
		}
		var out uint16
		if sh < 16 {
			out = uint16(a) >> sh
		}
		return logosCorrelatedIntConst(v.Type, int64(out))
	case OpRsh32Ux8, OpRsh32Ux16, OpRsh32Ux32, OpRsh32Ux64:
		sh, ok := logosCorrelatedUnsignedShift(y)
		if !ok {
			return correlatedConst{}
		}
		var out uint32
		if sh < 32 {
			out = uint32(a) >> sh
		}
		return logosCorrelatedIntConst(v.Type, int64(out))
	case OpRsh64Ux8, OpRsh64Ux16, OpRsh64Ux32, OpRsh64Ux64:
		sh, ok := logosCorrelatedUnsignedShift(y)
		if !ok {
			return correlatedConst{}
		}
		var out uint64
		if sh < 64 {
			out = uint64(a) >> sh
		}
		return logosCorrelatedIntConst(v.Type, int64(out))
	case OpRsh8x8, OpRsh8x16, OpRsh8x32, OpRsh8x64:
		sh, ok := logosCorrelatedUnsignedShift(y)
		if !ok {
			return correlatedConst{}
		}
		if sh >= 8 {
			sh = 7
		}
		return logosCorrelatedIntConst(v.Type, int64(int8(a)>>sh))
	case OpRsh16x8, OpRsh16x16, OpRsh16x32, OpRsh16x64:
		sh, ok := logosCorrelatedUnsignedShift(y)
		if !ok {
			return correlatedConst{}
		}
		if sh >= 16 {
			sh = 15
		}
		return logosCorrelatedIntConst(v.Type, int64(int16(a)>>sh))
	case OpRsh32x8, OpRsh32x16, OpRsh32x32, OpRsh32x64:
		sh, ok := logosCorrelatedUnsignedShift(y)
		if !ok {
			return correlatedConst{}
		}
		if sh >= 32 {
			sh = 31
		}
		return logosCorrelatedIntConst(v.Type, int64(int32(a)>>sh))
	case OpRsh64x8, OpRsh64x16, OpRsh64x32, OpRsh64x64:
		sh, ok := logosCorrelatedUnsignedShift(y)
		if !ok {
			return correlatedConst{}
		}
		if sh >= 64 {
			sh = 63
		}
		return logosCorrelatedIntConst(v.Type, a>>sh)
	default:
		return correlatedConst{}
	}
}

func logosCorrelatedEvalEdgeConst(v *Value, b *Block, predecessor, depth int, state *correlatedMemoState) correlatedConst {
	if c := logosCorrelatedConstLeaf(v); c != nil {
		return correlatedConst{op: c.Op, aux: c.AuxInt, ok: true}
	}
	for v.Op == OpCopy && depth > 0 {
		v = v.Args[0]
		depth--
		if c := logosCorrelatedConstLeaf(v); c != nil {
			return correlatedConst{op: c.Op, aux: c.AuxInt, ok: true}
		}
	}
	if v.Op == OpPhi {
		if v.Block != b {
			return correlatedConst{}
		}
		if c := logosCorrelatedConstLeaf(v.Args[predecessor]); c != nil {
			return correlatedConst{op: c.Op, aux: c.AuxInt, ok: true}
		}
		return correlatedConst{}
	}
	if v.Block != b || depth <= 0 {
		return correlatedConst{}
	}
	var em *correlatedEvalMemo
	if state != nil {
		if idx, ok := state.indexInBlock(v, b); ok {
			em = &state.evalMemo[predecessor*state.blockVals+idx]
			if em.epoch == state.evalEpoch {
				if em.minOkDepth != 0 && int(em.minOkDepth) <= depth {
					return correlatedConst{op: em.op, aux: em.aux, ok: true}
				}
				if int(em.maxFailDepth) >= depth {
					return correlatedConst{}
				}
			}
		}
	}

	var res correlatedConst
	switch {
	case logosCorrelatedUnaryOp(v.Op):
		x := logosCorrelatedEvalEdgeConst(v.Args[0], b, predecessor, depth-1, state)
		if x.ok {
			res = logosEvalCorrelatedUnary(v, x)
		}
	case logosCorrelatedOp(v.Op):
		x := logosCorrelatedEvalEdgeConst(v.Args[0], b, predecessor, depth-1, state)
		if x.ok {
			y := logosCorrelatedEvalEdgeConst(v.Args[1], b, predecessor, depth-1, state)
			if y.ok {
				res = logosEvalCorrelatedBinary(v, x, y)
			}
		}
	case v.Op == OpCondSelect && (v.Type.IsInteger() || v.Type.IsBoolean()):
		cond := logosCorrelatedEvalEdgeConst(v.Args[2], b, predecessor, depth-1, state)
		if cond.ok && cond.op == OpConstBool {
			if cond.aux != 0 {
				res = logosCorrelatedEvalEdgeConst(v.Args[0], b, predecessor, depth-1, state)
			} else {
				res = logosCorrelatedEvalEdgeConst(v.Args[1], b, predecessor, depth-1, state)
			}
		}
	}

	if em != nil {
		if em.epoch != state.evalEpoch {
			*em = correlatedEvalMemo{epoch: state.evalEpoch}
		}
		if res.ok {
			if em.minOkDepth == 0 || uint8(depth) < em.minOkDepth {
				em.minOkDepth = uint8(depth)
				em.op = res.op
				em.aux = res.aux
			}
		} else if uint8(depth) > em.maxFailDepth {
			em.maxFailDepth = uint8(depth)
		}
	}
	return res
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
