// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ssa

import "cmd/compile/internal/types"

const (
	logosMaxLoadFwdStepsO2 = 16
	logosMaxLoadFwdStepsO3 = 32
)

func logosLoadFwdStepBudget() int {
	if logosO3Enabled() {
		return logosMaxLoadFwdStepsO3
	}
	return logosMaxLoadFwdStepsO2
}

func logosBaseAndOffset(ptr *Value) (base *Value, off int64) {
	for depth := 0; depth < 16 && ptr != nil; depth++ {
		switch ptr.Op {
		case OpCopy:
			ptr = ptr.Args[0]
		case OpOffPtr:
			off += ptr.AuxInt
			ptr = ptr.Args[0]
		default:
			return ptr, off
		}
	}
	return ptr, off
}

// logosSameBase reports whether baseA and baseB provably denote the exact same
// base address (either the identical SSA pointer value or two OpLocalAddr /
// OpAddr values naming the same local or global symbol).
func logosSameBase(baseA, baseB *Value) bool {
	if baseA == nil || baseB == nil {
		return false
	}
	if baseA == baseB {
		return true
	}
	if baseA.AuxInt != baseB.AuxInt || baseA.Aux == nil || baseA.Aux != baseB.Aux {
		return false
	}
	return (baseA.Op == OpLocalAddr && baseB.Op == OpLocalAddr) ||
		(baseA.Op == OpAddr && baseB.Op == OpAddr)
}

func logosDisjointAddr(baseA *Value, offA, sizeA int64, baseB *Value, offB, sizeB int64) bool {
	if sizeA <= 0 || sizeB <= 0 || baseA == nil || baseB == nil {
		return false
	}
	if logosSameBase(baseA, baseB) {
		endA := offA + sizeA
		endB := offB + sizeB
		if endA < offA || endB < offB {
			return false // overflow guard
		}
		return endA <= offB || endB <= offA
	}
	// Two distinct stack-allocated local variables never alias.
	if baseA.Op == OpLocalAddr && baseB.Op == OpLocalAddr && baseA.Aux != baseB.Aux {
		return true
	}
	// A stack-allocated local variable never shares storage with a static SB global.
	if (baseA.Op == OpLocalAddr && baseB.Op == OpAddr) || (baseA.Op == OpAddr && baseB.Op == OpLocalAddr) {
		return true
	}
	return false
}

func logosZeroValueForLoad(f *Func, t *types.Type, maxIntWidth int64) *Value {
	if t == nil {
		return nil
	}
	switch {
	case t.IsBoolean():
		return f.ConstBool(t, false)
	case t.IsInteger():
		if t.Size() > maxIntWidth {
			return nil
		}
		switch t.Size() {
		case 1:
			return f.ConstInt8(t, 0)
		case 2:
			return f.ConstInt16(t, 0)
		case 4:
			return f.ConstInt32(t, 0)
		case 8:
			return f.ConstInt64(t, 0)
		}
	case t.IsFloat():
		switch t.Size() {
		case 4:
			return f.ConstFloat32(t, 0)
		case 8:
			return f.ConstFloat64(t, 0)
		}
	case t.IsPtrShaped():
		return f.ConstNil(t)
	}
	return nil
}

func logosIsForwardableScalar(t *types.Type) bool {
	if t == nil || t.Size() <= 0 {
		return false
	}
	return t.IsInteger() || t.IsBoolean() || t.IsFloat() || t.IsPtrShaped()
}

func logosTruncOp(storeSize, loadSize int64) (Op, bool) {
	switch {
	case storeSize == 8 && loadSize == 4:
		return OpTrunc64to32, true
	case storeSize == 8 && loadSize == 2:
		return OpTrunc64to16, true
	case storeSize == 8 && loadSize == 1:
		return OpTrunc64to8, true
	case storeSize == 4 && loadSize == 2:
		return OpTrunc32to16, true
	case storeSize == 4 && loadSize == 1:
		return OpTrunc32to8, true
	case storeSize == 2 && loadSize == 1:
		return OpTrunc16to8, true
	default:
		return OpInvalid, false
	}
}

// logosForwardContainedIntStore forwards a constant or narrower integer slice
// load [offA, offA+loadSize) contained inside an integer store [offB, offB+storeSize).
func logosForwardContainedIntStore(f *Func, v, stored *Value, offA, loadSize, offB, storeSize, maxIntWidth int64) bool {
	if !v.Type.IsInteger() || stored.Type == nil || !stored.Type.IsInteger() {
		return false
	}
	if loadSize <= 0 || storeSize <= 0 || loadSize > storeSize || storeSize > maxIntWidth {
		return false
	}
	if offA < offB || offA+loadSize < offA || offB+storeSize < offB || offA+loadSize > offB+storeSize {
		return false
	}
	delta := offA - offB
	bitShift := delta * 8
	if f.Config.BigEndian {
		bitShift = (storeSize - loadSize - delta) * 8
	}
	if bitShift < 0 || bitShift >= storeSize*8 {
		return false
	}

	// Constant integer store: fold shift and truncation/retyping directly to a
	// constant of v.Type without emitting intermediate shift or trunc ops.
	if stored.isGenericIntConst() {
		storeMask := ^uint64(0) >> uint(64-storeSize*8)
		u := (uint64(stored.AuxInt) & storeMask) >> uint(bitShift)
		v.copyOf(logosConstInt(f, v.Type, int64(u)))
		return true
	}

	// Dynamic sub-word extraction (loadSize < storeSize). Keep same-width
	// non-constant signed/unsigned differences untouched so OpCopy never mixes
	// signedness on targets that inspect operand Type.IsSigned().
	if loadSize >= storeSize {
		return false
	}
	truncOp, ok := logosTruncOp(storeSize, loadSize)
	if !ok {
		return false
	}

	src := stored
	if bitShift > 0 {
		b := v.Block
		if maxIntWidth == 4 {
			sh := f.ConstInt32(f.Config.Types.UInt32, int32(bitShift))
			var rshOp Op
			switch storeSize {
			case 2:
				rshOp = OpRsh16Ux32
			case 4:
				rshOp = OpRsh32Ux32
			default:
				return false
			}
			src = b.NewValue2I(v.Pos, rshOp, stored.Type, 1, stored, sh)
		} else {
			sh := f.ConstInt64(f.Config.Types.UInt64, bitShift)
			var rshOp Op
			switch storeSize {
			case 2:
				rshOp = OpRsh16Ux64
			case 4:
				rshOp = OpRsh32Ux64
			case 8:
				rshOp = OpRsh64Ux64
			default:
				return false
			}
			src = b.NewValue2I(v.Pos, rshOp, stored.Type, 1, stored, sh)
		}
	}
	v.reset(truncOp)
	v.AddArg(src)
	return true
}

// simplifyLoadForwardingLogos walks each scalar OpLoad's SSA memory chain
// backward across intra-block and dominating blocks up to the tier step budget,
// forwarding exact must-alias OpStore values, contained sub-word integer
// slices, or covering OpZero initializations while stopping conservatively on
// any may-alias memory operation or memory OpPhi.
func simplifyLoadForwardingLogos(f *Func, blocks []*Block) {
	runLoadForwardingLogos(f, blocks, 8)
}

// lateLoadForwardingLogos runs post-expandCalls, post-SCCP, post-late-fuse
// store/zero-to-load forwarding on reachable blocks immediately before dead
// store elimination so forwarded loads release intermediate store memory uses
// for dse.
func lateLoadForwardingLogos(f *Func) {
	if !logosO2Enabled() {
		return
	}
	runLoadForwardingLogos(f, f.postorder(), f.Config.RegSize)
}

func runLoadForwardingLogos(f *Func, blocks []*Block, maxIntWidth int64) {
	maxSteps := logosLoadFwdStepBudget()
	var sdom SparseTree
	haveSdom := false
	dominates := func(defBlock, useBlock *Block) bool {
		if defBlock == useBlock {
			return true
		}
		if defBlock == nil || useBlock == nil {
			return false
		}
		if !haveSdom {
			sdom = f.Sdom()
			haveSdom = true
		}
		return sdom.IsAncestorEq(defBlock, useBlock)
	}

	for _, b := range blocks {
		for _, v := range b.Values {
			if v.Uses == 0 || v.Op != OpLoad || len(v.Args) != 2 || !logosIsForwardableScalar(v.Type) {
				continue
			}
			loadSize := v.Type.Size()
			baseA, offA := logosBaseAndOffset(v.Args[0])
			if baseA == nil {
				continue
			}

			mem := v.Args[1]
			for step := 0; step < maxSteps && mem != nil; step++ {
				for hops := 0; hops < maxSteps && mem.Op == OpCopy; hops++ {
					mem = mem.Args[0]
				}
				if mem.Op == OpCopy || mem.Op == OpPhi || !dominates(mem.Block, b) {
					break
				}
				switch mem.Op {
				case OpStore:
					if len(mem.Args) != 3 {
						step = maxSteps
						break
					}
					storeTyp, ok := mem.Aux.(*types.Type)
					if !ok || storeTyp == nil {
						step = maxSteps
						break
					}
					storeSize := storeTyp.Size()
					baseB, offB := logosBaseAndOffset(mem.Args[0])
					if logosSameBase(baseA, baseB) {
						stored := mem.Args[1]
						if dominates(stored.Block, b) {
							if offA == offB && storeSize == loadSize && stored.Type != nil && stored.Type.Compare(v.Type) == types.CMPeq {
								v.copyOf(stored)
								step = maxSteps
								break
							}
							if logosForwardContainedIntStore(f, v, stored, offA, loadSize, offB, storeSize, maxIntWidth) {
								step = maxSteps
								break
							}
						}
						if logosDisjointAddr(baseA, offA, loadSize, baseB, offB, storeSize) {
							mem = mem.Args[2]
							continue
						}
						step = maxSteps
						break
					}
					if logosDisjointAddr(baseA, offA, loadSize, baseB, offB, storeSize) {
						mem = mem.Args[2]
						continue
					}
					step = maxSteps

				case OpZero:
					if len(mem.Args) != 2 {
						step = maxSteps
						break
					}
					zeroSize := mem.AuxInt
					baseB, offB := logosBaseAndOffset(mem.Args[0])
					if logosSameBase(baseA, baseB) && offA >= offB && offA+loadSize >= offA && offB+zeroSize >= offB && offA+loadSize <= offB+zeroSize {
						if z := logosZeroValueForLoad(f, v.Type, maxIntWidth); z != nil {
							v.copyOf(z)
						}
						step = maxSteps
						break
					}
					if logosDisjointAddr(baseA, offA, loadSize, baseB, offB, zeroSize) {
						mem = mem.Args[1]
						continue
					}
					step = maxSteps

				case OpVarDef:
					if len(mem.Args) == 1 && ((baseA.Op == OpLocalAddr && baseA.Aux != mem.Aux) || baseA.Op == OpAddr) {
						mem = mem.Args[0]
						continue
					}
					step = maxSteps

				default:
					step = maxSteps
				}
			}
		}
	}
}
