// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ssa

import "cmd/compile/internal/types"

const logosMaxLoadFwdSteps = 16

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

func logosDisjointAddr(baseA *Value, offA, sizeA int64, baseB *Value, offB, sizeB int64) bool {
	if sizeA <= 0 || sizeB <= 0 || baseA == nil || baseB == nil {
		return false
	}
	if baseA == baseB {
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
	return false
}

func logosZeroValueForLoad(f *Func, t *types.Type) *Value {
	if t == nil {
		return nil
	}
	switch {
	case t.IsBoolean():
		return f.ConstBool(t, false)
	case t.IsInteger():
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

// simplifyLoadForwardingLogos walks each intra-block SSA memory chain backward
// up to logosMaxLoadFwdSteps from scalar OpLoad values, forwarding exact
// must-alias OpStore values or covering OpZero initializations while stopping
// conservatively on any may-alias memory operation.
func simplifyLoadForwardingLogos(f *Func, blocks []*Block) {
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
			for step := 0; step < logosMaxLoadFwdSteps && mem != nil && mem.Block == b; step++ {
				for hops := 0; hops < logosMaxLoadFwdSteps && mem.Op == OpCopy; hops++ {
					mem = mem.Args[0]
				}
				if mem.Op == OpCopy || mem.Block != b {
					break
				}
				switch mem.Op {
				case OpStore:
					if len(mem.Args) != 3 {
						step = logosMaxLoadFwdSteps
						break
					}
					storeTyp, ok := mem.Aux.(*types.Type)
					if !ok || storeTyp == nil {
						step = logosMaxLoadFwdSteps
						break
					}
					storeSize := storeTyp.Size()
					baseB, offB := logosBaseAndOffset(mem.Args[0])
					if baseA == baseB && offA == offB {
						stored := mem.Args[1]
						if storeSize == loadSize && stored.Type != nil && stored.Type.Compare(v.Type) == types.CMPeq {
							v.copyOf(stored)
						}
						step = logosMaxLoadFwdSteps
						break
					}
					if logosDisjointAddr(baseA, offA, loadSize, baseB, offB, storeSize) {
						mem = mem.Args[2]
						continue
					}
					step = logosMaxLoadFwdSteps

				case OpZero:
					if len(mem.Args) != 2 {
						step = logosMaxLoadFwdSteps
						break
					}
					zeroSize := mem.AuxInt
					baseB, offB := logosBaseAndOffset(mem.Args[0])
					if baseA == baseB && offA >= offB && offA+loadSize >= offA && offB+zeroSize >= offB && offA+loadSize <= offB+zeroSize {
						if z := logosZeroValueForLoad(f, v.Type); z != nil {
							v.copyOf(z)
						}
						step = logosMaxLoadFwdSteps
						break
					}
					if logosDisjointAddr(baseA, offA, loadSize, baseB, offB, zeroSize) {
						mem = mem.Args[1]
						continue
					}
					step = logosMaxLoadFwdSteps

				case OpVarDef:
					if len(mem.Args) == 1 && baseA.Op == OpLocalAddr && baseA.Aux != mem.Aux {
						mem = mem.Args[0]
						continue
					}
					step = logosMaxLoadFwdSteps

				default:
					step = logosMaxLoadFwdSteps
				}
			}
		}
	}
}
