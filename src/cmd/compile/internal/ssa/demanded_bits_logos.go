// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ssa

import (
	"math/bits"

	"cmd/compile/internal/types"
)

func logosIntTypeMask(t *types.Type) uint64 {
	if t == nil || !t.IsInteger() {
		return ^uint64(0)
	}
	switch t.Size() {
	case 1:
		return 0xff
	case 2:
		return 0xffff
	case 4:
		return 0xffffffff
	case 8:
		return ^uint64(0)
	default:
		return ^uint64(0)
	}
}

func logosLowPrefixMask(d uint64) uint64 {
	if d == 0 {
		return 0
	}
	n := bits.Len64(d)
	if n >= 64 {
		return ^uint64(0)
	}
	return (uint64(1) << n) - 1
}

func logosRshToUnsigned(op Op) (Op, bool) {
	switch op {
	case OpRsh8x8:
		return OpRsh8Ux8, true
	case OpRsh8x16:
		return OpRsh8Ux16, true
	case OpRsh8x32:
		return OpRsh8Ux32, true
	case OpRsh8x64:
		return OpRsh8Ux64, true
	case OpRsh16x8:
		return OpRsh16Ux8, true
	case OpRsh16x16:
		return OpRsh16Ux16, true
	case OpRsh16x32:
		return OpRsh16Ux32, true
	case OpRsh16x64:
		return OpRsh16Ux64, true
	case OpRsh32x8:
		return OpRsh32Ux8, true
	case OpRsh32x16:
		return OpRsh32Ux16, true
	case OpRsh32x32:
		return OpRsh32Ux32, true
	case OpRsh32x64:
		return OpRsh32Ux64, true
	case OpRsh64x8:
		return OpRsh64Ux8, true
	case OpRsh64x16:
		return OpRsh64Ux16, true
	case OpRsh64x32:
		return OpRsh64Ux32, true
	case OpRsh64x64:
		return OpRsh64Ux64, true
	default:
		return op, false
	}
}

// logosPropagateDemanded accumulates the bits of each integer argument of u
// needed to compute mask bits of u.
//
// Soundness invariant: for Or/And/Mod*u, we only narrow Args[0]'s demanded mask
// by Args[1] when Args[1] is a literal integer constant. Constants are never
// rewritten, preventing symmetric simultaneous relaxation across two non-const
// operands.
func logosPropagateDemanded(u *Value, mask uint64, demanded []uint64, accounted []int32) {
	addArg := func(arg *Value, m uint64) {
		if arg.Type != nil && arg.Type.IsInteger() {
			demanded[arg.ID] |= m & logosIntTypeMask(arg.Type)
		}
		accounted[arg.ID]++
	}

	switch u.Op {
	case OpCopy:
		addArg(u.Args[0], mask)
	case OpTrunc64to8, OpTrunc32to8, OpTrunc16to8,
		OpZeroExt8to16, OpZeroExt8to32, OpZeroExt8to64:
		addArg(u.Args[0], mask&0xff)
	case OpTrunc64to16, OpTrunc32to16,
		OpZeroExt16to32, OpZeroExt16to64:
		addArg(u.Args[0], mask&0xffff)
	case OpTrunc64to32, OpZeroExt32to64:
		addArg(u.Args[0], mask&0xffffffff)
	case OpSignExt8to16, OpSignExt8to32, OpSignExt8to64:
		m := mask & 0xff
		if mask&^uint64(0xff) != 0 {
			m |= 0x80
		}
		addArg(u.Args[0], m)
	case OpSignExt16to32, OpSignExt16to64:
		m := mask & 0xffff
		if mask&^uint64(0xffff) != 0 {
			m |= 0x8000
		}
		addArg(u.Args[0], m)
	case OpSignExt32to64:
		m := mask & 0xffffffff
		if mask&^uint64(0xffffffff) != 0 {
			m |= 0x80000000
		}
		addArg(u.Args[0], m)
	case OpCom8, OpCom16, OpCom32, OpCom64:
		addArg(u.Args[0], mask)
	case OpXor8, OpXor16, OpXor32, OpXor64:
		addArg(u.Args[0], mask)
		addArg(u.Args[1], mask)
	case OpAnd8, OpAnd16, OpAnd32, OpAnd64:
		m0 := mask
		if u.Args[1].isGenericIntConst() {
			m0 &= uint64(u.Args[1].AuxInt)
		}
		addArg(u.Args[0], m0)
		addArg(u.Args[1], mask)
	case OpOr8, OpOr16, OpOr32, OpOr64:
		m0 := mask
		if u.Args[1].isGenericIntConst() {
			m0 &^= uint64(u.Args[1].AuxInt)
		}
		addArg(u.Args[0], m0)
		addArg(u.Args[1], mask)
	case OpAdd8, OpAdd16, OpAdd32, OpAdd64,
		OpSub8, OpSub16, OpSub32, OpSub64,
		OpMul8, OpMul16, OpMul32, OpMul64:
		low := logosLowPrefixMask(mask)
		addArg(u.Args[0], low)
		addArg(u.Args[1], low)
	case OpNeg8, OpNeg16, OpNeg32, OpNeg64:
		addArg(u.Args[0], logosLowPrefixMask(mask))
	case OpMod8u, OpMod16u, OpMod32u, OpMod64u:
		tmask := logosIntTypeMask(u.Type)
		if u.Args[1].isGenericIntConst() {
			cu := uint64(u.Args[1].AuxInt) & tmask
			if cu != 0 {
				if tz := uint(bits.TrailingZeros64(cu)); tz > 0 {
					lowMask := (uint64(1) << tz) - 1
					if mask&^lowMask == 0 {
						addArg(u.Args[0], mask)
						addArg(u.Args[1], logosIntTypeMask(u.Args[1].Type))
						return
					}
				}
			}
		}
		addArg(u.Args[0], logosIntTypeMask(u.Args[0].Type))
		addArg(u.Args[1], logosIntTypeMask(u.Args[1].Type))
	case OpLsh8x8, OpLsh16x8, OpLsh32x8, OpLsh64x8,
		OpLsh8x16, OpLsh16x16, OpLsh32x16, OpLsh64x16,
		OpLsh8x32, OpLsh16x32, OpLsh32x32, OpLsh64x32,
		OpLsh8x64, OpLsh16x64, OpLsh32x64, OpLsh64x64:
		w := u.Type.Size() * 8
		if u.Args[1].isGenericIntConst() {
			c := u.Args[1].AuxInt
			if c >= 0 && c < w {
				addArg(u.Args[0], mask>>uint(c))
				addArg(u.Args[1], logosIntTypeMask(u.Args[1].Type))
				return
			}
		}
		addArg(u.Args[0], logosIntTypeMask(u.Args[0].Type))
		addArg(u.Args[1], logosIntTypeMask(u.Args[1].Type))
	case OpRsh8Ux8, OpRsh16Ux8, OpRsh32Ux8, OpRsh64Ux8,
		OpRsh8Ux16, OpRsh16Ux16, OpRsh32Ux16, OpRsh64Ux16,
		OpRsh8Ux32, OpRsh16Ux32, OpRsh32Ux32, OpRsh64Ux32,
		OpRsh8Ux64, OpRsh16Ux64, OpRsh32Ux64, OpRsh64Ux64:
		w := u.Type.Size() * 8
		if u.Args[1].isGenericIntConst() {
			c := u.Args[1].AuxInt
			if c >= 0 && c < w {
				addArg(u.Args[0], mask<<uint(c))
				addArg(u.Args[1], logosIntTypeMask(u.Args[1].Type))
				return
			}
		}
		addArg(u.Args[0], logosIntTypeMask(u.Args[0].Type))
		addArg(u.Args[1], logosIntTypeMask(u.Args[1].Type))
	default:
		for _, arg := range u.Args {
			addArg(arg, logosIntTypeMask(arg.Type))
		}
	}
}

// logosOrderBlockDAG topologically orders values inside b so definitions
// precede intra-block uses (since b.Values is not yet scheduled during
// knownBits). Walking the returned slice backward visits every intra-block
// consumer before its producer.
func logosOrderBlockDAG(b *Block, out []*Value, state []uint8) []*Value {
	out = out[:0]
	var visit func(v *Value)
	visit = func(v *Value) {
		if state[v.ID] == 2 {
			return
		}
		if state[v.ID] == 1 {
			return // OpPhi self/mutual cycle
		}
		state[v.ID] = 1
		if v.Op != OpPhi {
			for _, arg := range v.Args {
				if arg.Block == b && state[arg.ID] == 0 {
					visit(arg)
				}
			}
		}
		state[v.ID] = 2
		out = append(out, v)
	}
	for _, v := range b.Values {
		if state[v.ID] == 0 {
			visit(v)
		}
	}
	return out
}

// simplifyDemandedBitsLogos performs backward demanded-bit simplification and
// non-negative signed-to-unsigned right-shift strength reduction.
func (kb *knownBitsState) simplifyDemandedBitsLogos(f *Func, blocks []*Block) {
	n := f.NumValues()
	demanded := make([]uint64, n)
	accounted := make([]int32, n)
	visitState := make([]uint8, n)
	var ordered []*Value

	// blocks is postorder (exit/sinks first, entry last): visiting blocks in
	// forward postorder and intra-block values in reverse topological order
	// visits every non-loop SSA consumer before its producer. Any producer with
	// unaccounted uses (block controls, loop-carried Phis, or unreachable refs)
	// falls back conservatively to its full integer width mask.
	for _, b := range blocks {
		for _, c := range b.ControlValues() {
			if c.Type != nil && c.Type.IsInteger() {
				demanded[c.ID] |= logosIntTypeMask(c.Type)
			}
			accounted[c.ID]++
		}
		ordered = logosOrderBlockDAG(b, ordered, visitState)
		for i := len(ordered) - 1; i >= 0; i-- {
			v := ordered[i]
			if v.Uses == 0 {
				continue
			}
			tmask := logosIntTypeMask(v.Type)
			if !v.Type.IsInteger() || accounted[v.ID] < v.Uses {
				demanded[v.ID] = tmask
			} else {
				demanded[v.ID] &= tmask
			}
			logosPropagateDemanded(v, demanded[v.ID], demanded, accounted)
		}
	}

	// Pre-read original known-bits facts before any copyOf rewrites mutate v.Op/Args.
	knownZero := func(x *Value) uint64 {
		val, kn := kb.fold(x)
		return uint64(^val&kn) & logosIntTypeMask(x.Type)
	}
	knownOne := func(x *Value) uint64 {
		val, kn := kb.fold(x)
		return uint64(val&kn) & logosIntTypeMask(x.Type)
	}

	for _, b := range blocks {
		for _, v := range b.Values {
			if v.Uses == 0 || !v.Type.IsInteger() {
				continue
			}
			tmask := logosIntTypeMask(v.Type)
			d := demanded[v.ID] & tmask
			if d == 0 {
				continue
			}

			// Rule D3: non-negative arithmetic right shift -> logical right shift.
			if uOp, ok := logosRshToUnsigned(v.Op); ok {
				signBit := uint64(1) << (uint(v.Type.Size()*8) - 1)
				if knownZero(v.Args[0])&signBit != 0 {
					v.Op = uOp
				}
				continue
			}

			switch v.Op {
			case OpAnd8, OpAnd16, OpAnd32, OpAnd64:
				x, y := v.Args[0], v.Args[1]
				if d&^knownOne(y) == 0 {
					v.copyOf(x)
				} else if d&^knownOne(x) == 0 {
					v.copyOf(y)
				}
			case OpOr8, OpOr16, OpOr32, OpOr64:
				x, y := v.Args[0], v.Args[1]
				if d&^knownZero(y) == 0 {
					v.copyOf(x)
				} else if d&^knownZero(x) == 0 {
					v.copyOf(y)
				}
			case OpXor8, OpXor16, OpXor32, OpXor64:
				x, y := v.Args[0], v.Args[1]
				if d&^knownZero(y) == 0 {
					v.copyOf(x)
				} else if d&^knownZero(x) == 0 {
					v.copyOf(y)
				}
			case OpAdd8, OpAdd16, OpAdd32, OpAdd64:
				x, y := v.Args[0], v.Args[1]
				low := logosLowPrefixMask(d)
				if low&^knownZero(y) == 0 {
					v.copyOf(x)
				} else if low&^knownZero(x) == 0 {
					v.copyOf(y)
				}
			case OpSub8, OpSub16, OpSub32, OpSub64:
				x, y := v.Args[0], v.Args[1]
				low := logosLowPrefixMask(d)
				if low&^knownZero(y) == 0 {
					v.copyOf(x)
				}
			case OpMod8u, OpMod16u, OpMod32u, OpMod64u:
				x, y := v.Args[0], v.Args[1]
				if x.Type == nil || x.Type.Size() != v.Type.Size() || x.Type.IsSigned() != v.Type.IsSigned() {
					break
				}
				// Only eliminate x % y when y is proven non-zero (knownOne(y) != 0)
				// and all demanded bits lie below ctz(yMax), where x % y == x.
				if knownOne(y) != 0 {
					yMax := tmask &^ knownZero(y)
					if tz := uint(bits.TrailingZeros64(yMax)); tz > 0 {
						lowMask := (uint64(1) << tz) - 1
						if d&^lowMask == 0 {
							v.copyOf(x)
						}
					}
				}
			}
		}
	}
}
