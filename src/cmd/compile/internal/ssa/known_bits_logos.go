// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ssa

import "math/bits"

// foldLogos extends the existing bit analysis without changing its lattice or
// cycle handling. fold normalizes the returned facts to the result width.
func (kb *knownBitsState) foldLogos(v *Value) (value, known int64) {
	if !logosO2Enabled() {
		return 0, 0
	}
	switch v.Op {
	case OpCondSelect:
		if !v.Type.IsInteger() && !v.Type.IsBoolean() {
			return 0, 0
		}
		c, ck := kb.fold(v.Args[2])
		if ck&1 != 0 {
			if c&1 != 0 {
				return kb.fold(v.Args[0])
			}
			return kb.fold(v.Args[1])
		}
		x, xk := kb.fold(v.Args[0])
		y, yk := kb.fold(v.Args[1])
		k := xk & yk &^ (x ^ y)
		return x & k, k
	case OpLess8, OpLess16, OpLess32, OpLess64,
		OpLess8U, OpLess16U, OpLess32U, OpLess64U,
		OpLeq8, OpLeq16, OpLeq32, OpLeq64,
		OpLeq8U, OpLeq16U, OpLeq32U, OpLeq64U:
		return kb.foldLogosComparison(v)
	case OpDiv8u, OpDiv16u, OpDiv32u, OpDiv64u,
		OpMod8u, OpMod16u, OpMod32u, OpMod64u:
		return kb.foldLogosUnsignedDivMod(v)
	}

	if !logosO3Enabled() {
		return 0, 0
	}
	switch v.Op {
	case OpBswap16, OpBswap32, OpBswap64:
		return kb.foldLogosBswap(v)
	case OpBitLen8, OpBitLen16, OpBitLen32, OpBitLen64,
		OpCtz8, OpCtz16, OpCtz32, OpCtz64,
		OpCtz8NonZero, OpCtz16NonZero, OpCtz32NonZero, OpCtz64NonZero,
		OpPopCount8, OpPopCount16, OpPopCount32, OpPopCount64:
		return kb.foldLogosBitIntrinsic(v)
	case OpAdd8, OpAdd16, OpAdd32, OpAdd64:
		x, xk := kb.fold(v.Args[0])
		y, yk := kb.fold(v.Args[1])
		return logosKnownBitsAdd(x, xk, y, yk, 0)
	case OpSub8, OpSub16, OpSub32, OpSub64:
		x, xk := kb.fold(v.Args[0])
		y, yk := kb.fold(v.Args[1])
		return logosKnownBitsAdd(x, xk, ^y&yk, yk, 1)
	case OpNeg8, OpNeg16, OpNeg32, OpNeg64:
		x, xk := kb.fold(v.Args[0])
		return logosKnownBitsAdd(0, -1, ^x&xk, xk, 1)
	case OpMul8, OpMul16, OpMul32, OpMul64:
		return kb.foldLogosMul(v)
	case OpRotateLeft8, OpRotateLeft16, OpRotateLeft32, OpRotateLeft64:
		x, xk := kb.fold(v.Args[0])
		if xk == 0 {
			return 0, 0
		}
		y, yk := kb.fold(v.Args[1])
		width := uint(v.Type.Size() * 8)
		mask := ^uint64(0) >> (64 - width)
		data, dataKnown := uint64(x)&mask, uint64(xk)&mask

		// Only the low log2(width) count bits matter, regardless of the
		// count's type or sign. At most width (and thus 64) residues remain.
		countMask := int64(width - 1)
		y &= countMask
		yk |= ^countMask
		first := true
		for count := range allPossibleValues(y, yk) {
			shift := uint(count)
			a := int64((data<<shift | data>>(width-shift)) & mask)
			k := int64((dataKnown<<shift | dataKnown>>(width-shift)) & mask)
			if first {
				value, known = a, k
				first = false
			} else {
				known &= k &^ (value ^ a)
			}
			if known == 0 {
				break
			}
		}
		return value & known, known
	default:
		return 0, 0
	}
}

func (kb *knownBitsState) foldLogosComparison(v *Value) (value, known int64) {
	var width uint
	var signed, orEqual bool
	switch v.Op {
	case OpLess8:
		width, signed = 8, true
	case OpLess16:
		width, signed = 16, true
	case OpLess32:
		width, signed = 32, true
	case OpLess64:
		width, signed = 64, true
	case OpLeq8:
		width, signed, orEqual = 8, true, true
	case OpLeq16:
		width, signed, orEqual = 16, true, true
	case OpLeq32:
		width, signed, orEqual = 32, true, true
	case OpLeq64:
		width, signed, orEqual = 64, true, true
	case OpLess8U:
		width = 8
	case OpLess16U:
		width = 16
	case OpLess32U:
		width = 32
	case OpLess64U:
		width = 64
	case OpLeq8U:
		width, orEqual = 8, true
	case OpLeq16U:
		width, orEqual = 16, true
	case OpLeq32U:
		width, orEqual = 32, true
	case OpLeq64U:
		width, orEqual = 64, true
	default:
		return 0, 0
	}

	x, xk := kb.fold(v.Args[0])
	y, yk := kb.fold(v.Args[1])
	mask := ^uint64(0) >> (64 - width)
	xu, xku := uint64(x)&mask, uint64(xk)&mask
	yu, yku := uint64(y)&mask, uint64(yk)&mask
	if signed {
		// Flipping the sign bit maps signed order onto unsigned order while
		// leaving each bit's known/unknown status independent.
		signBit := uint64(1) << (width - 1)
		xu ^= signBit & xku
		yu ^= signBit & yku
	}
	xMin, xMax := xu, xu|(^xku&mask)
	yMin, yMax := yu, yu|(^yku&mask)
	if orEqual {
		if xMax <= yMin {
			return 1, -1
		}
		if xMin > yMax {
			return 0, -1
		}
	} else {
		if xMax < yMin {
			return 1, -1
		}
		if xMin >= yMax {
			return 0, -1
		}
	}
	return 0, -1 << 1
}

// foldLogosUnsignedDivMod derives known bits for OpDiv{8,16,32,64}u and
// OpMod{8,16,32,64}u whenever the bit lattice proves the divisor is strictly
// positive (yMin > 0).
//
// For division, every concrete quotient lies in [xMin/yMax, xMax/yMin], so all
// bits above the highest differing bit of those endpoints are fixed. For
// remainder, xMax < yMin implies x % y == x identically; otherwise every
// remainder is bounded by min(xMax, yMax-1) and preserves the low ctz(yMax)
// known bits of x because every feasible divisor is a multiple of 2^ctz(yMax).
func (kb *knownBitsState) foldLogosUnsignedDivMod(v *Value) (value, known int64) {
	var width uint
	var isMod bool
	switch v.Op {
	case OpDiv8u:
		width = 8
	case OpDiv16u:
		width = 16
	case OpDiv32u:
		width = 32
	case OpDiv64u:
		width = 64
	case OpMod8u:
		width, isMod = 8, true
	case OpMod16u:
		width, isMod = 16, true
	case OpMod32u:
		width, isMod = 32, true
	case OpMod64u:
		width, isMod = 64, true
	default:
		return 0, 0
	}

	mask := ^uint64(0) >> (64 - width)
	x, xk := kb.fold(v.Args[0])
	y, yk := kb.fold(v.Args[1])
	xu, xku := uint64(x)&mask, uint64(xk)&mask
	yu, yku := uint64(y)&mask, uint64(yk)&mask
	xMin, xMax := xu, xu|(^xku&mask)
	yMin, yMax := yu, yu|(^yku&mask)
	if yMin == 0 {
		return 0, 0
	}

	if !isMod {
		qMin := xMin / yMax
		qMax := xMax / yMin
		diff := uint(bits.Len64(qMin ^ qMax))
		if diff == 0 {
			return int64(qMin), -1
		}
		if diff >= width {
			return 0, 0
		}
		knownU := (^uint64(0) << diff) & mask
		valU := qMin & knownU
		return int64(valU), int64(knownU)
	}

	if xMax < yMin {
		return x, xk
	}
	rMax := min(xMax, yMax-1)
	if rMax == 0 {
		return 0, -1
	}
	var valU, knownU uint64
	if rLen := uint(bits.Len64(rMax)); rLen < width {
		knownU |= mask &^ ((uint64(1) << rLen) - 1)
	}
	if tzY := uint(bits.TrailingZeros64(yMax)); tzY > 0 {
		lowMask := (uint64(1) << tzY) - 1
		knownU |= xku & lowMask
		valU |= xu & xku & lowMask
	}
	return int64(valU), int64(knownU)
}

func (kb *knownBitsState) foldLogosMul(v *Value) (value, known int64) {
	width := uint(v.Type.Size() * 8)
	if width == 0 || width > 64 {
		return 0, 0
	}
	mask := ^uint64(0) >> (64 - width)
	x, xk := kb.fold(v.Args[0])
	y, yk := kb.fold(v.Args[1])
	xu, xku := uint64(x)&mask, uint64(xk)&mask
	yu, yku := uint64(y)&mask, uint64(yk)&mask
	xMax := xu | (^xku & mask)
	yMax := yu | (^yku & mask)
	if xMax == 0 || yMax == 0 {
		return 0, -1
	}

	// Trailing bits proven 0: at least tzX + tzY low bits are 0.
	tzX := uint(bits.TrailingZeros64(xMax))
	tzY := uint(bits.TrailingZeros64(yMax))
	tz := tzX + tzY
	var valU, knownU uint64
	if tz >= width {
		return 0, -1
	}
	if tz > 0 {
		knownU |= (uint64(1) << tz) - 1
	}
	// If bit tzX of x is known 1 and bit tzY of y is known 1, then
	// x = 2^tzX * odd_x and y = 2^tzY * odd_y, so bit tz of x*y is 1.
	if (xu>>tzX)&1 == 1 && (yu>>tzY)&1 == 1 {
		bit := uint64(1) << tz
		valU |= bit
		knownU |= bit
	}
	// Upper bits are provably 0 only when the maximum unsigned product cannot
	// wrap modulo 2^width.
	hi, lo := bits.Mul64(xMax, yMax)
	if hi == 0 && lo <= mask {
		highZeros := mask &^ ((uint64(1) << uint(bits.Len64(lo))) - 1)
		knownU |= highZeros
	}
	return int64(valU), int64(knownU)
}

// simplifyLogos runs demanded-bit simplification, scalar load forwarding, and
// post-rewrite full-width mask/fill and dividend-bounded modulo projections.
//
// Because simplifyDemandedBitsLogos can relax non-demanded bits of intermediate
// values (invalidating pre-rewrite full-width known-bits entries) and
// simplifyLoadForwardingLogos can allocate new constants or sub-word slices
// (growing f.NumValues()), post-rewrite projections run against a fresh
// knownBitsState sized to the post-rewrite f.NumValues().
func (kb *knownBitsState) simplifyLogos(f *Func, blocks []*Block) {
	if !logosO2Enabled() {
		return
	}
	kb.simplifyDemandedBitsLogos(f, blocks)
	simplifyLoadForwardingLogos(f, blocks)

	n := f.NumValues()
	postKB := &knownBitsState{
		entries:         f.Cache.allocKnownBitsEntriesSlice(n),
		seenValues:      f.Cache.allocBitset(n),
		reachableBlocks: kb.reachableBlocks,
	}
	defer f.Cache.freeKnownBitsEntriesSlice(postKB.entries)
	defer f.Cache.freeBitset(postKB.seenValues)
	clear(postKB.entries)
	clear(postKB.seenValues)

	for _, b := range blocks {
		for _, v := range b.Values {
			postKB.rewriteLogosMaskProjection(v)
			postKB.rewriteLogosModProjection(v)
		}
	}
}

// rewriteLogosMaskProjection replaces x & y (or x | y) with a copy of one
// operand when post-rewrite known bits prove the mask/fill changes no bit at
// target width.
func (kb *knownBitsState) rewriteLogosMaskProjection(v *Value) {
	if v.Uses == 0 || !v.Type.IsInteger() {
		return
	}
	width := uint(v.Type.Size() * 8)
	if width == 0 || width > 64 {
		return
	}
	mask := ^uint64(0) >> (64 - width)

	switch v.Op {
	case OpAnd8, OpAnd16, OpAnd32, OpAnd64:
		x, xk := kb.fold(v.Args[0])
		y, yk := kb.fold(v.Args[1])
		xZero := uint64(^x&xk) & mask
		yZero := uint64(^y&yk) & mask
		xOne := uint64(x&xk) & mask
		yOne := uint64(y&yk) & mask
		if (xZero | yOne) == mask {
			v.copyOf(v.Args[0])
		} else if (yZero | xOne) == mask {
			v.copyOf(v.Args[1])
		}
	case OpOr8, OpOr16, OpOr32, OpOr64:
		x, xk := kb.fold(v.Args[0])
		y, yk := kb.fold(v.Args[1])
		xOne := uint64(x&xk) & mask
		yOne := uint64(y&yk) & mask
		xZero := uint64(^x&xk) & mask
		yZero := uint64(^y&yk) & mask
		if (xOne | yZero) == mask {
			v.copyOf(v.Args[0])
		} else if (yOne | xZero) == mask {
			v.copyOf(v.Args[1])
		}
	}
}

// rewriteLogosModProjection replaces unsigned x % y with a copy of x when
// post-rewrite known bits prove yMin > 0 and xMax < yMin.
func (kb *knownBitsState) rewriteLogosModProjection(v *Value) {
	if v.Uses == 0 || !v.Type.IsInteger() {
		return
	}
	var width uint
	switch v.Op {
	case OpMod8u:
		width = 8
	case OpMod16u:
		width = 16
	case OpMod32u:
		width = 32
	case OpMod64u:
		width = 64
	default:
		return
	}
	xArg := v.Args[0]
	if xArg.Type == nil || xArg.Type.Size() != v.Type.Size() || xArg.Type.IsSigned() != v.Type.IsSigned() {
		return
	}
	mask := ^uint64(0) >> (64 - width)
	x, xk := kb.fold(xArg)
	y, _ := kb.fold(v.Args[1])
	xu, xku := uint64(x)&mask, uint64(xk)&mask
	yMin := uint64(y) & mask
	xMax := xu | (^xku & mask)
	if yMin > 0 && xMax < yMin {
		v.copyOf(xArg)
	}
}

// rewriteLogosRotateProjection removes a rotate followed by a logical right
// shift by the same literal count k. For 0 <= k < width, the pair equals
// x & (widthMask >> k), so it equals x when x's top k bits are known zero.
func (kb *knownBitsState) rewriteLogosRotateProjection(v *Value) {
	if !logosO3Enabled() {
		return
	}
	var width uint
	var rotate Op
	switch v.Op {
	case OpRsh8Ux8, OpRsh8Ux16, OpRsh8Ux32, OpRsh8Ux64:
		width, rotate = 8, OpRotateLeft8
	case OpRsh16Ux8, OpRsh16Ux16, OpRsh16Ux32, OpRsh16Ux64:
		width, rotate = 16, OpRotateLeft16
	case OpRsh32Ux8, OpRsh32Ux16, OpRsh32Ux32, OpRsh32Ux64:
		width, rotate = 32, OpRotateLeft32
	case OpRsh64Ux8, OpRsh64Ux16, OpRsh64Ux32, OpRsh64Ux64:
		width, rotate = 64, OpRotateLeft64
	default:
		return
	}
	r := v.Args[0]
	if r.Op != rotate {
		return
	}
	shiftCount, rotateCount := v.Args[1], r.Args[1]
	if !shiftCount.isGenericIntConst() || !rotateCount.isGenericIntConst() {
		return
	}
	k := shiftCount.AuxInt
	if k < 0 || k >= int64(width) || k != rotateCount.AuxInt {
		return
	}
	input := r.Args[0]
	value, known := kb.fold(input)
	widthMask := ^uint64(0) >> (64 - width)
	highMask := widthMask &^ (widthMask >> uint(k))
	if uint64(known)&highMask != highMask || uint64(value)&highMask != 0 {
		return
	}
	// The value is equivalent, so its cached facts remain sound.
	v.copyOf(input)
}

// logosKnownBitsAdd computes facts for x + y + carry. Unknown input bits must
// be zero in x and y; carry must be the known bit 0 or 1. Arithmetic wraps,
// including signed overflow, so the low result bits also serve narrower types.
//
// Adding every unknown input bit identifies the possible carry changes. A bit
// unknown in either input or changed by those carries stays unknown. This is
// the tristate addition construction proved sound and optimal in
// "Sound, Precise, and Fast Abstract Interpretation with Tristate Numbers"
// (CGO 2022): https://people.cs.rutgers.edu/~santosh.nagarakatte/papers/cgo-2022.pdf.
func logosKnownBitsAdd(x, xk, y, yk, carry int64) (value, known int64) {
	sum := x + y + carry
	sumWithUnknowns := sum + ^xk + ^yk
	unknown := ^xk | ^yk | (sum ^ sumWithUnknowns)
	return sum &^ unknown, ^unknown
}
