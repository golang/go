// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ssa

// logosMemcombineLoadWidth reports the byte width (2, 4, or 8) of a load-tree
// combining operator. At O2 and O3, disjoint-bit Add and Xor trees are admitted
// alongside Or trees; combineLoads verifies that every leaf occupies a disjoint
// in-width bit slice where |, ^, and + produce identical results without carry.
func logosMemcombineLoadWidth(op Op) int64 {
	switch op {
	case OpOr64:
		return 8
	case OpOr32:
		return 4
	case OpOr16:
		return 2
	case OpAdd64, OpXor64:
		if logosO2Enabled() {
			return 8
		}
	case OpAdd32, OpXor32:
		if logosO2Enabled() {
			return 4
		}
	case OpAdd16, OpXor16:
		if logosO2Enabled() {
			return 2
		}
	}
	return 0
}

// logosMemcombineLsh matches a left-shift node of the given byte width and
// returns its shift count (or -1 if non-constant or out of range).
func logosMemcombineLsh(v *Value, widthBytes int64) (shift int64, isShift bool) {
	if !logosO2Enabled() {
		switch widthBytes {
		case 8:
			if v.Op != OpLsh64x64 {
				return 0, false
			}
		case 4:
			if v.Op != OpLsh32x64 {
				return 0, false
			}
		case 2:
			if v.Op != OpLsh16x64 {
				return 0, false
			}
		default:
			return 0, false
		}
		if v.Args[1].Op != OpConst64 {
			return -1, true
		}
		return v.Args[1].AuxInt, true
	}

	switch widthBytes {
	case 8:
		switch v.Op {
		case OpLsh64x64, OpLsh64x32, OpLsh64x16, OpLsh64x8:
		default:
			return 0, false
		}
	case 4:
		switch v.Op {
		case OpLsh32x64, OpLsh32x32, OpLsh32x16, OpLsh32x8:
		default:
			return 0, false
		}
	case 2:
		switch v.Op {
		case OpLsh16x64, OpLsh16x32, OpLsh16x16, OpLsh16x8:
		default:
			return 0, false
		}
	default:
		return 0, false
	}
	sh, ok := logosUnsignedConstShift(v.Args[1])
	if !ok || sh >= uint64(widthBytes*8) {
		return -1, true
	}
	return int64(sh), true
}

func logosMemcombineIsRshU(v *Value) bool {
	switch v.Op {
	case OpRsh64Ux64, OpRsh32Ux64, OpRsh16Ux64:
		return true
	case OpRsh64Ux32, OpRsh64Ux16, OpRsh64Ux8,
		OpRsh32Ux32, OpRsh32Ux16, OpRsh32Ux8,
		OpRsh16Ux32, OpRsh16Ux16, OpRsh16Ux8:
		return logosO2Enabled()
	default:
		return false
	}
}

func logosMemcombineRshConst(v *Value) int64 {
	if !logosO2Enabled() {
		if v.Args[1].Op != OpConst64 {
			return -1
		}
		return v.Args[1].AuxInt
	}
	sh, ok := logosUnsignedConstShift(v.Args[1])
	if !ok || sh >= uint64(v.Args[0].Type.Size()*8) {
		return -1
	}
	return int64(sh)
}
