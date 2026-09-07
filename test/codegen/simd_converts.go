// asmcheck

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// These tests check code generation of SIMD conversions on 128-bit vectors,
// which every architecture has.

//go:build goexperiment.simdstable

package codegen

import "simd/archsimd"

// Widening the high half of a vector folds into a single instruction where the
// architecture has one.

func simdExtendHiInt8x16(x archsimd.Int8x16) archsimd.Int16x8 {
	// arm64:`VSXTL2` -`VDUP`
	// wasm:`I16x8ExtendHighI8x16S` -`ExtractLane` -`ReplaceLane`
	// wasm32:`I16x8ExtendHighI8x16S` -`ExtractLane` -`ReplaceLane`
	return x.HiToLo().ExtendToInt16()
}

func simdExtendHiUint16x8(x archsimd.Uint16x8) archsimd.Uint32x4 {
	// arm64:`VUXTL2` -`VDUP`
	// wasm:`I32x4ExtendHighI16x8U` -`ExtractLane` -`ReplaceLane`
	// wasm32:`I32x4ExtendHighI16x8U` -`ExtractLane` -`ReplaceLane`
	return x.HiToLo().ExtendToUint32()
}

func simdExtendHiInt32x4(x archsimd.Int32x4) archsimd.Int64x2 {
	// arm64:`VSXTL2` -`VDUP`
	// wasm:`I64x2ExtendHighI32x4S` -`ExtractLane` -`ReplaceLane`
	// wasm32:`I64x2ExtendHighI32x4S` -`ExtractLane` -`ReplaceLane`
	return x.HiToLo().ExtendToInt64()
}

func simdConvertHiFloat32x4(x archsimd.Float32x4) archsimd.Float64x2 {
	// arm64:`VFCVTL2` -`VDUP`
	return x.HiToLo().ConvertToFloat64()
}

func simdExtendHiUint8x16(x archsimd.Uint8x16) archsimd.Uint16x8 {
	// arm64:`VUXTL2` -`VDUP`
	// wasm:`I16x8ExtendHighI8x16U` -`ExtractLane` -`ReplaceLane`
	// wasm32:`I16x8ExtendHighI8x16U` -`ExtractLane` -`ReplaceLane`
	return x.HiToLo().ExtendToUint16()
}

func simdExtendHiUint32x4(x archsimd.Uint32x4) archsimd.Uint64x2 {
	// arm64:`VUXTL2` -`VDUP`
	// wasm:`I64x2ExtendHighI32x4U` -`ExtractLane` -`ReplaceLane`
	// wasm32:`I64x2ExtendHighI32x4U` -`ExtractLane` -`ReplaceLane`
	return x.HiToLo().ExtendToUint64()
}

func simdConvertInt32x4ToFloat64(x archsimd.Int32x4) archsimd.Float64x2 {
	// arm64:`VSXTL\s` `VSCVTF`
	// wasm:`F64x2ConvertLowI32x4S`
	return x.ConvertToFloat64()
}

func simdConvertHiInt32x4ToFloat64(x archsimd.Int32x4) archsimd.Float64x2 {
	// arm64:`VSXTL2` `VSCVTF` -`VDUP`
	return x.HiToLo().ConvertToFloat64()
}

func simdConvertFloat64x2ToInt32(x archsimd.Float64x2) archsimd.Int32x4 {
	// arm64:`VFCVTZS` `VSQXTN`
	// wasm:`I32x4TruncSatF64x2SZero`
	return x.ConvertToInt32()
}
