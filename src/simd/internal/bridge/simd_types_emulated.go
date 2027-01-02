// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build goexperiment.simdstable && (amd64 || wasm || wasm32 || arm64)

package bridge

type _simd struct {
	// _align keeps the emulated vector types 8-byte aligned.
	_align [0]uint64
}

// Int8s represents a 128-bit vector of 16 int8 elements.
type Int8s struct {
	_ _simd
	v [16]int8
}

// Int16s represents a 128-bit vector of 8 int16 elements.
type Int16s struct {
	_ _simd
	v [8]int16
}

// Int32s represents a 128-bit vector of 4 int32 elements.
type Int32s struct {
	_ _simd
	v [4]int32
}

// Int64s represents a 128-bit vector of 2 int64 elements.
type Int64s struct {
	_ _simd
	v [2]int64
}

// Uint8s represents a 128-bit vector of 16 uint8 elements.
type Uint8s struct {
	_ _simd
	v [16]uint8
}

// Uint16s represents a 128-bit vector of 8 uint16 elements.
type Uint16s struct {
	_ _simd
	v [8]uint16
}

// Uint32s represents a 128-bit vector of 4 uint32 elements.
type Uint32s struct {
	_ _simd
	v [4]uint32
}

// Uint64s represents a 128-bit vector of 2 uint64 elements.
type Uint64s struct {
	_ _simd
	v [2]uint64
}

// Float32s represents a 128-bit vector of 4 float32 elements.
type Float32s struct {
	_ _simd
	v [4]float32
}

// Float64s represents a 128-bit vector of 2 float64 elements.
type Float64s struct {
	_ _simd
	v [2]float64
}

// Mask8s represents a 128-bit mask vector for 16 int8/uint8 elements.
type Mask8s struct {
	_ _simd
	m uint16
}

// Mask16s represents a 128-bit mask vector for 8 int16/uint16 elements.
type Mask16s struct {
	_ _simd
	m uint8
}

// Mask32s represents a 128-bit mask vector for 4 int32/uint32/float32 elements.
type Mask32s struct {
	_ _simd
	m uint8
}

// Mask64s represents a 128-bit mask vector for 2 int64/uint64/float64 elements.
type Mask64s struct {
	_ _simd
	m uint8
}
