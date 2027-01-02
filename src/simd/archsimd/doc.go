// Copyright 2025 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build goexperiment.simdstable

// Package archsimd provides access to architecture-specific SIMD operations.
//
// This is a low-level package that exposes hardware-specific functionality.
// It currently supports amd64, arm64 Neon, and WebAssembly SIMD.
//
// Some of its API is experimental, including all arm64 SVE support. The
// experimental API exists only when building with the GOEXPERIMENT=simd
// environment variable set, and it alone is not subject to the Go 1
// compatibility promise. The rest of the package is.
//
// # Vector types and operations
//
// Vector types are defined as structs, such as Int8x16 and Float64x8, corresponding
// to the hardware's vector registers. The package defines 128-bit vector types on
// amd64, arm64, and WebAssembly, and 256- and 512-bit vector types on amd64.
//
// Mask types are defined similarly, such as Mask8x16, and are represented as
// opaque types, handling the differences in the underlying representations.
// A mask can be converted to/from the corresponding integer vector type, or
// to/from a bitmask.
//
// Operations are mostly defined as methods on the vector types. Most of them
// are compiler intrinsics and correspond directly to hardware instructions.
//
// Common operations include:
//   - Load/Store: Load a vector from memory or store a vector to memory.
//   - Arithmetic: Add, Sub, Mul, etc.
//   - Bitwise: And, Or, Xor, etc.
//   - Comparison: Equal, Greater, etc., which produce a mask.
//   - Conversion: Convert between different vector types.
//   - Field selection and rearrangement: Elem, LookupMod, etc.
//   - Masking: Masked, IfElse.
//
// The compiler recognizes certain patterns of operations and may optimize
// them to more performant instructions. For example, on AVX512, an Add operation
// followed by Masked may be optimized to a masked add instruction.
// For this reason, not all hardware instructions are available as APIs.
//
// # Equality
//
// Vector and mask types are comparable with == and !=. For comparison, a vector
// behaves like a struct with one field per element, and a mask like a struct
// with one bool per element. For example, a Float32x4 compares like a
// struct{ a, b, c, d float32 }. Like regular float comparison, NaNs are never
// equal and +0 equals -0. The scalable vector and mask types of arm64 SVE are
// not currently comparable.
//
// # CPU feature checks
//
// The package provides global variables to check for CPU features available
// at runtime. For example, on AMD64, the [X86] variable provides methods to
// check for AVX2, AVX512, etc.
// It is recommended to check for CPU features before using the corresponding
// vector operations.
//
// The documentation of each vector type lists the CPU feature required to use
// values of that type, such as loading, storing, and reinterpreting them. A
// method that requires additional CPU features lists them in its own
// documentation; a method that lists none requires only the features of the
// types it operates on.
//
// # Notes
//
//   - This package is not portable, as the available types and operations depend
//     on the target architecture. It is not recommended to expose the SIMD types
//     defined in this package in public APIs.
//   - For performance reasons, it is recommended to use the vector types directly
//     as values. It is not recommended to take the address of a vector type,
//     allocate it in the heap, or put it in an aggregate type.
package archsimd

// BUG(go.dev/issue/83549): On amd64 and arm64, reflect panics when calling or
// creating a function that has vector or mask parameters or results, for
// example with [reflect.Value.Call] or [reflect.MakeFunc]. Calling a method
// through [reflect.Value.Method] works if the method's only vector is its
// receiver.
