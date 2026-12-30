// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build goexperiment.simdstable && !(amd64 || wasm || wasm32 || arm64)

package simd

import (
	"math"
	"math/bits"
	"simd/internal/simdfmt"
)

// State reported by VectorBits, Emulated, and HasHardwareCarrylessMultiply
// (see config.go). On GOARCHes without SIMD hardware support, operations are
// always emulated.
const (
	maxVectorSize = 128
	emulated      = true
	hwClmul       = false
	clmulImpl     = "software"
)

// LoadInt8s loads a slice into a vector. If len(s) < z.Len(), it panics.
func LoadInt8s(s []int8) (z Int8s) {
	_ = s[len(z.v)-1]
	copy(z.v[:], s)
	return z
}

// LoadInt8sPart loads n=min(len(s), z.Len()) elements from slice s as a
// vector and returns the vector and n. If len(s) < z.Len(), the
// remaining vector elements will be zero.
func LoadInt8sPart(s []int8) (z Int8s, n int) {
	n = copy(z.v[:], s)
	return z, n
}

func (x Int8s) get(i int) int8 {
	return x.v[i]
}

func (x *Int8s) set(i int, v int8) {
	x.v[i] = v
}

// Abs returns the elementwise absolute value of x.
func (x Int8s) Abs() (z Uint8s) {
	var res Uint8s
	for i := 0; i < 16; i++ {
		v := x.get(i)
		if v < 0 {
			res.set(i, uint8(-v))
		} else {
			res.set(i, uint8(v))
		}
	}
	return res
}

// Add adds x and y elementwise.
//
//	z[i] = x[i] + y[i]
func (x Int8s) Add(y Int8s) (z Int8s) {
	var res Int8s
	for i := 0; i < 16; i++ {
		res.set(i, x.get(i)+y.get(i))
	}
	return res
}

// AddSaturated adds x and y elementwise with saturation.
//
//	z[i] = sat(x[i] + y[i])
func (x Int8s) AddSaturated(y Int8s) (z Int8s) {
	var res Int8s
	for i := 0; i < 16; i++ {
		sum := int(x.get(i)) + int(y.get(i))
		if sum > math.MaxInt8 {
			res.set(i, math.MaxInt8)
		} else if sum < math.MinInt8 {
			res.set(i, math.MinInt8)
		} else {
			res.set(i, int8(sum))
		}
	}
	return res
}

// And returns the bitwise AND of x and y.
//
//	z[i] = x[i] & y[i]
func (x Int8s) And(y Int8s) (z Int8s) {
	for i := range z.v {
		z.v[i] = x.v[i] & y.v[i]
	}
	return z
}

// AndNot returns the bitwise AND NOT of x and y.
//
//	z[i] = x[i] &^ y[i]
func (x Int8s) AndNot(y Int8s) (z Int8s) {
	for i := range z.v {
		z.v[i] = x.v[i] &^ y.v[i]
	}
	return z
}

// ConcatEven concatenates the even-indexed elements of x and y.
//
//	z = {x[0], x[2], ..., x[n-2], y[0], y[2], ..., y[n-2]}, where n = x.Len()
func (x Int8s) ConcatEven(y Int8s) (z Int8s) {
	half := len(z.v) / 2
	for i := range half {
		z.v[i] = x.v[2*i]
		z.v[half+i] = y.v[2*i]
	}
	return z
}

// ConcatOdd concatenates the odd-indexed elements of x and y.
//
//	z = {x[1], x[3], ..., x[n-1], y[1], y[3], ..., y[n-1]}, where n = x.Len()
func (x Int8s) ConcatOdd(y Int8s) (z Int8s) {
	half := len(z.v) / 2
	for i := range half {
		z.v[i] = x.v[2*i+1]
		z.v[half+i] = y.v[2*i+1]
	}
	return z
}

// Equal returns a mask indicating which elements of x and y are equal.
//
//	z[i] = x[i] == y[i]
func (x Int8s) Equal(y Int8s) (z Mask8s) {
	var res Mask8s
	for i := 0; i < 16; i++ {
		if x.get(i) == y.get(i) {
			res.set(i, true)
		}
	}
	return res
}

// Greater returns a mask indicating which elements of x are greater than y.
//
//	z[i] = x[i] > y[i]
func (x Int8s) Greater(y Int8s) (z Mask8s) {
	var res Mask8s
	for i := 0; i < 16; i++ {
		if x.get(i) > y.get(i) {
			res.set(i, true)
		}
	}
	return res
}

// GreaterEqual returns a mask indicating which elements of x are greater than
// or equal to y.
//
//	z[i] = x[i] >= y[i]
func (x Int8s) GreaterEqual(y Int8s) (z Mask8s) {
	var res Mask8s
	for i := 0; i < 16; i++ {
		if x.get(i) >= y.get(i) {
			res.set(i, true)
		}
	}
	return res
}

// HiToLo returns a vector whose low half is the high half of x and whose high
// half is zero.
//
//	z = {x[n/2], x[n/2+1], ..., x[n-1], 0, ..., 0}, where n = x.Len()
func (x Int8s) HiToLo() (z Int8s) {
	copy(z.v[:8], x.v[8:])
	return z
}

// InterleaveHi interleaves the elements of the high halves of x and y.
//
//	z = {x[n/2], y[n/2], x[n/2+1], y[n/2+1], ..., x[n-1], y[n-1]}, where n = x.Len()
func (x Int8s) InterleaveHi(y Int8s) (z Int8s) {
	half := len(z.v) / 2
	for i := range half {
		z.v[2*i] = x.v[half+i]
		z.v[2*i+1] = y.v[half+i]
	}
	return z
}

// InterleaveLo interleaves the elements of the low halves of x and y.
//
//	z = {x[0], y[0], x[1], y[1], ..., x[n/2-1], y[n/2-1]}, where n = x.Len()
func (x Int8s) InterleaveLo(y Int8s) (z Int8s) {
	for i := range len(z.v) / 2 {
		z.v[2*i] = x.v[i]
		z.v[2*i+1] = y.v[i]
	}
	return z
}

// Less returns a mask indicating which elements of x are less than y.
//
//	z[i] = x[i] < y[i]
func (x Int8s) Less(y Int8s) (z Mask8s) {
	var res Mask8s
	for i := 0; i < 16; i++ {
		if x.get(i) < y.get(i) {
			res.set(i, true)
		}
	}
	return res
}

// LessEqual returns a mask indicating which elements of x are less than or
// equal to y.
//
//	z[i] = x[i] <= y[i]
func (x Int8s) LessEqual(y Int8s) (z Mask8s) {
	var res Mask8s
	for i := 0; i < 16; i++ {
		if x.get(i) <= y.get(i) {
			res.set(i, true)
		}
	}
	return res
}

// NotEqual returns a mask indicating which elements of x and y are not equal.
//
//	z[i] = x[i] != y[i]
func (x Int8s) NotEqual(y Int8s) (z Mask8s) {
	var res Mask8s
	for i := 0; i < 16; i++ {
		if x.get(i) != y.get(i) {
			res.set(i, true)
		}
	}
	return res
}

// Len returns the number of elements in x.
func (x Int8s) Len() int {
	return 16
}

// LookupOrZero permutes x, returning 0 for out-of-range indices.
//
//	if indices[i] < x.Len() {
//	    z[i] = x[indices[i]]
//	} else {
//	    z[i] = 0
//	}
func (x Int8s) LookupOrZero(indices Uint8s) (z Int8s) {
	var res Int8s
	for i := 0; i < 16; i++ {
		idx := indices.get(i)
		if idx < 16 {
			res.set(i, x.get(int(idx)))
		}
	}
	return res
}

// LookupOrZero permutes x, returning 0 for out-of-range indices.
//
//	if indices[i] < x.Len() {
//	    z[i] = x[indices[i]]
//	} else {
//	    z[i] = 0
//	}
func (x Uint8s) LookupOrZero(indices Uint8s) (z Uint8s) {
	var res Uint8s
	for i := 0; i < 16; i++ {
		idx := indices.get(i)
		if idx < 16 {
			res.set(i, x.get(int(idx)))
		}
	}
	return res
}

// Masked returns a vector with elements from x where mask is true, and zero
// elsewhere.
//
//	z[i] = if mask[i] { x[i] } else { 0 }
func (x Int8s) Masked(mask Mask8s) (z Int8s) {
	for i := range z.v {
		if mask.get(i) {
			z.v[i] = x.v[i]
		}
	}
	return z
}

// Max returns the elementwise maximum of x and y.
//
//	z[i] = max(x[i], y[i])
func (x Int8s) Max(y Int8s) (z Int8s) {
	var res Int8s
	for i := 0; i < 16; i++ {
		vx := x.get(i)
		vy := y.get(i)
		if vx > vy {
			res.set(i, vx)
		} else {
			res.set(i, vy)
		}
	}
	return res
}

// Mul returns the elementwise product of x and y.
//
//	z[i] = x[i] * y[i]
func (x Int8s) Mul(y Int8s) (z Int8s) {
	var res Int8s
	for i := 0; i < 16; i++ {
		res.set(i, x.get(i)*y.get(i))
	}
	return res
}

// IfElse returns a vector with elements from x where mask is true, and y where
// mask is false.
//
//	z[i] = if mask[i] { x[i] } else { y[i] }
func (x Int8s) IfElse(mask Mask8s, y Int8s) (z Int8s) {
	for i := range z.v {
		if mask.get(i) {
			z.v[i] = x.v[i]
		} else {
			z.v[i] = y.v[i]
		}
	}
	return z
}

// Min returns the elementwise minimum of x and y.
//
//	z[i] = min(x[i], y[i])
func (x Int8s) Min(y Int8s) (z Int8s) {
	var res Int8s
	for i := 0; i < 16; i++ {
		vx := x.get(i)
		vy := y.get(i)
		if vx < vy {
			res.set(i, vx)
		} else {
			res.set(i, vy)
		}
	}
	return res
}

// Neg returns the elementwise negation of x.
//
//	z[i] = -x[i]
func (x Int8s) Neg() (z Int8s) {
	var res Int8s
	for i := 0; i < 16; i++ {
		res.set(i, -x.get(i))
	}
	return res
}

// Not returns the bitwise negation of x.
//
//	z[i] = ^x[i]
func (x Int8s) Not() (z Int8s) {
	for i := range z.v {
		z.v[i] = ^x.v[i]
	}
	return z
}

// Or returns the bitwise OR of x and y.
//
//	z[i] = x[i] | y[i]
func (x Int8s) Or(y Int8s) (z Int8s) {
	for i := range z.v {
		z.v[i] = x.v[i] | y.v[i]
	}
	return z
}

// ReduceSum returns the scalar sum of the elements of x.
//
//	z = x[0] + x[1] + ...
func (x Int8s) ReduceSum() (z int8) {
	var res int8
	for i := 0; i < 16; i++ {
		res += x.get(i)
	}
	return res
}

// Store stores the elements of x into a slice. If len(s) < x.Len(), it panics.
func (x Int8s) Store(s []int8) {
	_ = s[len(x.v)-1]
	copy(s, x.v[:])
}

// StorePart stores n=min(len(s), x.Len()) elements of x into s and returns n.
func (x Int8s) StorePart(s []int8) (n int) {
	return copy(s, x.v[:])
}

// String returns x in the form "{x[0],x[1],...}". Each element is formatted
// like the %v format specifier.
func (x Int8s) String() string {
	var parts [16]int8
	for i := 0; i < 16; i++ {
		parts[i] = x.get(i)
	}
	return simdfmt.SliceToString(parts[:])
}

// Sub subtracts y from x elementwise.
//
//	z[i] = x[i] - y[i]
func (x Int8s) Sub(y Int8s) (z Int8s) {
	var res Int8s
	for i := 0; i < 16; i++ {
		res.set(i, x.get(i)-y.get(i))
	}
	return res
}

// SubSaturated subtracts y from x elementwise with saturation.
//
//	z[i] = sat(x[i] - y[i])
func (x Int8s) SubSaturated(y Int8s) (z Int8s) {
	var res Int8s
	for i := 0; i < 16; i++ {
		diff := int(x.get(i)) - int(y.get(i))
		if diff > math.MaxInt8 {
			res.set(i, math.MaxInt8)
		} else if diff < math.MinInt8 {
			res.set(i, math.MinInt8)
		} else {
			res.set(i, int8(diff))
		}
	}
	return res
}

// ToMask returns a mask indicating which elements of x are non-zero.
//
//	z[i] = x[i] != 0
func (x Int8s) ToMask() (z Mask8s) {
	var res Mask8s
	for i := 0; i < 16; i++ {
		if x.get(i) != 0 {
			res.set(i, true)
		}
	}
	return res
}

// Xor returns the bitwise XOR of x and y.
//
//	z[i] = x[i] ^ y[i]
func (x Int8s) Xor(y Int8s) (z Int8s) {
	for i := range z.v {
		z.v[i] = x.v[i] ^ y.v[i]
	}
	return z
}

// ConvertToUint8 converts each element of x to uint8.
//
//	z[i] = uint8(x[i])
//
// This wraps unrepresentable values.
func (x Int8s) ConvertToUint8() (z Uint8s) {
	for i := range z.v {
		z.v[i] = uint8(x.v[i])
	}
	return z
}

// ToBits reinterprets the bits of each element of x as type uint8.
func (x Int8s) ToBits() (z Uint8s) {
	for i := range z.v {
		z.v[i] = uint8(x.v[i])
	}
	return z
}

// LoadInt16s loads a slice into a vector. If len(s) < z.Len(), it panics.
func LoadInt16s(s []int16) (z Int16s) {
	_ = s[len(z.v)-1]
	copy(z.v[:], s)
	return z
}

// LoadInt16sPart loads n=min(len(s), z.Len()) elements from slice s as a
// vector and returns the vector and n. If len(s) < z.Len(), the
// remaining vector elements will be zero.
func LoadInt16sPart(s []int16) (z Int16s, n int) {
	n = copy(z.v[:], s)
	return z, n
}

func (x Int16s) get(i int) int16 {
	return x.v[i]
}

func (x *Int16s) set(i int, v int16) {
	x.v[i] = v
}

// Abs returns the elementwise absolute value of x.
func (x Int16s) Abs() (z Uint16s) {
	var res Uint16s
	for i := 0; i < 8; i++ {
		v := x.get(i)
		if v < 0 {
			res.set(i, uint16(-v))
		} else {
			res.set(i, uint16(v))
		}
	}
	return res
}

// Add adds x and y elementwise.
//
//	z[i] = x[i] + y[i]
func (x Int16s) Add(y Int16s) (z Int16s) {
	var res Int16s
	for i := 0; i < 8; i++ {
		res.set(i, x.get(i)+y.get(i))
	}
	return res
}

// AddSaturated adds x and y elementwise with saturation.
//
//	z[i] = sat(x[i] + y[i])
func (x Int16s) AddSaturated(y Int16s) (z Int16s) {
	var res Int16s
	for i := 0; i < 8; i++ {
		sum := int(x.get(i)) + int(y.get(i))
		if sum > math.MaxInt16 {
			res.set(i, math.MaxInt16)
		} else if sum < math.MinInt16 {
			res.set(i, math.MinInt16)
		} else {
			res.set(i, int16(sum))
		}
	}
	return res
}

// And returns the bitwise AND of x and y.
//
//	z[i] = x[i] & y[i]
func (x Int16s) And(y Int16s) (z Int16s) {
	for i := range z.v {
		z.v[i] = x.v[i] & y.v[i]
	}
	return z
}

// AndNot returns the bitwise AND NOT of x and y.
//
//	z[i] = x[i] &^ y[i]
func (x Int16s) AndNot(y Int16s) (z Int16s) {
	for i := range z.v {
		z.v[i] = x.v[i] &^ y.v[i]
	}
	return z
}

// DotProductPairs multiplies corresponding elements of x and y, and sums
// adjacent pairs, returning a vector of half as many elements, each with twice
// the input element size.
//
//	w[i] = x[i] * y[i]        // Double width
//	z[j] = w[2*j] + w[2*j+1]
//
// While the products can never overflow, the sum wraps on overflow.
//
// This happens in exactly one situation: if all four input elements are MinInt16.
func (x Int16s) DotProductPairs(y Int16s) (z Int32s) {
	for i := range z.v {
		z.v[i] = int32(x.v[2*i])*int32(y.v[2*i]) + int32(x.v[2*i+1])*int32(y.v[2*i+1])
	}
	return z
}

// ConcatEven concatenates the even-indexed elements of x and y.
//
//	z = {x[0], x[2], ..., x[n-2], y[0], y[2], ..., y[n-2]}, where n = x.Len()
func (x Int16s) ConcatEven(y Int16s) (z Int16s) {
	half := len(z.v) / 2
	for i := range half {
		z.v[i] = x.v[2*i]
		z.v[half+i] = y.v[2*i]
	}
	return z
}

// ConcatOdd concatenates the odd-indexed elements of x and y.
//
//	z = {x[1], x[3], ..., x[n-1], y[1], y[3], ..., y[n-1]}, where n = x.Len()
func (x Int16s) ConcatOdd(y Int16s) (z Int16s) {
	half := len(z.v) / 2
	for i := range half {
		z.v[i] = x.v[2*i+1]
		z.v[half+i] = y.v[2*i+1]
	}
	return z
}

// Equal returns a mask indicating which elements of x and y are equal.
//
//	z[i] = x[i] == y[i]
func (x Int16s) Equal(y Int16s) (z Mask16s) {
	var res Mask16s
	for i := 0; i < 8; i++ {
		if x.get(i) == y.get(i) {
			res.set(i, true)
		}
	}
	return res
}

// Greater returns a mask indicating which elements of x are greater than y.
//
//	z[i] = x[i] > y[i]
func (x Int16s) Greater(y Int16s) (z Mask16s) {
	var res Mask16s
	for i := 0; i < 8; i++ {
		if x.get(i) > y.get(i) {
			res.set(i, true)
		}
	}
	return res
}

// GreaterEqual returns a mask indicating which elements of x are greater than
// or equal to y.
//
//	z[i] = x[i] >= y[i]
func (x Int16s) GreaterEqual(y Int16s) (z Mask16s) {
	var res Mask16s
	for i := 0; i < 8; i++ {
		if x.get(i) >= y.get(i) {
			res.set(i, true)
		}
	}
	return res
}

// HiToLo returns a vector whose low half is the high half of x and whose high
// half is zero.
//
//	z = {x[n/2], x[n/2+1], ..., x[n-1], 0, ..., 0}, where n = x.Len()
func (x Int16s) HiToLo() (z Int16s) {
	copy(z.v[:4], x.v[4:])
	return z
}

// InterleaveHi interleaves the elements of the high halves of x and y.
//
//	z = {x[n/2], y[n/2], x[n/2+1], y[n/2+1], ..., x[n-1], y[n-1]}, where n = x.Len()
func (x Int16s) InterleaveHi(y Int16s) (z Int16s) {
	half := len(z.v) / 2
	for i := range half {
		z.v[2*i] = x.v[half+i]
		z.v[2*i+1] = y.v[half+i]
	}
	return z
}

// InterleaveLo interleaves the elements of the low halves of x and y.
//
//	z = {x[0], y[0], x[1], y[1], ..., x[n/2-1], y[n/2-1]}, where n = x.Len()
func (x Int16s) InterleaveLo(y Int16s) (z Int16s) {
	for i := range len(z.v) / 2 {
		z.v[2*i] = x.v[i]
		z.v[2*i+1] = y.v[i]
	}
	return z
}

// Less returns a mask indicating which elements of x are less than y.
//
//	z[i] = x[i] < y[i]
func (x Int16s) Less(y Int16s) (z Mask16s) {
	var res Mask16s
	for i := 0; i < 8; i++ {
		if x.get(i) < y.get(i) {
			res.set(i, true)
		}
	}
	return res
}

// LessEqual returns a mask indicating which elements of x are less than or
// equal to y.
//
//	z[i] = x[i] <= y[i]
func (x Int16s) LessEqual(y Int16s) (z Mask16s) {
	var res Mask16s
	for i := 0; i < 8; i++ {
		if x.get(i) <= y.get(i) {
			res.set(i, true)
		}
	}
	return res
}

// NotEqual returns a mask indicating which elements of x and y are not equal.
//
//	z[i] = x[i] != y[i]
func (x Int16s) NotEqual(y Int16s) (z Mask16s) {
	var res Mask16s
	for i := 0; i < 8; i++ {
		if x.get(i) != y.get(i) {
			res.set(i, true)
		}
	}
	return res
}

// Len returns the number of elements in x.
func (x Int16s) Len() int {
	return 8
}

// Masked returns a vector with elements from x where mask is true, and zero
// elsewhere.
//
//	z[i] = if mask[i] { x[i] } else { 0 }
func (x Int16s) Masked(mask Mask16s) (z Int16s) {
	for i := range z.v {
		if mask.get(i) {
			z.v[i] = x.v[i]
		}
	}
	return z
}

// Max returns the elementwise maximum of x and y.
//
//	z[i] = max(x[i], y[i])
func (x Int16s) Max(y Int16s) (z Int16s) {
	var res Int16s
	for i := 0; i < 8; i++ {
		vx := x.get(i)
		vy := y.get(i)
		if vx > vy {
			res.set(i, vx)
		} else {
			res.set(i, vy)
		}
	}
	return res
}

// IfElse returns a vector with elements from x where mask is true, and y where
// mask is false.
//
//	z[i] = if mask[i] { x[i] } else { y[i] }
func (x Int16s) IfElse(mask Mask16s, y Int16s) (z Int16s) {
	for i := range z.v {
		if mask.get(i) {
			z.v[i] = x.v[i]
		} else {
			z.v[i] = y.v[i]
		}
	}
	return z
}

// Min returns the elementwise minimum of x and y.
//
//	z[i] = min(x[i], y[i])
func (x Int16s) Min(y Int16s) (z Int16s) {
	var res Int16s
	for i := 0; i < 8; i++ {
		vx := x.get(i)
		vy := y.get(i)
		if vx < vy {
			res.set(i, vx)
		} else {
			res.set(i, vy)
		}
	}
	return res
}

// Mul returns the elementwise product of x and y.
//
//	z[i] = x[i] * y[i]
func (x Int16s) Mul(y Int16s) (z Int16s) {
	var res Int16s
	for i := 0; i < 8; i++ {
		res.set(i, x.get(i)*y.get(i))
	}
	return res
}

// Neg returns the elementwise negation of x.
//
//	z[i] = -x[i]
func (x Int16s) Neg() (z Int16s) {
	var res Int16s
	for i := 0; i < 8; i++ {
		res.set(i, -x.get(i))
	}
	return res
}

// Not returns the bitwise negation of x.
//
//	z[i] = ^x[i]
func (x Int16s) Not() (z Int16s) {
	for i := range z.v {
		z.v[i] = ^x.v[i]
	}
	return z
}

// Or returns the bitwise OR of x and y.
//
//	z[i] = x[i] | y[i]
func (x Int16s) Or(y Int16s) (z Int16s) {
	for i := range z.v {
		z.v[i] = x.v[i] | y.v[i]
	}
	return z
}

// ShiftAllLeft shifts each element of x left by shift bits.
// As in Go, if shift is greater than or equal to the element width, the
// result is 0.
//
//	z[i] = x[i] << shift
func (x Int16s) ShiftAllLeft(shift uint64) (z Int16s) {
	var res Int16s
	for i := 0; i < 8; i++ {
		res.set(i, x.get(i)<<shift)
	}
	return res
}

// ShiftAllRight arithmetically shifts each element of x right by shift bits.
// As in Go, if shift is greater than or equal to the element width, the
// result is 0 or -1, depending on the sign of the element.
//
//	z[i] = x[i] >> shift
func (x Int16s) ShiftAllRight(shift uint64) (z Int16s) {
	var res Int16s
	for i := 0; i < 8; i++ {
		res.set(i, x.get(i)>>shift)
	}
	return res
}

// ReduceSum returns the scalar sum of the elements of x.
//
//	z = x[0] + x[1] + ...
func (x Int16s) ReduceSum() (z int16) {
	var res int16
	for i := 0; i < 8; i++ {
		res += x.get(i)
	}
	return res
}

// Store stores the elements of x into a slice. If len(s) < x.Len(), it panics.
func (x Int16s) Store(s []int16) {
	_ = s[len(x.v)-1]
	copy(s, x.v[:])
}

// StorePart stores n=min(len(s), x.Len()) elements of x into s and returns n.
func (x Int16s) StorePart(s []int16) (n int) {
	return copy(s, x.v[:])
}

// String returns x in the form "{x[0],x[1],...}". Each element is formatted
// like the %v format specifier.
func (x Int16s) String() string {
	var parts [8]int16
	for i := 0; i < 8; i++ {
		parts[i] = x.get(i)
	}
	return simdfmt.SliceToString(parts[:])
}

// Sub subtracts y from x elementwise.
//
//	z[i] = x[i] - y[i]
func (x Int16s) Sub(y Int16s) (z Int16s) {
	var res Int16s
	for i := 0; i < 8; i++ {
		res.set(i, x.get(i)-y.get(i))
	}
	return res
}

// SubSaturated subtracts y from x elementwise with saturation.
//
//	z[i] = sat(x[i] - y[i])
func (x Int16s) SubSaturated(y Int16s) (z Int16s) {
	var res Int16s
	for i := 0; i < 8; i++ {
		diff := int(x.get(i)) - int(y.get(i))
		if diff > math.MaxInt16 {
			res.set(i, math.MaxInt16)
		} else if diff < math.MinInt16 {
			res.set(i, math.MinInt16)
		} else {
			res.set(i, int16(diff))
		}
	}
	return res
}

// ToMask returns a mask indicating which elements of x are non-zero.
//
//	z[i] = x[i] != 0
func (x Int16s) ToMask() (z Mask16s) {
	var res Mask16s
	for i := 0; i < 8; i++ {
		if x.get(i) != 0 {
			res.set(i, true)
		}
	}
	return res
}

// Xor returns the bitwise XOR of x and y.
//
//	z[i] = x[i] ^ y[i]
func (x Int16s) Xor(y Int16s) (z Int16s) {
	for i := range z.v {
		z.v[i] = x.v[i] ^ y.v[i]
	}
	return z
}

// ConvertToUint16 converts each element of x to uint16.
//
//	z[i] = uint16(x[i])
//
// This wraps unrepresentable values.
func (x Int16s) ConvertToUint16() (z Uint16s) {
	for i := range z.v {
		z.v[i] = uint16(x.v[i])
	}
	return z
}

// ToBits reinterprets the bits of each element of x as type uint16.
func (x Int16s) ToBits() (z Uint16s) {
	for i := range z.v {
		z.v[i] = uint16(x.v[i])
	}
	return z
}

// LoadInt32s loads a slice into a vector. If len(s) < z.Len(), it panics.
func LoadInt32s(s []int32) (z Int32s) {
	_ = s[len(z.v)-1]
	copy(z.v[:], s)
	return z
}

// LoadInt32sPart loads n=min(len(s), z.Len()) elements from slice s as a
// vector and returns the vector and n. If len(s) < z.Len(), the
// remaining vector elements will be zero.
func LoadInt32sPart(s []int32) (z Int32s, n int) {
	n = copy(z.v[:], s)
	return z, n
}

func (x Int32s) get(i int) int32 {
	return x.v[i]
}

func (x *Int32s) set(i int, v int32) {
	x.v[i] = v
}

// Abs returns the elementwise absolute value of x.
func (x Int32s) Abs() (z Uint32s) {
	var res Uint32s
	for i := 0; i < 4; i++ {
		v := x.get(i)
		if v < 0 {
			res.set(i, uint32(-v))
		} else {
			res.set(i, uint32(v))
		}
	}
	return res
}

// Add adds x and y elementwise.
//
//	z[i] = x[i] + y[i]
func (x Int32s) Add(y Int32s) (z Int32s) {
	var res Int32s
	for i := 0; i < 4; i++ {
		res.set(i, x.get(i)+y.get(i))
	}
	return res
}

// And returns the bitwise AND of x and y.
//
//	z[i] = x[i] & y[i]
func (x Int32s) And(y Int32s) (z Int32s) {
	for i := range z.v {
		z.v[i] = x.v[i] & y.v[i]
	}
	return z
}

// AndNot returns the bitwise AND NOT of x and y.
//
//	z[i] = x[i] &^ y[i]
func (x Int32s) AndNot(y Int32s) (z Int32s) {
	for i := range z.v {
		z.v[i] = x.v[i] &^ y.v[i]
	}
	return z
}

// ConcatEven concatenates the even-indexed elements of x and y.
//
//	z = {x[0], x[2], ..., x[n-2], y[0], y[2], ..., y[n-2]}, where n = x.Len()
func (x Int32s) ConcatEven(y Int32s) (z Int32s) {
	half := len(z.v) / 2
	for i := range half {
		z.v[i] = x.v[2*i]
		z.v[half+i] = y.v[2*i]
	}
	return z
}

// ConcatOdd concatenates the odd-indexed elements of x and y.
//
//	z = {x[1], x[3], ..., x[n-1], y[1], y[3], ..., y[n-1]}, where n = x.Len()
func (x Int32s) ConcatOdd(y Int32s) (z Int32s) {
	half := len(z.v) / 2
	for i := range half {
		z.v[i] = x.v[2*i+1]
		z.v[half+i] = y.v[2*i+1]
	}
	return z
}

// ConvertToFloat32 converts each element of x to float32.
//
//	z[i] = float32(x[i])
func (x Int32s) ConvertToFloat32() (z Float32s) {
	var res Float32s
	for i := 0; i < 4; i++ {
		res.set(i, float32(x.get(i)))
	}
	return res
}

// Equal returns a mask indicating which elements of x and y are equal.
//
//	z[i] = x[i] == y[i]
func (x Int32s) Equal(y Int32s) (z Mask32s) {
	var res Mask32s
	for i := 0; i < 4; i++ {
		if x.get(i) == y.get(i) {
			res.set(i, true)
		}
	}
	return res
}

// Greater returns a mask indicating which elements of x are greater than y.
//
//	z[i] = x[i] > y[i]
func (x Int32s) Greater(y Int32s) (z Mask32s) {
	var res Mask32s
	for i := 0; i < 4; i++ {
		if x.get(i) > y.get(i) {
			res.set(i, true)
		}
	}
	return res
}

// GreaterEqual returns a mask indicating which elements of x are greater than
// or equal to y.
//
//	z[i] = x[i] >= y[i]
func (x Int32s) GreaterEqual(y Int32s) (z Mask32s) {
	var res Mask32s
	for i := 0; i < 4; i++ {
		if x.get(i) >= y.get(i) {
			res.set(i, true)
		}
	}
	return res
}

// HiToLo returns a vector whose low half is the high half of x and whose high
// half is zero.
//
//	z = {x[n/2], x[n/2+1], ..., x[n-1], 0, ..., 0}, where n = x.Len()
func (x Int32s) HiToLo() (z Int32s) {
	copy(z.v[:2], x.v[2:])
	return z
}

// InterleaveHi interleaves the elements of the high halves of x and y.
//
//	z = {x[n/2], y[n/2], x[n/2+1], y[n/2+1], ..., x[n-1], y[n-1]}, where n = x.Len()
func (x Int32s) InterleaveHi(y Int32s) (z Int32s) {
	half := len(z.v) / 2
	for i := range half {
		z.v[2*i] = x.v[half+i]
		z.v[2*i+1] = y.v[half+i]
	}
	return z
}

// InterleaveLo interleaves the elements of the low halves of x and y.
//
//	z = {x[0], y[0], x[1], y[1], ..., x[n/2-1], y[n/2-1]}, where n = x.Len()
func (x Int32s) InterleaveLo(y Int32s) (z Int32s) {
	for i := range len(z.v) / 2 {
		z.v[2*i] = x.v[i]
		z.v[2*i+1] = y.v[i]
	}
	return z
}

// Less returns a mask indicating which elements of x are less than y.
//
//	z[i] = x[i] < y[i]
func (x Int32s) Less(y Int32s) (z Mask32s) {
	var res Mask32s
	for i := 0; i < 4; i++ {
		if x.get(i) < y.get(i) {
			res.set(i, true)
		}
	}
	return res
}

// LessEqual returns a mask indicating which elements of x are less than or
// equal to y.
//
//	z[i] = x[i] <= y[i]
func (x Int32s) LessEqual(y Int32s) (z Mask32s) {
	var res Mask32s
	for i := 0; i < 4; i++ {
		if x.get(i) <= y.get(i) {
			res.set(i, true)
		}
	}
	return res
}

// NotEqual returns a mask indicating which elements of x and y are not equal.
//
//	z[i] = x[i] != y[i]
func (x Int32s) NotEqual(y Int32s) (z Mask32s) {
	var res Mask32s
	for i := 0; i < 4; i++ {
		if x.get(i) != y.get(i) {
			res.set(i, true)
		}
	}
	return res
}

// Len returns the number of elements in x.
func (x Int32s) Len() int {
	return 4
}

// Masked returns a vector with elements from x where mask is true, and zero
// elsewhere.
//
//	z[i] = if mask[i] { x[i] } else { 0 }
func (x Int32s) Masked(mask Mask32s) (z Int32s) {
	for i := range z.v {
		if mask.get(i) {
			z.v[i] = x.v[i]
		}
	}
	return z
}

// Max returns the elementwise maximum of x and y.
//
//	z[i] = max(x[i], y[i])
func (x Int32s) Max(y Int32s) (z Int32s) {
	var res Int32s
	for i := 0; i < 4; i++ {
		vx := x.get(i)
		vy := y.get(i)
		if vx > vy {
			res.set(i, vx)
		} else {
			res.set(i, vy)
		}
	}
	return res
}

// IfElse returns a vector with elements from x where mask is true, and y where
// mask is false.
//
//	z[i] = if mask[i] { x[i] } else { y[i] }
func (x Int32s) IfElse(mask Mask32s, y Int32s) (z Int32s) {
	for i := range z.v {
		if mask.get(i) {
			z.v[i] = x.v[i]
		} else {
			z.v[i] = y.v[i]
		}
	}
	return z
}

// Min returns the elementwise minimum of x and y.
//
//	z[i] = min(x[i], y[i])
func (x Int32s) Min(y Int32s) (z Int32s) {
	var res Int32s
	for i := 0; i < 4; i++ {
		vx := x.get(i)
		vy := y.get(i)
		if vx < vy {
			res.set(i, vx)
		} else {
			res.set(i, vy)
		}
	}
	return res
}

// Mul returns the elementwise product of x and y.
//
//	z[i] = x[i] * y[i]
func (x Int32s) Mul(y Int32s) (z Int32s) {
	var res Int32s
	for i := 0; i < 4; i++ {
		res.set(i, x.get(i)*y.get(i))
	}
	return res
}

// Neg returns the elementwise negation of x.
//
//	z[i] = -x[i]
func (x Int32s) Neg() (z Int32s) {
	var res Int32s
	for i := 0; i < 4; i++ {
		res.set(i, -x.get(i))
	}
	return res
}

// Not returns the bitwise negation of x.
//
//	z[i] = ^x[i]
func (x Int32s) Not() (z Int32s) {
	for i := range z.v {
		z.v[i] = ^x.v[i]
	}
	return z
}

// Or returns the bitwise OR of x and y.
//
//	z[i] = x[i] | y[i]
func (x Int32s) Or(y Int32s) (z Int32s) {
	for i := range z.v {
		z.v[i] = x.v[i] | y.v[i]
	}
	return z
}

// ShiftAllLeft shifts each element of x left by shift bits.
// As in Go, if shift is greater than or equal to the element width, the
// result is 0.
//
//	z[i] = x[i] << shift
func (x Int32s) ShiftAllLeft(shift uint64) (z Int32s) {
	var res Int32s
	for i := 0; i < 4; i++ {
		res.set(i, x.get(i)<<shift)
	}
	return res
}

// ShiftAllRight arithmetically shifts each element of x right by shift bits.
// As in Go, if shift is greater than or equal to the element width, the
// result is 0 or -1, depending on the sign of the element.
//
//	z[i] = x[i] >> shift
func (x Int32s) ShiftAllRight(shift uint64) (z Int32s) {
	var res Int32s
	for i := 0; i < 4; i++ {
		res.set(i, x.get(i)>>shift)
	}
	return res
}

// ReduceSum returns the scalar sum of the elements of x.
//
//	z = x[0] + x[1] + ...
func (x Int32s) ReduceSum() (z int32) {
	var res int32
	for i := 0; i < 4; i++ {
		res += x.get(i)
	}
	return res
}

// Store stores the elements of x into a slice. If len(s) < x.Len(), it panics.
func (x Int32s) Store(s []int32) {
	_ = s[len(x.v)-1]
	copy(s, x.v[:])
}

// StorePart stores n=min(len(s), x.Len()) elements of x into s and returns n.
func (x Int32s) StorePart(s []int32) (n int) {
	return copy(s, x.v[:])
}

// String returns x in the form "{x[0],x[1],...}". Each element is formatted
// like the %v format specifier.
func (x Int32s) String() string {
	var parts [4]int32
	for i := 0; i < 4; i++ {
		parts[i] = x.get(i)
	}
	return simdfmt.SliceToString(parts[:])
}

// Sub subtracts y from x elementwise.
//
//	z[i] = x[i] - y[i]
func (x Int32s) Sub(y Int32s) (z Int32s) {
	var res Int32s
	for i := 0; i < 4; i++ {
		res.set(i, x.get(i)-y.get(i))
	}
	return res
}

// ToMask returns a mask indicating which elements of x are non-zero.
//
//	z[i] = x[i] != 0
func (x Int32s) ToMask() (z Mask32s) {
	var res Mask32s
	for i := 0; i < 4; i++ {
		if x.get(i) != 0 {
			res.set(i, true)
		}
	}
	return res
}

// Xor returns the bitwise XOR of x and y.
//
//	z[i] = x[i] ^ y[i]
func (x Int32s) Xor(y Int32s) (z Int32s) {
	for i := range z.v {
		z.v[i] = x.v[i] ^ y.v[i]
	}
	return z
}

// ConvertToUint32 converts each element of x to uint32.
//
//	z[i] = uint32(x[i])
//
// This wraps unrepresentable values.
func (x Int32s) ConvertToUint32() (z Uint32s) {
	for i := range z.v {
		z.v[i] = uint32(x.v[i])
	}
	return z
}

// ToBits reinterprets the bits of each element of x as type uint32.
func (x Int32s) ToBits() (z Uint32s) {
	for i := range z.v {
		z.v[i] = uint32(x.v[i])
	}
	return z
}

// LoadInt64s loads a slice into a vector. If len(s) < z.Len(), it panics.
func LoadInt64s(s []int64) (z Int64s) {
	_ = s[len(z.v)-1]
	copy(z.v[:], s)
	return z
}

// LoadInt64sPart loads n=min(len(s), z.Len()) elements from slice s as a
// vector and returns the vector and n. If len(s) < z.Len(), the
// remaining vector elements will be zero.
func LoadInt64sPart(s []int64) (z Int64s, n int) {
	n = copy(z.v[:], s)
	return z, n
}

func (x Int64s) get(i int) int64 {
	return x.v[i]
}

func (x *Int64s) set(i int, v int64) {
	x.v[i] = v
}

// Abs returns the elementwise absolute value of x.
func (x Int64s) Abs() (z Uint64s) {
	var res Uint64s
	for i := 0; i < 2; i++ {
		v := x.get(i)
		if v < 0 {
			res.set(i, uint64(-v))
		} else {
			res.set(i, uint64(v))
		}
	}
	return res
}

// Add adds x and y elementwise.
//
//	z[i] = x[i] + y[i]
func (x Int64s) Add(y Int64s) (z Int64s) {
	for i := range z.v {
		z.v[i] = x.v[i] + y.v[i]
	}
	return z
}

// And returns the bitwise AND of x and y.
//
//	z[i] = x[i] & y[i]
func (x Int64s) And(y Int64s) (z Int64s) {
	for i := range z.v {
		z.v[i] = x.v[i] & y.v[i]
	}
	return z
}

// AndNot returns the bitwise AND NOT of x and y.
//
//	z[i] = x[i] &^ y[i]
func (x Int64s) AndNot(y Int64s) (z Int64s) {
	for i := range z.v {
		z.v[i] = x.v[i] &^ y.v[i]
	}
	return z
}

// ConcatEven concatenates the even-indexed elements of x and y.
//
//	z = {x[0], x[2], ..., x[n-2], y[0], y[2], ..., y[n-2]}, where n = x.Len()
func (x Int64s) ConcatEven(y Int64s) (z Int64s) {
	half := len(z.v) / 2
	for i := range half {
		z.v[i] = x.v[2*i]
		z.v[half+i] = y.v[2*i]
	}
	return z
}

// ConcatOdd concatenates the odd-indexed elements of x and y.
//
//	z = {x[1], x[3], ..., x[n-1], y[1], y[3], ..., y[n-1]}, where n = x.Len()
func (x Int64s) ConcatOdd(y Int64s) (z Int64s) {
	half := len(z.v) / 2
	for i := range half {
		z.v[i] = x.v[2*i+1]
		z.v[half+i] = y.v[2*i+1]
	}
	return z
}

// Equal returns a mask indicating which elements of x and y are equal.
//
//	z[i] = x[i] == y[i]
func (x Int64s) Equal(y Int64s) (z Mask64s) {
	for i := range x.v {
		z.set(i, x.v[i] == y.v[i])
	}
	return z
}

// Greater returns a mask indicating which elements of x are greater than y.
//
//	z[i] = x[i] > y[i]
func (x Int64s) Greater(y Int64s) (z Mask64s) {
	for i := range x.v {
		z.set(i, x.v[i] > y.v[i])
	}
	return z
}

// GreaterEqual returns a mask indicating which elements of x are greater than
// or equal to y.
//
//	z[i] = x[i] >= y[i]
func (x Int64s) GreaterEqual(y Int64s) (z Mask64s) {
	for i := range x.v {
		z.set(i, x.v[i] >= y.v[i])
	}
	return z
}

// HiToLo returns a vector whose low half is the high half of x and whose high
// half is zero.
//
//	z = {x[n/2], x[n/2+1], ..., x[n-1], 0, ..., 0}, where n = x.Len()
func (x Int64s) HiToLo() (z Int64s) {
	copy(z.v[:1], x.v[1:])
	return z
}

// InterleaveHi interleaves the elements of the high halves of x and y.
//
//	z = {x[n/2], y[n/2], x[n/2+1], y[n/2+1], ..., x[n-1], y[n-1]}, where n = x.Len()
func (x Int64s) InterleaveHi(y Int64s) (z Int64s) {
	half := len(z.v) / 2
	for i := range half {
		z.v[2*i] = x.v[half+i]
		z.v[2*i+1] = y.v[half+i]
	}
	return z
}

// InterleaveLo interleaves the elements of the low halves of x and y.
//
//	z = {x[0], y[0], x[1], y[1], ..., x[n/2-1], y[n/2-1]}, where n = x.Len()
func (x Int64s) InterleaveLo(y Int64s) (z Int64s) {
	for i := range len(z.v) / 2 {
		z.v[2*i] = x.v[i]
		z.v[2*i+1] = y.v[i]
	}
	return z
}

// Less returns a mask indicating which elements of x are less than y.
//
//	z[i] = x[i] < y[i]
func (x Int64s) Less(y Int64s) (z Mask64s) {
	for i := range x.v {
		z.set(i, x.v[i] < y.v[i])
	}
	return z
}

// LessEqual returns a mask indicating which elements of x are less than or
// equal to y.
//
//	z[i] = x[i] <= y[i]
func (x Int64s) LessEqual(y Int64s) (z Mask64s) {
	for i := range x.v {
		z.set(i, x.v[i] <= y.v[i])
	}
	return z
}

// NotEqual returns a mask indicating which elements of x and y are not equal.
//
//	z[i] = x[i] != y[i]
func (x Int64s) NotEqual(y Int64s) (z Mask64s) {
	for i := range x.v {
		z.set(i, x.v[i] != y.v[i])
	}
	return z
}

// Len returns the number of elements in x.
func (x Int64s) Len() int {
	return 2
}

// Masked returns a vector with elements from x where mask is true, and zero
// elsewhere.
//
//	z[i] = if mask[i] { x[i] } else { 0 }
func (x Int64s) Masked(mask Mask64s) (z Int64s) {
	for i := range z.v {
		if mask.get(i) {
			z.v[i] = x.v[i]
		}
	}
	return z
}

// IfElse returns a vector with elements from x where mask is true, and y where
// mask is false.
//
//	z[i] = if mask[i] { x[i] } else { y[i] }
func (x Int64s) IfElse(mask Mask64s, y Int64s) (z Int64s) {
	for i := range z.v {
		if mask.get(i) {
			z.v[i] = x.v[i]
		} else {
			z.v[i] = y.v[i]
		}
	}
	return z
}

// Neg returns the elementwise negation of x.
//
//	z[i] = -x[i]
func (x Int64s) Neg() (z Int64s) {
	for i := range z.v {
		z.v[i] = -x.v[i]
	}
	return z
}

// Not returns the bitwise negation of x.
//
//	z[i] = ^x[i]
func (x Int64s) Not() (z Int64s) {
	for i := range z.v {
		z.v[i] = ^x.v[i]
	}
	return z
}

// Or returns the bitwise OR of x and y.
//
//	z[i] = x[i] | y[i]
func (x Int64s) Or(y Int64s) (z Int64s) {
	for i := range z.v {
		z.v[i] = x.v[i] | y.v[i]
	}
	return z
}

// ShiftAllLeft shifts each element of x left by shift bits.
// As in Go, if shift is greater than or equal to the element width, the
// result is 0.
//
//	z[i] = x[i] << shift
func (x Int64s) ShiftAllLeft(shift uint64) (z Int64s) {
	for i := range z.v {
		z.v[i] = x.v[i] << shift
	}
	return z
}

// ShiftAllRight arithmetically shifts each element of x right by shift bits.
// As in Go, if shift is greater than or equal to the element width, the
// result is 0 or -1, depending on the sign of the element.
//
//	z[i] = x[i] >> shift
func (x Int64s) ShiftAllRight(shift uint64) (z Int64s) {
	var res Int64s
	for i := 0; i < 2; i++ {
		res.set(i, x.get(i)>>shift)
	}
	return res
}

// Store stores the elements of x into a slice. If len(s) < x.Len(), it panics.
func (x Int64s) Store(s []int64) {
	_ = s[len(x.v)-1]
	copy(s, x.v[:])
}

// StorePart stores n=min(len(s), x.Len()) elements of x into s and returns n.
func (x Int64s) StorePart(s []int64) (n int) {
	return copy(s, x.v[:])
}

// String returns x in the form "{x[0],x[1],...}". Each element is formatted
// like the %v format specifier.
func (x Int64s) String() string {
	return simdfmt.SliceToString(x.v[:])
}

// Sub subtracts y from x elementwise.
//
//	z[i] = x[i] - y[i]
func (x Int64s) Sub(y Int64s) (z Int64s) {
	for i := range z.v {
		z.v[i] = x.v[i] - y.v[i]
	}
	return z
}

// ToMask returns a mask indicating which elements of x are non-zero.
//
//	z[i] = x[i] != 0
func (x Int64s) ToMask() (z Mask64s) {
	for i := range x.v {
		z.set(i, x.v[i] != 0)
	}
	return z
}

// Xor returns the bitwise XOR of x and y.
//
//	z[i] = x[i] ^ y[i]
func (x Int64s) Xor(y Int64s) (z Int64s) {
	for i := range z.v {
		z.v[i] = x.v[i] ^ y.v[i]
	}
	return z
}

// ConvertToUint64 converts each element of x to uint64.
//
//	z[i] = uint64(x[i])
//
// This wraps unrepresentable values.
func (x Int64s) ConvertToUint64() (z Uint64s) {
	for i := range z.v {
		z.v[i] = uint64(x.v[i])
	}
	return z
}

// ToBits reinterprets the bits of each element of x as type uint64.
func (x Int64s) ToBits() (z Uint64s) {
	for i := range z.v {
		z.v[i] = uint64(x.v[i])
	}
	return z
}

// LoadUint8s loads a slice into a vector. If len(s) < z.Len(), it panics.
func LoadUint8s(s []uint8) (z Uint8s) {
	_ = s[len(z.v)-1]
	copy(z.v[:], s)
	return z
}

// LoadUint8sPart loads n=min(len(s), z.Len()) elements from slice s as a
// vector and returns the vector and n. If len(s) < z.Len(), the
// remaining vector elements will be zero.
func LoadUint8sPart(s []uint8) (z Uint8s, n int) {
	n = copy(z.v[:], s)
	return z, n
}

func (x Uint8s) get(i int) uint8 {
	return x.v[i]
}

func (x *Uint8s) set(i int, v uint8) {
	x.v[i] = v
}

// Add adds x and y elementwise.
//
//	z[i] = x[i] + y[i]
func (x Uint8s) Add(y Uint8s) (z Uint8s) {
	var res Uint8s
	for i := 0; i < 16; i++ {
		res.set(i, x.get(i)+y.get(i))
	}
	return res
}

// AddSaturated adds x and y elementwise with saturation.
//
//	z[i] = sat(x[i] + y[i])
func (x Uint8s) AddSaturated(y Uint8s) (z Uint8s) {
	var res Uint8s
	for i := 0; i < 16; i++ {
		sum := int(x.get(i)) + int(y.get(i))
		if sum > math.MaxUint8 {
			res.set(i, math.MaxUint8)
		} else {
			res.set(i, uint8(sum))
		}
	}
	return res
}

// And returns the bitwise AND of x and y.
//
//	z[i] = x[i] & y[i]
func (x Uint8s) And(y Uint8s) (z Uint8s) {
	for i := range z.v {
		z.v[i] = x.v[i] & y.v[i]
	}
	return z
}

// AndNot returns the bitwise AND NOT of x and y.
//
//	z[i] = x[i] &^ y[i]
func (x Uint8s) AndNot(y Uint8s) (z Uint8s) {
	for i := range z.v {
		z.v[i] = x.v[i] &^ y.v[i]
	}
	return z
}

// ConcatEven concatenates the even-indexed elements of x and y.
//
//	z = {x[0], x[2], ..., x[n-2], y[0], y[2], ..., y[n-2]}, where n = x.Len()
func (x Uint8s) ConcatEven(y Uint8s) (z Uint8s) {
	half := len(z.v) / 2
	for i := range half {
		z.v[i] = x.v[2*i]
		z.v[half+i] = y.v[2*i]
	}
	return z
}

// ConcatOdd concatenates the odd-indexed elements of x and y.
//
//	z = {x[1], x[3], ..., x[n-1], y[1], y[3], ..., y[n-1]}, where n = x.Len()
func (x Uint8s) ConcatOdd(y Uint8s) (z Uint8s) {
	half := len(z.v) / 2
	for i := range half {
		z.v[i] = x.v[2*i+1]
		z.v[half+i] = y.v[2*i+1]
	}
	return z
}

// Average returns the elementwise average of x and y, rounded toward +∞.
//
//	z[i] = (x[i] + y[i] + 1) / 2
func (x Uint8s) Average(y Uint8s) (z Uint8s) {
	var res Uint8s
	for i := 0; i < 16; i++ {
		res.set(i, uint8((int(x.get(i))+int(y.get(i))+1)>>1))
	}
	return res
}

// Equal returns a mask indicating which elements of x and y are equal.
//
//	z[i] = x[i] == y[i]
func (x Uint8s) Equal(y Uint8s) (z Mask8s) {
	var res Mask8s
	for i := 0; i < 16; i++ {
		if x.get(i) == y.get(i) {
			res.set(i, true)
		}
	}
	return res
}

// Greater returns a mask indicating which elements of x are greater than y.
//
//	z[i] = x[i] > y[i]
func (x Uint8s) Greater(y Uint8s) (z Mask8s) {
	var res Mask8s
	for i := 0; i < 16; i++ {
		if x.get(i) > y.get(i) {
			res.set(i, true)
		}
	}
	return res
}

// GreaterEqual returns a mask indicating which elements of x are greater than
// or equal to y.
//
//	z[i] = x[i] >= y[i]
func (x Uint8s) GreaterEqual(y Uint8s) (z Mask8s) {
	var res Mask8s
	for i := 0; i < 16; i++ {
		if x.get(i) >= y.get(i) {
			res.set(i, true)
		}
	}
	return res
}

// HiToLo returns a vector whose low half is the high half of x and whose high
// half is zero.
//
//	z = {x[n/2], x[n/2+1], ..., x[n-1], 0, ..., 0}, where n = x.Len()
func (x Uint8s) HiToLo() (z Uint8s) {
	copy(z.v[:8], x.v[8:])
	return z
}

// InterleaveHi interleaves the elements of the high halves of x and y.
//
//	z = {x[n/2], y[n/2], x[n/2+1], y[n/2+1], ..., x[n-1], y[n-1]}, where n = x.Len()
func (x Uint8s) InterleaveHi(y Uint8s) (z Uint8s) {
	half := len(z.v) / 2
	for i := range half {
		z.v[2*i] = x.v[half+i]
		z.v[2*i+1] = y.v[half+i]
	}
	return z
}

// InterleaveLo interleaves the elements of the low halves of x and y.
//
//	z = {x[0], y[0], x[1], y[1], ..., x[n/2-1], y[n/2-1]}, where n = x.Len()
func (x Uint8s) InterleaveLo(y Uint8s) (z Uint8s) {
	for i := range len(z.v) / 2 {
		z.v[2*i] = x.v[i]
		z.v[2*i+1] = y.v[i]
	}
	return z
}

// Less returns a mask indicating which elements of x are less than y.
//
//	z[i] = x[i] < y[i]
func (x Uint8s) Less(y Uint8s) (z Mask8s) {
	var res Mask8s
	for i := 0; i < 16; i++ {
		if x.get(i) < y.get(i) {
			res.set(i, true)
		}
	}
	return res
}

// LessEqual returns a mask indicating which elements of x are less than or
// equal to y.
//
//	z[i] = x[i] <= y[i]
func (x Uint8s) LessEqual(y Uint8s) (z Mask8s) {
	var res Mask8s
	for i := 0; i < 16; i++ {
		if x.get(i) <= y.get(i) {
			res.set(i, true)
		}
	}
	return res
}

// NotEqual returns a mask indicating which elements of x and y are not equal.
//
//	z[i] = x[i] != y[i]
func (x Uint8s) NotEqual(y Uint8s) (z Mask8s) {
	var res Mask8s
	for i := 0; i < 16; i++ {
		if x.get(i) != y.get(i) {
			res.set(i, true)
		}
	}
	return res
}

// Len returns the number of elements in x.
func (x Uint8s) Len() int {
	return 16
}

// Masked returns a vector with elements from x where mask is true, and zero
// elsewhere.
//
//	z[i] = if mask[i] { x[i] } else { 0 }
func (x Uint8s) Masked(mask Mask8s) (z Uint8s) {
	for i := range z.v {
		if mask.get(i) {
			z.v[i] = x.v[i]
		}
	}
	return z
}

// Max returns the elementwise maximum of x and y.
//
//	z[i] = max(x[i], y[i])
func (x Uint8s) Max(y Uint8s) (z Uint8s) {
	var res Uint8s
	for i := 0; i < 16; i++ {
		vx := x.get(i)
		vy := y.get(i)
		if vx > vy {
			res.set(i, vx)
		} else {
			res.set(i, vy)
		}
	}
	return res
}

// IfElse returns a vector with elements from x where mask is true, and y where
// mask is false.
//
//	z[i] = if mask[i] { x[i] } else { y[i] }
func (x Uint8s) IfElse(mask Mask8s, y Uint8s) (z Uint8s) {
	for i := range z.v {
		if mask.get(i) {
			z.v[i] = x.v[i]
		} else {
			z.v[i] = y.v[i]
		}
	}
	return z
}

// Min returns the elementwise minimum of x and y.
//
//	z[i] = min(x[i], y[i])
func (x Uint8s) Min(y Uint8s) (z Uint8s) {
	var res Uint8s
	for i := 0; i < 16; i++ {
		vx := x.get(i)
		vy := y.get(i)
		if vx < vy {
			res.set(i, vx)
		} else {
			res.set(i, vy)
		}
	}
	return res
}

// Mul returns the elementwise product of x and y.
//
//	z[i] = x[i] * y[i]
func (x Uint8s) Mul(y Uint8s) (z Uint8s) {
	var res Uint8s
	for i := 0; i < 16; i++ {
		res.set(i, x.get(i)*y.get(i))
	}
	return res
}

// Not returns the bitwise negation of x.
//
//	z[i] = ^x[i]
func (x Uint8s) Not() (z Uint8s) {
	for i := range z.v {
		z.v[i] = ^x.v[i]
	}
	return z
}

// Or returns the bitwise OR of x and y.
//
//	z[i] = x[i] | y[i]
func (x Uint8s) Or(y Uint8s) (z Uint8s) {
	for i := range z.v {
		z.v[i] = x.v[i] | y.v[i]
	}
	return z
}

// ReduceSum returns the scalar sum of the elements of x.
//
//	z = x[0] + x[1] + ...
func (x Uint8s) ReduceSum() (z uint8) {
	var res uint8
	for i := 0; i < 16; i++ {
		res += x.get(i)
	}
	return res
}

// Store stores the elements of x into a slice. If len(s) < x.Len(), it panics.
func (x Uint8s) Store(s []uint8) {
	_ = s[len(x.v)-1]
	copy(s, x.v[:])
}

// StorePart stores n=min(len(s), x.Len()) elements of x into s and returns n.
func (x Uint8s) StorePart(s []uint8) (n int) {
	return copy(s, x.v[:])
}

// String returns x in the form "{x[0],x[1],...}". Each element is formatted
// like the %v format specifier.
func (x Uint8s) String() string {
	var parts [16]uint8
	for i := 0; i < 16; i++ {
		parts[i] = x.get(i)
	}
	return simdfmt.SliceToString(parts[:])
}

// Sub subtracts y from x elementwise.
//
//	z[i] = x[i] - y[i]
func (x Uint8s) Sub(y Uint8s) (z Uint8s) {
	var res Uint8s
	for i := 0; i < 16; i++ {
		res.set(i, x.get(i)-y.get(i))
	}
	return res
}

// SubSaturated subtracts y from x elementwise with saturation.
//
//	z[i] = sat(x[i] - y[i])
func (x Uint8s) SubSaturated(y Uint8s) (z Uint8s) {
	var res Uint8s
	for i := 0; i < 16; i++ {
		vx := x.get(i)
		vy := y.get(i)
		if vx < vy {
			res.set(i, 0)
		} else {
			res.set(i, vx-vy)
		}
	}
	return res
}

// Xor returns the bitwise XOR of x and y.
//
//	z[i] = x[i] ^ y[i]
func (x Uint8s) Xor(y Uint8s) (z Uint8s) {
	for i := range z.v {
		z.v[i] = x.v[i] ^ y.v[i]
	}
	return z
}

// BitsToInt8 reinterprets the bits of each element of x as type int8.
func (x Uint8s) BitsToInt8() (z Int8s) {
	for i := range z.v {
		z.v[i] = int8(x.v[i])
	}
	return z
}

// ConvertToInt8 converts each element of x to int8.
//
//	z[i] = int8(x[i])
//
// This wraps unrepresentable values.
func (x Uint8s) ConvertToInt8() (z Int8s) {
	for i := range z.v {
		z.v[i] = int8(x.v[i])
	}
	return z
}

// ReshapeToUint16s reinterprets the bits of x as a Uint16s vector.
//
// Both the vector elements and the bits of each element are interpreted in
// little endian order.
//
//	⋯     x[3]      x[2]      x[1]      x[0]
//	⋯ | 7  .. 0 | 7  .. 0 | 7  .. 0 | 7  .. 0 |
//	⋯ | 15     ....     0 | 15     ....     0 |
//	⋯          z[1]                z[0]
func (x Uint8s) ReshapeToUint16s() (z Uint16s) {
	wordsToLanes(lanesToWords(x.v[:]), z.v[:])
	return z
}

// ReshapeToUint32s reinterprets the bits of x as a Uint32s vector.
//
// Both the vector elements and the bits of each element are interpreted in
// little endian order.
//
//	⋯     x[7]      x[6]      x[5]      x[4]      x[3]      x[2]      x[1]      x[0]
//	⋯ | 7  .. 0 | 7  .. 0 | 7  .. 0 | 7  .. 0 | 7  .. 0 | 7  .. 0 | 7  .. 0 | 7  .. 0 |
//	⋯ | 31               ....               0 | 31               ....               0 |
//	⋯                    z[1]                                    z[0]
func (x Uint8s) ReshapeToUint32s() (z Uint32s) {
	wordsToLanes(lanesToWords(x.v[:]), z.v[:])
	return z
}

// ReshapeToUint64s reinterprets the bits of x as a Uint64s vector.
//
// Both the vector elements and the bits of each element are interpreted in
// little endian order.
//
//	⋯    x[15]     x[14]    ⋯     x[9]      x[8]      x[7]      x[6]    ⋯     x[1]      x[0]
//	⋯ | 7  .. 0 | 7  .. 0 | ⋯ | 7  .. 0 | 7  .. 0 | 7  .. 0 | 7  .. 0 | ⋯ | 7  .. 0 | 7  .. 0 |
//	⋯ | 63                 ....                 0 | 63                 ....                 0 |
//	⋯                      z[1]                                        z[0]
func (x Uint8s) ReshapeToUint64s() (z Uint64s) {
	wordsToLanes(lanesToWords(x.v[:]), z.v[:])
	return z
}

// LoadUint16s loads a slice into a vector. If len(s) < z.Len(), it panics.
func LoadUint16s(s []uint16) (z Uint16s) {
	_ = s[len(z.v)-1]
	copy(z.v[:], s)
	return z
}

// LoadUint16sPart loads n=min(len(s), z.Len()) elements from slice s as a
// vector and returns the vector and n. If len(s) < z.Len(), the
// remaining vector elements will be zero.
func LoadUint16sPart(s []uint16) (z Uint16s, n int) {
	n = copy(z.v[:], s)
	return z, n
}

func (x Uint16s) get(i int) uint16 {
	return x.v[i]
}

func (x *Uint16s) set(i int, v uint16) {
	x.v[i] = v
}

// Add adds x and y elementwise.
//
//	z[i] = x[i] + y[i]
func (x Uint16s) Add(y Uint16s) (z Uint16s) {
	var res Uint16s
	for i := 0; i < 8; i++ {
		res.set(i, x.get(i)+y.get(i))
	}
	return res
}

// AddSaturated adds x and y elementwise with saturation.
//
//	z[i] = sat(x[i] + y[i])
func (x Uint16s) AddSaturated(y Uint16s) (z Uint16s) {
	var res Uint16s
	for i := 0; i < 8; i++ {
		sum := int(x.get(i)) + int(y.get(i))
		if sum > math.MaxUint16 {
			res.set(i, math.MaxUint16)
		} else {
			res.set(i, uint16(sum))
		}
	}
	return res
}

// And returns the bitwise AND of x and y.
//
//	z[i] = x[i] & y[i]
func (x Uint16s) And(y Uint16s) (z Uint16s) {
	for i := range z.v {
		z.v[i] = x.v[i] & y.v[i]
	}
	return z
}

// AndNot returns the bitwise AND NOT of x and y.
//
//	z[i] = x[i] &^ y[i]
func (x Uint16s) AndNot(y Uint16s) (z Uint16s) {
	for i := range z.v {
		z.v[i] = x.v[i] &^ y.v[i]
	}
	return z
}

// ConcatEven concatenates the even-indexed elements of x and y.
//
//	z = {x[0], x[2], ..., x[n-2], y[0], y[2], ..., y[n-2]}, where n = x.Len()
func (x Uint16s) ConcatEven(y Uint16s) (z Uint16s) {
	half := len(z.v) / 2
	for i := range half {
		z.v[i] = x.v[2*i]
		z.v[half+i] = y.v[2*i]
	}
	return z
}

// ConcatOdd concatenates the odd-indexed elements of x and y.
//
//	z = {x[1], x[3], ..., x[n-1], y[1], y[3], ..., y[n-1]}, where n = x.Len()
func (x Uint16s) ConcatOdd(y Uint16s) (z Uint16s) {
	half := len(z.v) / 2
	for i := range half {
		z.v[i] = x.v[2*i+1]
		z.v[half+i] = y.v[2*i+1]
	}
	return z
}

// Average returns the elementwise average of x and y, rounded toward +∞.
//
//	z[i] = (x[i] + y[i] + 1) / 2
func (x Uint16s) Average(y Uint16s) (z Uint16s) {
	var res Uint16s
	for i := 0; i < 8; i++ {
		res.set(i, uint16((int(x.get(i))+int(y.get(i))+1)>>1))
	}
	return res
}

// Equal returns a mask indicating which elements of x and y are equal.
//
//	z[i] = x[i] == y[i]
func (x Uint16s) Equal(y Uint16s) (z Mask16s) {
	var res Mask16s
	for i := 0; i < 8; i++ {
		if x.get(i) == y.get(i) {
			res.set(i, true)
		}
	}
	return res
}

// Greater returns a mask indicating which elements of x are greater than y.
//
//	z[i] = x[i] > y[i]
func (x Uint16s) Greater(y Uint16s) (z Mask16s) {
	var res Mask16s
	for i := 0; i < 8; i++ {
		if x.get(i) > y.get(i) {
			res.set(i, true)
		}
	}
	return res
}

// GreaterEqual returns a mask indicating which elements of x are greater than
// or equal to y.
//
//	z[i] = x[i] >= y[i]
func (x Uint16s) GreaterEqual(y Uint16s) (z Mask16s) {
	var res Mask16s
	for i := 0; i < 8; i++ {
		if x.get(i) >= y.get(i) {
			res.set(i, true)
		}
	}
	return res
}

// HiToLo returns a vector whose low half is the high half of x and whose high
// half is zero.
//
//	z = {x[n/2], x[n/2+1], ..., x[n-1], 0, ..., 0}, where n = x.Len()
func (x Uint16s) HiToLo() (z Uint16s) {
	copy(z.v[:4], x.v[4:])
	return z
}

// InterleaveHi interleaves the elements of the high halves of x and y.
//
//	z = {x[n/2], y[n/2], x[n/2+1], y[n/2+1], ..., x[n-1], y[n-1]}, where n = x.Len()
func (x Uint16s) InterleaveHi(y Uint16s) (z Uint16s) {
	half := len(z.v) / 2
	for i := range half {
		z.v[2*i] = x.v[half+i]
		z.v[2*i+1] = y.v[half+i]
	}
	return z
}

// InterleaveLo interleaves the elements of the low halves of x and y.
//
//	z = {x[0], y[0], x[1], y[1], ..., x[n/2-1], y[n/2-1]}, where n = x.Len()
func (x Uint16s) InterleaveLo(y Uint16s) (z Uint16s) {
	for i := range len(z.v) / 2 {
		z.v[2*i] = x.v[i]
		z.v[2*i+1] = y.v[i]
	}
	return z
}

// Less returns a mask indicating which elements of x are less than y.
//
//	z[i] = x[i] < y[i]
func (x Uint16s) Less(y Uint16s) (z Mask16s) {
	var res Mask16s
	for i := 0; i < 8; i++ {
		if x.get(i) < y.get(i) {
			res.set(i, true)
		}
	}
	return res
}

// LessEqual returns a mask indicating which elements of x are less than or
// equal to y.
//
//	z[i] = x[i] <= y[i]
func (x Uint16s) LessEqual(y Uint16s) (z Mask16s) {
	var res Mask16s
	for i := 0; i < 8; i++ {
		if x.get(i) <= y.get(i) {
			res.set(i, true)
		}
	}
	return res
}

// NotEqual returns a mask indicating which elements of x and y are not equal.
//
//	z[i] = x[i] != y[i]
func (x Uint16s) NotEqual(y Uint16s) (z Mask16s) {
	var res Mask16s
	for i := 0; i < 8; i++ {
		if x.get(i) != y.get(i) {
			res.set(i, true)
		}
	}
	return res
}

// Len returns the number of elements in x.
func (x Uint16s) Len() int {
	return 8
}

// Masked returns a vector with elements from x where mask is true, and zero
// elsewhere.
//
//	z[i] = if mask[i] { x[i] } else { 0 }
func (x Uint16s) Masked(mask Mask16s) (z Uint16s) {
	for i := range z.v {
		if mask.get(i) {
			z.v[i] = x.v[i]
		}
	}
	return z
}

// Max returns the elementwise maximum of x and y.
//
//	z[i] = max(x[i], y[i])
func (x Uint16s) Max(y Uint16s) (z Uint16s) {
	var res Uint16s
	for i := 0; i < 8; i++ {
		vx := x.get(i)
		vy := y.get(i)
		if vx > vy {
			res.set(i, vx)
		} else {
			res.set(i, vy)
		}
	}
	return res
}

// IfElse returns a vector with elements from x where mask is true, and y where
// mask is false.
//
//	z[i] = if mask[i] { x[i] } else { y[i] }
func (x Uint16s) IfElse(mask Mask16s, y Uint16s) (z Uint16s) {
	for i := range z.v {
		if mask.get(i) {
			z.v[i] = x.v[i]
		} else {
			z.v[i] = y.v[i]
		}
	}
	return z
}

// Min returns the elementwise minimum of x and y.
//
//	z[i] = min(x[i], y[i])
func (x Uint16s) Min(y Uint16s) (z Uint16s) {
	var res Uint16s
	for i := 0; i < 8; i++ {
		vx := x.get(i)
		vy := y.get(i)
		if vx < vy {
			res.set(i, vx)
		} else {
			res.set(i, vy)
		}
	}
	return res
}

// Mul returns the elementwise product of x and y.
//
//	z[i] = x[i] * y[i]
func (x Uint16s) Mul(y Uint16s) (z Uint16s) {
	var res Uint16s
	for i := 0; i < 8; i++ {
		res.set(i, x.get(i)*y.get(i))
	}
	return res
}

// Not returns the bitwise negation of x.
//
//	z[i] = ^x[i]
func (x Uint16s) Not() (z Uint16s) {
	for i := range z.v {
		z.v[i] = ^x.v[i]
	}
	return z
}

// Or returns the bitwise OR of x and y.
//
//	z[i] = x[i] | y[i]
func (x Uint16s) Or(y Uint16s) (z Uint16s) {
	for i := range z.v {
		z.v[i] = x.v[i] | y.v[i]
	}
	return z
}

// ShiftAllLeft shifts each element of x left by shift bits.
// As in Go, if shift is greater than or equal to the element width, the
// result is 0.
//
//	z[i] = x[i] << shift
func (x Uint16s) ShiftAllLeft(shift uint64) (z Uint16s) {
	var res Uint16s
	for i := 0; i < 8; i++ {
		res.set(i, x.get(i)<<shift)
	}
	return res
}

// ShiftAllRight logically shifts each element of x right by shift bits.
// As in Go, if shift is greater than or equal to the element width, the
// result is 0.
//
//	z[i] = x[i] >> shift
func (x Uint16s) ShiftAllRight(shift uint64) (z Uint16s) {
	var res Uint16s
	for i := 0; i < 8; i++ {
		res.set(i, x.get(i)>>shift)
	}
	return res
}

// RotateAllLeft rotates each element of x left by shift bits.
//
//	z[i] = rotateLeft(x[i], shift)
func (x Uint16s) RotateAllLeft(shift uint64) (z Uint16s) {
	var res Uint16s
	d := shift & 15
	for i := 0; i < 8; i++ {
		u := x.get(i)
		r := (u << d) | (u >> ((16 - d) & 15))
		res.set(i, r)
	}
	return res
}

// RotateAllRight rotates each element of x right by shift bits.
//
//	z[i] = rotateRight(x[i], shift)
func (x Uint16s) RotateAllRight(shift uint64) (z Uint16s) {
	var res Uint16s
	d := shift & 15
	for i := 0; i < 8; i++ {
		u := x.get(i)
		r := (u >> d) | (u << ((16 - d) & 15))
		res.set(i, r)
	}
	return res
}

// ReduceSum returns the scalar sum of the elements of x.
//
//	z = x[0] + x[1] + ...
func (x Uint16s) ReduceSum() (z uint16) {
	var res uint16
	for i := 0; i < 8; i++ {
		res += x.get(i)
	}
	return res
}

// Store stores the elements of x into a slice. If len(s) < x.Len(), it panics.
func (x Uint16s) Store(s []uint16) {
	_ = s[len(x.v)-1]
	copy(s, x.v[:])
}

// StorePart stores n=min(len(s), x.Len()) elements of x into s and returns n.
func (x Uint16s) StorePart(s []uint16) (n int) {
	return copy(s, x.v[:])
}

// String returns x in the form "{x[0],x[1],...}". Each element is formatted
// like the %v format specifier.
func (x Uint16s) String() string {
	var parts [8]uint16
	for i := 0; i < 8; i++ {
		parts[i] = x.get(i)
	}
	return simdfmt.SliceToString(parts[:])
}

// Sub subtracts y from x elementwise.
//
//	z[i] = x[i] - y[i]
func (x Uint16s) Sub(y Uint16s) (z Uint16s) {
	var res Uint16s
	for i := 0; i < 8; i++ {
		res.set(i, x.get(i)-y.get(i))
	}
	return res
}

// SubSaturated subtracts y from x elementwise with saturation.
//
//	z[i] = sat(x[i] - y[i])
func (x Uint16s) SubSaturated(y Uint16s) (z Uint16s) {
	var res Uint16s
	for i := 0; i < 8; i++ {
		vx := x.get(i)
		vy := y.get(i)
		if vx < vy {
			res.set(i, 0)
		} else {
			res.set(i, vx-vy)
		}
	}
	return res
}

// Xor returns the bitwise XOR of x and y.
//
//	z[i] = x[i] ^ y[i]
func (x Uint16s) Xor(y Uint16s) (z Uint16s) {
	for i := range z.v {
		z.v[i] = x.v[i] ^ y.v[i]
	}
	return z
}

// BitsToInt16 reinterprets the bits of each element of x as type int16.
func (x Uint16s) BitsToInt16() (z Int16s) {
	for i := range z.v {
		z.v[i] = int16(x.v[i])
	}
	return z
}

// ConvertToInt16 converts each element of x to int16.
//
//	z[i] = int16(x[i])
//
// This wraps unrepresentable values.
func (x Uint16s) ConvertToInt16() (z Int16s) {
	for i := range z.v {
		z.v[i] = int16(x.v[i])
	}
	return z
}

// ReshapeToUint32s reinterprets the bits of x as a Uint32s vector.
//
// Both the vector elements and the bits of each element are interpreted in
// little endian order.
//
//	⋯     x[3]      x[2]      x[1]      x[0]
//	⋯ | 15 .. 0 | 15 .. 0 | 15 .. 0 | 15 .. 0 |
//	⋯ | 31     ....     0 | 31     ....     0 |
//	⋯          z[1]                z[0]
func (x Uint16s) ReshapeToUint32s() (z Uint32s) {
	wordsToLanes(lanesToWords(x.v[:]), z.v[:])
	return z
}

// ReshapeToUint64s reinterprets the bits of x as a Uint64s vector.
//
// Both the vector elements and the bits of each element are interpreted in
// little endian order.
//
//	⋯     x[7]      x[6]      x[5]      x[4]      x[3]      x[2]      x[1]      x[0]
//	⋯ | 15 .. 0 | 15 .. 0 | 15 .. 0 | 15 .. 0 | 15 .. 0 | 15 .. 0 | 15 .. 0 | 15 .. 0 |
//	⋯ | 63               ....               0 | 63               ....               0 |
//	⋯                    z[1]                                    z[0]
func (x Uint16s) ReshapeToUint64s() (z Uint64s) {
	wordsToLanes(lanesToWords(x.v[:]), z.v[:])
	return z
}

// ReshapeToUint8s reinterprets the bits of x as a Uint8s vector.
//
// Both the vector elements and the bits of each element are interpreted in
// little endian order.
//
//	⋯          x[1]                x[0]
//	⋯ | 15     ....     0 | 15     ....     0 |
//	⋯ | 7  .. 0 | 7  .. 0 | 7  .. 0 | 7  .. 0 |
//	⋯     z[3]      z[2]      z[1]      z[0]
func (x Uint16s) ReshapeToUint8s() (z Uint8s) {
	wordsToLanes(lanesToWords(x.v[:]), z.v[:])
	return z
}

// LoadUint32s loads a slice into a vector. If len(s) < z.Len(), it panics.
func LoadUint32s(s []uint32) (z Uint32s) {
	_ = s[len(z.v)-1]
	copy(z.v[:], s)
	return z
}

// LoadUint32sPart loads n=min(len(s), z.Len()) elements from slice s as a
// vector and returns the vector and n. If len(s) < z.Len(), the
// remaining vector elements will be zero.
func LoadUint32sPart(s []uint32) (z Uint32s, n int) {
	n = copy(z.v[:], s)
	return z, n
}

func (x Uint32s) get(i int) uint32 {
	return x.v[i]
}

func (x *Uint32s) set(i int, v uint32) {
	x.v[i] = v
}

// Add adds x and y elementwise.
//
//	z[i] = x[i] + y[i]
func (x Uint32s) Add(y Uint32s) (z Uint32s) {
	var res Uint32s
	for i := 0; i < 4; i++ {
		res.set(i, x.get(i)+y.get(i))
	}
	return res
}

// And returns the bitwise AND of x and y.
//
//	z[i] = x[i] & y[i]
func (x Uint32s) And(y Uint32s) (z Uint32s) {
	for i := range z.v {
		z.v[i] = x.v[i] & y.v[i]
	}
	return z
}

// AndNot returns the bitwise AND NOT of x and y.
//
//	z[i] = x[i] &^ y[i]
func (x Uint32s) AndNot(y Uint32s) (z Uint32s) {
	for i := range z.v {
		z.v[i] = x.v[i] &^ y.v[i]
	}
	return z
}

// ConcatEven concatenates the even-indexed elements of x and y.
//
//	z = {x[0], x[2], ..., x[n-2], y[0], y[2], ..., y[n-2]}, where n = x.Len()
func (x Uint32s) ConcatEven(y Uint32s) (z Uint32s) {
	half := len(z.v) / 2
	for i := range half {
		z.v[i] = x.v[2*i]
		z.v[half+i] = y.v[2*i]
	}
	return z
}

// ConcatOdd concatenates the odd-indexed elements of x and y.
//
//	z = {x[1], x[3], ..., x[n-1], y[1], y[3], ..., y[n-1]}, where n = x.Len()
func (x Uint32s) ConcatOdd(y Uint32s) (z Uint32s) {
	half := len(z.v) / 2
	for i := range half {
		z.v[i] = x.v[2*i+1]
		z.v[half+i] = y.v[2*i+1]
	}
	return z
}

// Equal returns a mask indicating which elements of x and y are equal.
//
//	z[i] = x[i] == y[i]
func (x Uint32s) Equal(y Uint32s) (z Mask32s) {
	var res Mask32s
	for i := 0; i < 4; i++ {
		if x.get(i) == y.get(i) {
			res.set(i, true)
		}
	}
	return res
}

// Greater returns a mask indicating which elements of x are greater than y.
//
//	z[i] = x[i] > y[i]
func (x Uint32s) Greater(y Uint32s) (z Mask32s) {
	var res Mask32s
	for i := 0; i < 4; i++ {
		if x.get(i) > y.get(i) {
			res.set(i, true)
		}
	}
	return res
}

// GreaterEqual returns a mask indicating which elements of x are greater than
// or equal to y.
//
//	z[i] = x[i] >= y[i]
func (x Uint32s) GreaterEqual(y Uint32s) (z Mask32s) {
	var res Mask32s
	for i := 0; i < 4; i++ {
		if x.get(i) >= y.get(i) {
			res.set(i, true)
		}
	}
	return res
}

// HiToLo returns a vector whose low half is the high half of x and whose high
// half is zero.
//
//	z = {x[n/2], x[n/2+1], ..., x[n-1], 0, ..., 0}, where n = x.Len()
func (x Uint32s) HiToLo() (z Uint32s) {
	copy(z.v[:2], x.v[2:])
	return z
}

// InterleaveHi interleaves the elements of the high halves of x and y.
//
//	z = {x[n/2], y[n/2], x[n/2+1], y[n/2+1], ..., x[n-1], y[n-1]}, where n = x.Len()
func (x Uint32s) InterleaveHi(y Uint32s) (z Uint32s) {
	half := len(z.v) / 2
	for i := range half {
		z.v[2*i] = x.v[half+i]
		z.v[2*i+1] = y.v[half+i]
	}
	return z
}

// InterleaveLo interleaves the elements of the low halves of x and y.
//
//	z = {x[0], y[0], x[1], y[1], ..., x[n/2-1], y[n/2-1]}, where n = x.Len()
func (x Uint32s) InterleaveLo(y Uint32s) (z Uint32s) {
	for i := range len(z.v) / 2 {
		z.v[2*i] = x.v[i]
		z.v[2*i+1] = y.v[i]
	}
	return z
}

// Less returns a mask indicating which elements of x are less than y.
//
//	z[i] = x[i] < y[i]
func (x Uint32s) Less(y Uint32s) (z Mask32s) {
	var res Mask32s
	for i := 0; i < 4; i++ {
		if x.get(i) < y.get(i) {
			res.set(i, true)
		}
	}
	return res
}

// LessEqual returns a mask indicating which elements of x are less than or
// equal to y.
//
//	z[i] = x[i] <= y[i]
func (x Uint32s) LessEqual(y Uint32s) (z Mask32s) {
	var res Mask32s
	for i := 0; i < 4; i++ {
		if x.get(i) <= y.get(i) {
			res.set(i, true)
		}
	}
	return res
}

// NotEqual returns a mask indicating which elements of x and y are not equal.
//
//	z[i] = x[i] != y[i]
func (x Uint32s) NotEqual(y Uint32s) (z Mask32s) {
	var res Mask32s
	for i := 0; i < 4; i++ {
		if x.get(i) != y.get(i) {
			res.set(i, true)
		}
	}
	return res
}

// Len returns the number of elements in x.
func (x Uint32s) Len() int {
	return 4
}

// Masked returns a vector with elements from x where mask is true, and zero
// elsewhere.
//
//	z[i] = if mask[i] { x[i] } else { 0 }
func (x Uint32s) Masked(mask Mask32s) (z Uint32s) {
	for i := range z.v {
		if mask.get(i) {
			z.v[i] = x.v[i]
		}
	}
	return z
}

// Max returns the elementwise maximum of x and y.
//
//	z[i] = max(x[i], y[i])
func (x Uint32s) Max(y Uint32s) (z Uint32s) {
	var res Uint32s
	for i := 0; i < 4; i++ {
		vx := x.get(i)
		vy := y.get(i)
		if vx > vy {
			res.set(i, vx)
		} else {
			res.set(i, vy)
		}
	}
	return res
}

// IfElse returns a vector with elements from x where mask is true, and y where
// mask is false.
//
//	z[i] = if mask[i] { x[i] } else { y[i] }
func (x Uint32s) IfElse(mask Mask32s, y Uint32s) (z Uint32s) {
	for i := range z.v {
		if mask.get(i) {
			z.v[i] = x.v[i]
		} else {
			z.v[i] = y.v[i]
		}
	}
	return z
}

// Min returns the elementwise minimum of x and y.
//
//	z[i] = min(x[i], y[i])
func (x Uint32s) Min(y Uint32s) (z Uint32s) {
	var res Uint32s
	for i := 0; i < 4; i++ {
		vx := x.get(i)
		vy := y.get(i)
		if vx < vy {
			res.set(i, vx)
		} else {
			res.set(i, vy)
		}
	}
	return res
}

// Mul returns the elementwise product of x and y.
//
//	z[i] = x[i] * y[i]
func (x Uint32s) Mul(y Uint32s) (z Uint32s) {
	var res Uint32s
	for i := 0; i < 4; i++ {
		res.set(i, x.get(i)*y.get(i))
	}
	return res
}

// Not returns the bitwise negation of x.
//
//	z[i] = ^x[i]
func (x Uint32s) Not() (z Uint32s) {
	for i := range z.v {
		z.v[i] = ^x.v[i]
	}
	return z
}

// Or returns the bitwise OR of x and y.
//
//	z[i] = x[i] | y[i]
func (x Uint32s) Or(y Uint32s) (z Uint32s) {
	for i := range z.v {
		z.v[i] = x.v[i] | y.v[i]
	}
	return z
}

// ShiftAllLeft shifts each element of x left by shift bits.
// As in Go, if shift is greater than or equal to the element width, the
// result is 0.
//
//	z[i] = x[i] << shift
func (x Uint32s) ShiftAllLeft(shift uint64) (z Uint32s) {
	var res Uint32s
	for i := 0; i < 4; i++ {
		res.set(i, x.get(i)<<shift)
	}
	return res
}

// ShiftAllRight logically shifts each element of x right by shift bits.
// As in Go, if shift is greater than or equal to the element width, the
// result is 0.
//
//	z[i] = x[i] >> shift
func (x Uint32s) ShiftAllRight(shift uint64) (z Uint32s) {
	var res Uint32s
	for i := 0; i < 4; i++ {
		res.set(i, x.get(i)>>shift)
	}
	return res
}

// RotateAllLeft rotates each element of x left by shift bits.
//
//	z[i] = rotateLeft(x[i], shift)
func (x Uint32s) RotateAllLeft(shift uint64) (z Uint32s) {
	var res Uint32s
	d := shift & 31
	for i := 0; i < 4; i++ {
		u := x.get(i)
		r := (u << d) | (u >> ((32 - d) & 31))
		res.set(i, r)
	}
	return res
}

// RotateAllRight rotates each element of x right by shift bits.
//
//	z[i] = rotateRight(x[i], shift)
func (x Uint32s) RotateAllRight(shift uint64) (z Uint32s) {
	var res Uint32s
	d := shift & 31
	for i := 0; i < 4; i++ {
		u := x.get(i)
		r := (u >> d) | (u << ((32 - d) & 31))
		res.set(i, r)
	}
	return res
}

// ReduceSum returns the scalar sum of the elements of x.
//
//	z = x[0] + x[1] + ...
func (x Uint32s) ReduceSum() (z uint32) {
	var res uint32
	for i := 0; i < 4; i++ {
		res += x.get(i)
	}
	return res
}

// Store stores the elements of x into a slice. If len(s) < x.Len(), it panics.
func (x Uint32s) Store(s []uint32) {
	_ = s[len(x.v)-1]
	copy(s, x.v[:])
}

// StorePart stores n=min(len(s), x.Len()) elements of x into s and returns n.
func (x Uint32s) StorePart(s []uint32) (n int) {
	return copy(s, x.v[:])
}

// String returns x in the form "{x[0],x[1],...}". Each element is formatted
// like the %v format specifier.
func (x Uint32s) String() string {
	var parts [4]uint32
	for i := 0; i < 4; i++ {
		parts[i] = x.get(i)
	}
	return simdfmt.SliceToString(parts[:])
}

// Sub subtracts y from x elementwise.
//
//	z[i] = x[i] - y[i]
func (x Uint32s) Sub(y Uint32s) (z Uint32s) {
	var res Uint32s
	for i := 0; i < 4; i++ {
		res.set(i, x.get(i)-y.get(i))
	}
	return res
}

// Xor returns the bitwise XOR of x and y.
//
//	z[i] = x[i] ^ y[i]
func (x Uint32s) Xor(y Uint32s) (z Uint32s) {
	for i := range z.v {
		z.v[i] = x.v[i] ^ y.v[i]
	}
	return z
}

// BitsToFloat32 reinterprets the bits of each element of x as type float32.
func (x Uint32s) BitsToFloat32() (z Float32s) {
	for i := range z.v {
		z.v[i] = math.Float32frombits(x.v[i])
	}
	return z
}

// BitsToInt32 reinterprets the bits of each element of x as type int32.
func (x Uint32s) BitsToInt32() (z Int32s) {
	for i := range z.v {
		z.v[i] = int32(x.v[i])
	}
	return z
}

// ConvertToInt32 converts each element of x to int32.
//
//	z[i] = int32(x[i])
//
// This wraps unrepresentable values.
func (x Uint32s) ConvertToInt32() (z Int32s) {
	for i := range z.v {
		z.v[i] = int32(x.v[i])
	}
	return z
}

// ReshapeToUint16s reinterprets the bits of x as a Uint16s vector.
//
// Both the vector elements and the bits of each element are interpreted in
// little endian order.
//
//	⋯          x[1]                x[0]
//	⋯ | 31     ....     0 | 31     ....     0 |
//	⋯ | 15 .. 0 | 15 .. 0 | 15 .. 0 | 15 .. 0 |
//	⋯     z[3]      z[2]      z[1]      z[0]
func (x Uint32s) ReshapeToUint16s() (z Uint16s) {
	wordsToLanes(lanesToWords(x.v[:]), z.v[:])
	return z
}

// ReshapeToUint64s reinterprets the bits of x as a Uint64s vector.
//
// Both the vector elements and the bits of each element are interpreted in
// little endian order.
//
//	⋯     x[3]      x[2]      x[1]      x[0]
//	⋯ | 31 .. 0 | 31 .. 0 | 31 .. 0 | 31 .. 0 |
//	⋯ | 63     ....     0 | 63     ....     0 |
//	⋯          z[1]                z[0]
func (x Uint32s) ReshapeToUint64s() (z Uint64s) {
	wordsToLanes(lanesToWords(x.v[:]), z.v[:])
	return z
}

// ReshapeToUint8s reinterprets the bits of x as a Uint8s vector.
//
// Both the vector elements and the bits of each element are interpreted in
// little endian order.
//
//	⋯                    x[1]                                    x[0]
//	⋯ | 31               ....               0 | 31               ....               0 |
//	⋯ | 7  .. 0 | 7  .. 0 | 7  .. 0 | 7  .. 0 | 7  .. 0 | 7  .. 0 | 7  .. 0 | 7  .. 0 |
//	⋯     z[7]      z[6]      z[5]      z[4]      z[3]      z[2]      z[1]      z[0]
func (x Uint32s) ReshapeToUint8s() (z Uint8s) {
	wordsToLanes(lanesToWords(x.v[:]), z.v[:])
	return z
}

// LoadUint64s loads a slice into a vector. If len(s) < z.Len(), it panics.
func LoadUint64s(s []uint64) (z Uint64s) {
	_ = s[len(z.v)-1]
	copy(z.v[:], s)
	return z
}

// LoadUint64sPart loads n=min(len(s), z.Len()) elements from slice s as a
// vector and returns the vector and n. If len(s) < z.Len(), the
// remaining vector elements will be zero.
func LoadUint64sPart(s []uint64) (z Uint64s, n int) {
	n = copy(z.v[:], s)
	return z, n
}

func (x Uint64s) get(i int) uint64 {
	return x.v[i]
}

func (x *Uint64s) set(i int, v uint64) {
	x.v[i] = v
}

// Add adds x and y elementwise.
//
//	z[i] = x[i] + y[i]
func (x Uint64s) Add(y Uint64s) (z Uint64s) {
	for i := range z.v {
		z.v[i] = x.v[i] + y.v[i]
	}
	return z
}

// And returns the bitwise AND of x and y.
//
//	z[i] = x[i] & y[i]
func (x Uint64s) And(y Uint64s) (z Uint64s) {
	for i := range z.v {
		z.v[i] = x.v[i] & y.v[i]
	}
	return z
}

// AndNot returns the bitwise AND NOT of x and y.
//
//	z[i] = x[i] &^ y[i]
func (x Uint64s) AndNot(y Uint64s) (z Uint64s) {
	for i := range z.v {
		z.v[i] = x.v[i] &^ y.v[i]
	}
	return z
}

// ConcatEven concatenates the even-indexed elements of x and y.
//
//	z = {x[0], x[2], ..., x[n-2], y[0], y[2], ..., y[n-2]}, where n = x.Len()
func (x Uint64s) ConcatEven(y Uint64s) (z Uint64s) {
	half := len(z.v) / 2
	for i := range half {
		z.v[i] = x.v[2*i]
		z.v[half+i] = y.v[2*i]
	}
	return z
}

// ConcatOdd concatenates the odd-indexed elements of x and y.
//
//	z = {x[1], x[3], ..., x[n-1], y[1], y[3], ..., y[n-1]}, where n = x.Len()
func (x Uint64s) ConcatOdd(y Uint64s) (z Uint64s) {
	half := len(z.v) / 2
	for i := range half {
		z.v[i] = x.v[2*i+1]
		z.v[half+i] = y.v[2*i+1]
	}
	return z
}

// Equal returns a mask indicating which elements of x and y are equal.
//
//	z[i] = x[i] == y[i]
func (x Uint64s) Equal(y Uint64s) (z Mask64s) {
	for i := range x.v {
		z.set(i, x.v[i] == y.v[i])
	}
	return z
}

// Greater returns a mask indicating which elements of x are greater than y.
//
//	z[i] = x[i] > y[i]
func (x Uint64s) Greater(y Uint64s) (z Mask64s) {
	var res Mask64s
	for i := 0; i < 2; i++ {
		if x.get(i) > y.get(i) {
			res.set(i, true)
		}
	}
	return res
}

// GreaterEqual returns a mask indicating which elements of x are greater than
// or equal to y.
//
//	z[i] = x[i] >= y[i]
func (x Uint64s) GreaterEqual(y Uint64s) (z Mask64s) {
	var res Mask64s
	for i := 0; i < 2; i++ {
		if x.get(i) >= y.get(i) {
			res.set(i, true)
		}
	}
	return res
}

// HiToLo returns a vector whose low half is the high half of x and whose high
// half is zero.
//
//	z = {x[n/2], x[n/2+1], ..., x[n-1], 0, ..., 0}, where n = x.Len()
func (x Uint64s) HiToLo() (z Uint64s) {
	copy(z.v[:1], x.v[1:])
	return z
}

// InterleaveHi interleaves the elements of the high halves of x and y.
//
//	z = {x[n/2], y[n/2], x[n/2+1], y[n/2+1], ..., x[n-1], y[n-1]}, where n = x.Len()
func (x Uint64s) InterleaveHi(y Uint64s) (z Uint64s) {
	half := len(z.v) / 2
	for i := range half {
		z.v[2*i] = x.v[half+i]
		z.v[2*i+1] = y.v[half+i]
	}
	return z
}

// InterleaveLo interleaves the elements of the low halves of x and y.
//
//	z = {x[0], y[0], x[1], y[1], ..., x[n/2-1], y[n/2-1]}, where n = x.Len()
func (x Uint64s) InterleaveLo(y Uint64s) (z Uint64s) {
	for i := range len(z.v) / 2 {
		z.v[2*i] = x.v[i]
		z.v[2*i+1] = y.v[i]
	}
	return z
}

// Less returns a mask indicating which elements of x are less than y.
//
//	z[i] = x[i] < y[i]
func (x Uint64s) Less(y Uint64s) (z Mask64s) {
	var res Mask64s
	for i := 0; i < 2; i++ {
		if x.get(i) < y.get(i) {
			res.set(i, true)
		}
	}
	return res
}

// LessEqual returns a mask indicating which elements of x are less than or
// equal to y.
//
//	z[i] = x[i] <= y[i]
func (x Uint64s) LessEqual(y Uint64s) (z Mask64s) {
	var res Mask64s
	for i := 0; i < 2; i++ {
		if x.get(i) <= y.get(i) {
			res.set(i, true)
		}
	}
	return res
}

// NotEqual returns a mask indicating which elements of x and y are not equal.
//
//	z[i] = x[i] != y[i]
func (x Uint64s) NotEqual(y Uint64s) (z Mask64s) {
	for i := range x.v {
		z.set(i, x.v[i] != y.v[i])
	}
	return z
}

// Len returns the number of elements in x.
func (x Uint64s) Len() int {
	return 2
}

// Masked returns a vector with elements from x where mask is true, and zero
// elsewhere.
//
//	z[i] = if mask[i] { x[i] } else { 0 }
func (x Uint64s) Masked(mask Mask64s) (z Uint64s) {
	for i := range z.v {
		if mask.get(i) {
			z.v[i] = x.v[i]
		}
	}
	return z
}

// IfElse returns a vector with elements from x where mask is true, and y where
// mask is false.
//
//	z[i] = if mask[i] { x[i] } else { y[i] }
func (x Uint64s) IfElse(mask Mask64s, y Uint64s) (z Uint64s) {
	for i := range z.v {
		if mask.get(i) {
			z.v[i] = x.v[i]
		} else {
			z.v[i] = y.v[i]
		}
	}
	return z
}

// Not returns the bitwise negation of x.
//
//	z[i] = ^x[i]
func (x Uint64s) Not() (z Uint64s) {
	for i := range z.v {
		z.v[i] = ^x.v[i]
	}
	return z
}

// Or returns the bitwise OR of x and y.
//
//	z[i] = x[i] | y[i]
func (x Uint64s) Or(y Uint64s) (z Uint64s) {
	for i := range z.v {
		z.v[i] = x.v[i] | y.v[i]
	}
	return z
}

// ShiftAllLeft shifts each element of x left by shift bits.
// As in Go, if shift is greater than or equal to the element width, the
// result is 0.
//
//	z[i] = x[i] << shift
func (x Uint64s) ShiftAllLeft(shift uint64) (z Uint64s) {
	for i := range z.v {
		z.v[i] = x.v[i] << shift
	}
	return z
}

// ShiftAllRight logically shifts each element of x right by shift bits.
// As in Go, if shift is greater than or equal to the element width, the
// result is 0.
//
//	z[i] = x[i] >> shift
func (x Uint64s) ShiftAllRight(shift uint64) (z Uint64s) {
	for i := range z.v {
		z.v[i] = x.v[i] >> shift
	}
	return z
}

// RotateAllLeft rotates each element of x left by shift bits.
//
//	z[i] = rotateLeft(x[i], shift)
func (x Uint64s) RotateAllLeft(shift uint64) (z Uint64s) {
	for i := range z.v {
		z.v[i] = bits.RotateLeft64(x.v[i], int(shift&63))
	}
	return z
}

// RotateAllRight rotates each element of x right by shift bits.
//
//	z[i] = rotateRight(x[i], shift)
func (x Uint64s) RotateAllRight(shift uint64) (z Uint64s) {
	for i := range z.v {
		z.v[i] = bits.RotateLeft64(x.v[i], -int(shift&63))
	}
	return z
}

// Store stores the elements of x into a slice. If len(s) < x.Len(), it panics.
func (x Uint64s) Store(s []uint64) {
	_ = s[len(x.v)-1]
	copy(s, x.v[:])
}

// StorePart stores n=min(len(s), x.Len()) elements of x into s and returns n.
func (x Uint64s) StorePart(s []uint64) (n int) {
	return copy(s, x.v[:])
}

// String returns x in the form "{x[0],x[1],...}". Each element is formatted
// like the %v format specifier.
func (x Uint64s) String() string {
	return simdfmt.SliceToString(x.v[:])
}

// Sub subtracts y from x elementwise.
//
//	z[i] = x[i] - y[i]
func (x Uint64s) Sub(y Uint64s) (z Uint64s) {
	for i := range z.v {
		z.v[i] = x.v[i] - y.v[i]
	}
	return z
}

// Xor returns the bitwise XOR of x and y.
//
//	z[i] = x[i] ^ y[i]
func (x Uint64s) Xor(y Uint64s) (z Uint64s) {
	for i := range z.v {
		z.v[i] = x.v[i] ^ y.v[i]
	}
	return z
}

// BitsToFloat64 reinterprets the bits of each element of x as type float64.
func (x Uint64s) BitsToFloat64() (z Float64s) {
	for i := range z.v {
		z.v[i] = math.Float64frombits(x.v[i])
	}
	return z
}

// BitsToInt64 reinterprets the bits of each element of x as type int64.
func (x Uint64s) BitsToInt64() (z Int64s) {
	for i := range z.v {
		z.v[i] = int64(x.v[i])
	}
	return z
}

// ConvertToInt64 converts each element of x to int64.
//
//	z[i] = int64(x[i])
//
// This wraps unrepresentable values.
func (x Uint64s) ConvertToInt64() (z Int64s) {
	for i := range z.v {
		z.v[i] = int64(x.v[i])
	}
	return z
}

// ReshapeToUint16s reinterprets the bits of x as a Uint16s vector.
//
// Both the vector elements and the bits of each element are interpreted in
// little endian order.
//
//	⋯                    x[1]                                    x[0]
//	⋯ | 63               ....               0 | 63               ....               0 |
//	⋯ | 15 .. 0 | 15 .. 0 | 15 .. 0 | 15 .. 0 | 15 .. 0 | 15 .. 0 | 15 .. 0 | 15 .. 0 |
//	⋯     z[7]      z[6]      z[5]      z[4]      z[3]      z[2]      z[1]      z[0]
func (x Uint64s) ReshapeToUint16s() (z Uint16s) {
	wordsToLanes(lanesToWords(x.v[:]), z.v[:])
	return z
}

// ReshapeToUint32s reinterprets the bits of x as a Uint32s vector.
//
// Both the vector elements and the bits of each element are interpreted in
// little endian order.
//
//	⋯          x[1]                x[0]
//	⋯ | 63     ....     0 | 63     ....     0 |
//	⋯ | 31 .. 0 | 31 .. 0 | 31 .. 0 | 31 .. 0 |
//	⋯     z[3]      z[2]      z[1]      z[0]
func (x Uint64s) ReshapeToUint32s() (z Uint32s) {
	wordsToLanes(lanesToWords(x.v[:]), z.v[:])
	return z
}

// ReshapeToUint8s reinterprets the bits of x as a Uint8s vector.
//
// Both the vector elements and the bits of each element are interpreted in
// little endian order.
//
//	⋯                      x[1]                                        x[0]
//	⋯ | 63                 ....                 0 | 63                 ....                 0 |
//	⋯ | 7  .. 0 | 7  .. 0 | ⋯ | 7  .. 0 | 7  .. 0 | 7  .. 0 | 7  .. 0 | ⋯ | 7  .. 0 | 7  .. 0 |
//	⋯    z[15]     z[14]    ⋯     z[9]      z[8]      z[7]      z[6]    ⋯     z[1]      z[0]
func (x Uint64s) ReshapeToUint8s() (z Uint8s) {
	wordsToLanes(lanesToWords(x.v[:]), z.v[:])
	return z
}

// LoadFloat32s loads a slice into a vector. If len(s) < z.Len(), it panics.
func LoadFloat32s(s []float32) (z Float32s) {
	_ = s[len(z.v)-1]
	copy(z.v[:], s)
	return z
}

// LoadFloat32sPart loads n=min(len(s), z.Len()) elements from slice s as a
// vector and returns the vector and n. If len(s) < z.Len(), the
// remaining vector elements will be zero.
func LoadFloat32sPart(s []float32) (z Float32s, n int) {
	n = copy(z.v[:], s)
	return z, n
}

func (x Float32s) get(i int) float32 {
	return x.v[i]
}

func (x *Float32s) set(i int, v float32) {
	x.v[i] = v
}

// Abs returns the elementwise absolute value of x.
func (x Float32s) Abs() (z Float32s) {
	var res Float32s
	for i := 0; i < 4; i++ {
		v := x.get(i)
		v = float32(math.Abs(float64(v)))
		res.set(i, v)
	}
	return res
}

// Add adds x and y elementwise.
//
//	z[i] = x[i] + y[i]
func (x Float32s) Add(y Float32s) (z Float32s) {
	var res Float32s
	res.set(0, x.get(0)+y.get(0))
	res.set(1, x.get(1)+y.get(1))
	res.set(2, x.get(2)+y.get(2))
	res.set(3, x.get(3)+y.get(3))
	return res
}

// Ceil returns the least integer value greater than or equal to each element
// of x.
//
//	z[i] = ceil(x[i])
//
// Special cases follow IEEE 754: Ceil(±0) = ±0, Ceil(±Inf) = ±Inf, Ceil(x) = -0
// for -1 < x < -0, and Ceil(NaN) = NaN. The sign and payload of a NaN result
// are unspecified.
func (x Float32s) Ceil() (z Float32s) {
	var res Float32s
	for i := 0; i < 4; i++ {
		res.set(i, float32(math.Ceil(float64(x.get(i)))))
	}
	return res
}

// ConvertToInt32 converts each element of x to int32.
//
//	z[i] = int32(x[i])
//
// When a conversion is inexact, this truncates the result (rounds toward zero).
//
// The handling of NaN and values whose truncated result is outside the
// representable range of int32 is architecture-dependent. ARM64 and WASM map
// NaN to 0 and saturate out-of-range values (including ±Inf). AMD64 returns
// math.MinInt32 (the integer indefinite value) for NaN and all out-of-range
// values.
//
//	trunc(x)          ARM64/WASM  AMD64
//	----------------  ----------  --------
//	NaN               0           MinInt32
//	< MinInt32, -Inf  MinInt32    MinInt32
//	> MaxInt32, +Inf  MaxInt32    MinInt32
func (x Float32s) ConvertToInt32() (z Int32s) {
	var res Int32s
	for i := 0; i < 4; i++ {
		res.set(i, int32(x.get(i)))
	}
	return res
}

// Div divides x by y elementwise.
//
//	z[i] = x[i] / y[i]
//
// Division by zero does not panic, and the result follows IEEE 754. That is,
// dividing a non-zero value by zero results in +/- infinity, and dividing zero
// by zero results in NaN.
func (x Float32s) Div(y Float32s) (z Float32s) {
	var res Float32s
	for i := 0; i < 4; i++ {
		res.set(i, x.get(i)/y.get(i))
	}
	return res
}

// Equal returns a mask indicating which elements of x and y are equal.
//
//	z[i] = x[i] == y[i]
//
// Like Go's == operator on floating-point values, this follows IEEE 754: the
// result is false if either element is NaN, and +0 equals -0.
func (x Float32s) Equal(y Float32s) (z Mask32s) {
	var res Mask32s
	for i := 0; i < 4; i++ {
		if x.get(i) == y.get(i) {
			res.set(i, true)
		}
	}
	return res
}

// Floor returns the greatest integer value less than or equal to each element
// of x.
//
//	z[i] = floor(x[i])
//
// Special cases follow IEEE 754: Floor(±0) = ±0, Floor(±Inf) = ±Inf, and
// Floor(NaN) = NaN. The sign and payload of a NaN result are unspecified.
func (x Float32s) Floor() (z Float32s) {
	var res Float32s
	for i := 0; i < 4; i++ {
		res.set(i, float32(math.Floor(float64(x.get(i)))))
	}
	return res
}

// Greater returns a mask indicating which elements of x are greater than y.
//
//	z[i] = x[i] > y[i]
//
// Like Go's > operator on floating-point values, this follows IEEE 754: the
// result is false if either element is NaN, and +0 equals -0.
func (x Float32s) Greater(y Float32s) (z Mask32s) {
	var res Mask32s
	for i := 0; i < 4; i++ {
		if x.get(i) > y.get(i) {
			res.set(i, true)
		}
	}
	return res
}

// GreaterEqual returns a mask indicating which elements of x are greater than
// or equal to y.
//
//	z[i] = x[i] >= y[i]
//
// Like Go's >= operator on floating-point values, this follows IEEE 754: the
// result is false if either element is NaN, and +0 equals -0.
func (x Float32s) GreaterEqual(y Float32s) (z Mask32s) {
	var res Mask32s
	for i := 0; i < 4; i++ {
		if x.get(i) >= y.get(i) {
			res.set(i, true)
		}
	}
	return res
}

// HiToLo returns a vector whose low half is the high half of x and whose high
// half is zero.
//
//	z = {x[n/2], x[n/2+1], ..., x[n-1], 0, ..., 0}, where n = x.Len()
func (x Float32s) HiToLo() (z Float32s) {
	copy(z.v[:2], x.v[2:])
	return z
}

// Len returns the number of elements in x.
func (x Float32s) Len() int {
	return 4
}

// Less returns a mask indicating which elements of x are less than y.
//
//	z[i] = x[i] < y[i]
//
// Like Go's < operator on floating-point values, this follows IEEE 754: the
// result is false if either element is NaN, and +0 equals -0.
func (x Float32s) Less(y Float32s) (z Mask32s) {
	var res Mask32s
	for i := 0; i < 4; i++ {
		if x.get(i) < y.get(i) {
			res.set(i, true)
		}
	}
	return res
}

// LessEqual returns a mask indicating which elements of x are less than or
// equal to y.
//
//	z[i] = x[i] <= y[i]
//
// Like Go's <= operator on floating-point values, this follows IEEE 754: the
// result is false if either element is NaN, and +0 equals -0.
func (x Float32s) LessEqual(y Float32s) (z Mask32s) {
	var res Mask32s
	for i := 0; i < 4; i++ {
		if x.get(i) <= y.get(i) {
			res.set(i, true)
		}
	}
	return res
}

// Masked returns a vector with elements from x where mask is true, and zero
// elsewhere.
//
//	z[i] = if mask[i] { x[i] } else { 0 }
func (x Float32s) Masked(mask Mask32s) (z Float32s) {
	for i := range z.v {
		if mask.get(i) {
			z.v[i] = x.v[i]
		}
	}
	return z
}

// Max returns the elementwise maximum of x and y.
//
//	z[i] = max(x[i], y[i])
//
// The handling of NaN and signed zeroes is architecture-dependent. ARM64 and
// WASM follow the IEEE 754-2019 maximum algorithm, which also agrees with Go's
// max built-in. AMD64 handles these differently. Notably, AMD64 is
// non-commutative.
//
//	x     y     IEEE  AMD64
//	----- ----- ----- -----
//	NaN   y     NaN   y
//	x     NaN   NaN   NaN
//	-Inf  y     y     y
//	x     -Inf  x     x
//	+Inf  y     +Inf  +Inf
//	x     +Inf  +Inf  +Inf
//	+0    -0    +0    -0
//	-0    +0    +0    +0
func (x Float32s) Max(y Float32s) (z Float32s) {
	var res Float32s
	for i := 0; i < 4; i++ {
		vx := x.get(i)
		vy := y.get(i)
		res.set(i, max(vx, vy))
	}
	return res
}

// IfElse returns a vector with elements from x where mask is true, and y where
// mask is false.
//
//	z[i] = if mask[i] { x[i] } else { y[i] }
func (x Float32s) IfElse(mask Mask32s, y Float32s) (z Float32s) {
	for i := range z.v {
		if mask.get(i) {
			z.v[i] = x.v[i]
		} else {
			z.v[i] = y.v[i]
		}
	}
	return z
}

// Min returns the elementwise minimum of x and y.
//
//	z[i] = min(x[i], y[i])
//
// The handling of NaN and signed zeroes is architecture-dependent. ARM64 and
// WASM follow the IEEE 754-2019 minimum algorithm, which also agrees with Go's
// min built-in. AMD64 handles these differently. Notably, AMD64 is
// non-commutative.
//
//	x     y     IEEE  AMD64
//	----- ----- ----- -----
//	NaN   y     NaN   y
//	x     NaN   NaN   NaN
//	-Inf  y     -Inf  -Inf
//	x     -Inf  -Inf  -Inf
//	+Inf  y     y     y
//	x     +Inf  x     x
//	+0    -0    -0    -0
//	-0    +0    -0    +0
func (x Float32s) Min(y Float32s) (z Float32s) {
	var res Float32s
	for i := 0; i < 4; i++ {
		vx := x.get(i)
		vy := y.get(i)
		res.set(i, min(vx, vy))
	}
	return res
}

// Mul returns the elementwise product of x and y.
//
//	z[i] = x[i] * y[i]
func (x Float32s) Mul(y Float32s) (z Float32s) {
	var res Float32s
	res.set(0, x.get(0)*y.get(0))
	res.set(1, x.get(1)*y.get(1))
	res.set(2, x.get(2)*y.get(2))
	res.set(3, x.get(3)*y.get(3))
	return res
}

// MulAdd returns x * y + z elementwise.
//
//	w[i] = x[i] * y[i] + z[i]
//
// This performs a fused multiply-add, computing x[i]*y[i] + z[i] with a single
// rounding rather than two and no intermediate overflow, except on wasm, where
// it rounds x[i]*y[i] before adding z[i].
func (x Float32s) MulAdd(y Float32s, z Float32s) (w Float32s) {
	var res Float32s

	res.set(0, math.FMA32(x.get(0), y.get(0), z.get(0)))
	res.set(1, math.FMA32(x.get(1), y.get(1), z.get(1)))
	res.set(2, math.FMA32(x.get(2), y.get(2), z.get(2)))
	res.set(3, math.FMA32(x.get(3), y.get(3), z.get(3)))
	return res
}

// Neg returns the elementwise negation of x.
//
//	z[i] = -x[i]
func (x Float32s) Neg() (z Float32s) {
	var res Float32s
	for i := 0; i < 4; i++ {
		res.set(i, -(x.get(i)))
	}
	return res
}

// NotEqual returns a mask indicating which elements of x and y are not equal.
//
//	z[i] = x[i] != y[i]
//
// Like Go's != operator on floating-point values, this follows IEEE 754: the
// result is true if either element is NaN, and +0 equals -0.
func (x Float32s) NotEqual(y Float32s) (z Mask32s) {
	var res Mask32s
	for i := 0; i < 4; i++ {
		if x.get(i) != y.get(i) {
			res.set(i, true)
		}
	}
	return res
}

// ReduceSum returns the scalar sum of the elements of x.
//
// This uses repeated pairwise summation, which may affect the final precision
// of the result.
//
//	z = ((x[0] + x[1]) + (x[2] + x[3])) + ...
func (x Float32s) ReduceSum() (z float32) {
	// Evaluate with same associativity as the horizontal-add idiom.
	// It's also perhaps faster, since a shorter expression tree.
	return (x.get(0) + x.get(1)) + (x.get(2) + x.get(3))
}

// Round returns the nearest integer value to each element of x, rounding ties
// to even.
//
//	z[i] = roundToEven(x[i])
//
// Special cases follow IEEE 754: Round(±0) = ±0, Round(±Inf) = ±Inf,
// Round(x) = -0 for -0.5 <= x < -0, and Round(NaN) = NaN. The sign and payload
// of a NaN result are unspecified.
func (x Float32s) Round() (z Float32s) {
	var res Float32s
	for i := 0; i < 4; i++ {
		res.set(i, float32(math.RoundToEven(float64(x.get(i)))))
	}
	return res
}

// Sqrt returns the elementwise square root of x.
//
//	z[i] = sqrt(x[i])
//
// The result is correctly rounded. Sqrt(+Inf) = +Inf, Sqrt(±0) = ±0, and
// Sqrt(x) is NaN if x < 0 or x is NaN. The sign and payload of a NaN result
// are unspecified.
func (x Float32s) Sqrt() (z Float32s) {
	var res Float32s
	for i := 0; i < 4; i++ {
		res.set(i, float32(math.Sqrt(float64(x.get(i)))))
	}
	return res
}

// Store stores the elements of x into a slice. If len(s) < x.Len(), it panics.
func (x Float32s) Store(s []float32) {
	_ = s[len(x.v)-1]
	copy(s, x.v[:])
}

// StorePart stores n=min(len(s), x.Len()) elements of x into s and returns n.
func (x Float32s) StorePart(s []float32) (n int) {
	return copy(s, x.v[:])
}

// String returns x in the form "{x[0],x[1],...}". Each element is formatted
// like the %v format specifier.
func (x Float32s) String() string {
	var parts [4]float32
	for i := 0; i < 4; i++ {
		parts[i] = x.get(i)
	}
	return simdfmt.SliceToString(parts[:])
}

// Sub subtracts y from x elementwise.
//
//	z[i] = x[i] - y[i]
func (x Float32s) Sub(y Float32s) (z Float32s) {
	var res Float32s
	for i := 0; i < 4; i++ {
		res.set(i, x.get(i)-y.get(i))
	}
	return res
}

// ToBits returns the IEEE 754 binary representation of each element of x.
func (x Float32s) ToBits() (z Uint32s) {
	for i := range z.v {
		z.v[i] = math.Float32bits(x.v[i])
	}
	return z
}

// Trunc returns the integer value of each element of x, rounded toward zero.
//
//	z[i] = trunc(x[i])
//
// Special cases follow IEEE 754: Trunc(±0) = ±0, Trunc(±Inf) = ±Inf,
// Trunc(x) = -0 for -1 < x < -0, and Trunc(NaN) = NaN. The sign and payload of
// a NaN result are unspecified.
func (x Float32s) Trunc() (z Float32s) {
	var res Float32s
	for i := 0; i < 4; i++ {
		res.set(i, float32(math.Trunc(float64(x.get(i)))))
	}
	return res
}

// LoadFloat64s loads a slice into a vector. If len(s) < z.Len(), it panics.
func LoadFloat64s(s []float64) (z Float64s) {
	_ = s[len(z.v)-1]
	copy(z.v[:], s)
	return z
}

// LoadFloat64sPart loads n=min(len(s), z.Len()) elements from slice s as a
// vector and returns the vector and n. If len(s) < z.Len(), the
// remaining vector elements will be zero.
func LoadFloat64sPart(s []float64) (z Float64s, n int) {
	n = copy(z.v[:], s)
	return z, n
}

func (x Float64s) get(i int) float64 {
	return x.v[i]
}

func (x *Float64s) set(i int, v float64) {
	x.v[i] = v
}

// Abs returns the elementwise absolute value of x.
func (x Float64s) Abs() (z Float64s) {
	var res Float64s
	for i := 0; i < 2; i++ {
		v := x.get(i)
		v = math.Abs(v)
		res.set(i, v)
	}
	return res
}

// Add adds x and y elementwise.
//
//	z[i] = x[i] + y[i]
func (x Float64s) Add(y Float64s) (z Float64s) {
	var res Float64s
	res.set(0, x.get(0)+y.get(0))
	res.set(1, x.get(1)+y.get(1))
	return res
}

// Ceil returns the least integer value greater than or equal to each element
// of x.
//
//	z[i] = ceil(x[i])
//
// Special cases follow IEEE 754: Ceil(±0) = ±0, Ceil(±Inf) = ±Inf, Ceil(x) = -0
// for -1 < x < -0, and Ceil(NaN) = NaN. The sign and payload of a NaN result
// are unspecified.
func (x Float64s) Ceil() (z Float64s) {
	var res Float64s
	res.set(0, math.Ceil(x.get(0)))
	res.set(1, math.Ceil(x.get(1)))
	return res
}

// Div divides x by y elementwise.
//
//	z[i] = x[i] / y[i]
//
// Division by zero does not panic, and the result follows IEEE 754. That is,
// dividing a non-zero value by zero results in +/- infinity, and dividing zero
// by zero results in NaN.
func (x Float64s) Div(y Float64s) (z Float64s) {
	var res Float64s
	res.set(0, x.get(0)/y.get(0))
	res.set(1, x.get(1)/y.get(1))
	return res
}

// Equal returns a mask indicating which elements of x and y are equal.
//
//	z[i] = x[i] == y[i]
//
// Like Go's == operator on floating-point values, this follows IEEE 754: the
// result is false if either element is NaN, and +0 equals -0.
func (x Float64s) Equal(y Float64s) (z Mask64s) {
	for i := range x.v {
		z.set(i, x.v[i] == y.v[i])
	}
	return z
}

// Floor returns the greatest integer value less than or equal to each element
// of x.
//
//	z[i] = floor(x[i])
//
// Special cases follow IEEE 754: Floor(±0) = ±0, Floor(±Inf) = ±Inf, and
// Floor(NaN) = NaN. The sign and payload of a NaN result are unspecified.
func (x Float64s) Floor() (z Float64s) {
	var res Float64s
	res.set(0, math.Floor(x.get(0)))
	res.set(1, math.Floor(x.get(1)))
	return res
}

// Greater returns a mask indicating which elements of x are greater than y.
//
//	z[i] = x[i] > y[i]
//
// Like Go's > operator on floating-point values, this follows IEEE 754: the
// result is false if either element is NaN, and +0 equals -0.
func (x Float64s) Greater(y Float64s) (z Mask64s) {
	for i := range x.v {
		z.set(i, x.v[i] > y.v[i])
	}
	return z
}

// GreaterEqual returns a mask indicating which elements of x are greater than
// or equal to y.
//
//	z[i] = x[i] >= y[i]
//
// Like Go's >= operator on floating-point values, this follows IEEE 754: the
// result is false if either element is NaN, and +0 equals -0.
func (x Float64s) GreaterEqual(y Float64s) (z Mask64s) {
	for i := range x.v {
		z.set(i, x.v[i] >= y.v[i])
	}
	return z
}

// HiToLo returns a vector whose low half is the high half of x and whose high
// half is zero.
//
//	z = {x[n/2], x[n/2+1], ..., x[n-1], 0, ..., 0}, where n = x.Len()
func (x Float64s) HiToLo() (z Float64s) {
	copy(z.v[:1], x.v[1:])
	return z
}

// Len returns the number of elements in x.
func (x Float64s) Len() int {
	return 2
}

// Less returns a mask indicating which elements of x are less than y.
//
//	z[i] = x[i] < y[i]
//
// Like Go's < operator on floating-point values, this follows IEEE 754: the
// result is false if either element is NaN, and +0 equals -0.
func (x Float64s) Less(y Float64s) (z Mask64s) {
	for i := range x.v {
		z.set(i, x.v[i] < y.v[i])
	}
	return z
}

// LessEqual returns a mask indicating which elements of x are less than or
// equal to y.
//
//	z[i] = x[i] <= y[i]
//
// Like Go's <= operator on floating-point values, this follows IEEE 754: the
// result is false if either element is NaN, and +0 equals -0.
func (x Float64s) LessEqual(y Float64s) (z Mask64s) {
	for i := range x.v {
		z.set(i, x.v[i] <= y.v[i])
	}
	return z
}

// Masked returns a vector with elements from x where mask is true, and zero
// elsewhere.
//
//	z[i] = if mask[i] { x[i] } else { 0 }
func (x Float64s) Masked(mask Mask64s) (z Float64s) {
	for i := range z.v {
		if mask.get(i) {
			z.v[i] = x.v[i]
		}
	}
	return z
}

// Max returns the elementwise maximum of x and y.
//
//	z[i] = max(x[i], y[i])
//
// The handling of NaN and signed zeroes is architecture-dependent. ARM64 and
// WASM follow the IEEE 754-2019 maximum algorithm, which also agrees with Go's
// max built-in. AMD64 handles these differently. Notably, AMD64 is
// non-commutative.
//
//	x     y     IEEE  AMD64
//	----- ----- ----- -----
//	NaN   y     NaN   y
//	x     NaN   NaN   NaN
//	-Inf  y     y     y
//	x     -Inf  x     x
//	+Inf  y     +Inf  +Inf
//	x     +Inf  +Inf  +Inf
//	+0    -0    +0    -0
//	-0    +0    +0    +0
func (x Float64s) Max(y Float64s) (z Float64s) {
	var res Float64s
	vx := x.get(0)
	vy := y.get(0)
	res.set(0, max(vx, vy))
	vx = x.get(1)
	vy = y.get(1)
	res.set(1, max(vx, vy))
	return res
}

// IfElse returns a vector with elements from x where mask is true, and y where
// mask is false.
//
//	z[i] = if mask[i] { x[i] } else { y[i] }
func (x Float64s) IfElse(mask Mask64s, y Float64s) (z Float64s) {
	for i := range z.v {
		if mask.get(i) {
			z.v[i] = x.v[i]
		} else {
			z.v[i] = y.v[i]
		}
	}
	return z
}

// Min returns the elementwise minimum of x and y.
//
//	z[i] = min(x[i], y[i])
//
// The handling of NaN and signed zeroes is architecture-dependent. ARM64 and
// WASM follow the IEEE 754-2019 minimum algorithm, which also agrees with Go's
// min built-in. AMD64 handles these differently. Notably, AMD64 is
// non-commutative.
//
//	x     y     IEEE  AMD64
//	----- ----- ----- -----
//	NaN   y     NaN   y
//	x     NaN   NaN   NaN
//	-Inf  y     -Inf  -Inf
//	x     -Inf  -Inf  -Inf
//	+Inf  y     y     y
//	x     +Inf  x     x
//	+0    -0    -0    -0
//	-0    +0    -0    +0
func (x Float64s) Min(y Float64s) (z Float64s) {
	var res Float64s
	vx := x.get(0)
	vy := y.get(0)
	res.set(0, min(vx, vy))
	vx = x.get(1)
	vy = y.get(1)
	res.set(1, min(vx, vy))
	return res
}

// Mul returns the elementwise product of x and y.
//
//	z[i] = x[i] * y[i]
func (x Float64s) Mul(y Float64s) (z Float64s) {
	var res Float64s
	res.set(0, x.get(0)*y.get(0))
	res.set(1, x.get(1)*y.get(1))
	return res
}

// MulAdd returns x * y + z elementwise.
//
//	w[i] = x[i] * y[i] + z[i]
//
// This performs a fused multiply-add, computing x[i]*y[i] + z[i] with a single
// rounding rather than two and no intermediate overflow, except on wasm, where
// it rounds x[i]*y[i] before adding z[i].
func (x Float64s) MulAdd(y Float64s, z Float64s) (w Float64s) {
	var res Float64s
	res.set(0, math.FMA(x.get(0), y.get(0), z.get(0)))
	res.set(1, math.FMA(x.get(1), y.get(1), z.get(1)))
	return res
}

// Neg returns the elementwise negation of x.
//
//	z[i] = -x[i]
func (x Float64s) Neg() (z Float64s) {
	var res Float64s
	for i := 0; i < 2; i++ {
		res.set(i, -(x.get(i)))
	}
	return res
}

// NotEqual returns a mask indicating which elements of x and y are not equal.
//
//	z[i] = x[i] != y[i]
//
// Like Go's != operator on floating-point values, this follows IEEE 754: the
// result is true if either element is NaN, and +0 equals -0.
func (x Float64s) NotEqual(y Float64s) (z Mask64s) {
	for i := range x.v {
		z.set(i, x.v[i] != y.v[i])
	}
	return z
}

// ReduceSum returns the scalar sum of the elements of x.
//
// This uses repeated pairwise summation, which may affect the final precision
// of the result.
//
//	z = ((x[0] + x[1]) + (x[2] + x[3])) + ...
func (x Float64s) ReduceSum() (z float64) {
	return x.get(0) + x.get(1)
}

// Round returns the nearest integer value to each element of x, rounding ties
// to even.
//
//	z[i] = roundToEven(x[i])
//
// Special cases follow IEEE 754: Round(±0) = ±0, Round(±Inf) = ±Inf,
// Round(x) = -0 for -0.5 <= x < -0, and Round(NaN) = NaN. The sign and payload
// of a NaN result are unspecified.
func (x Float64s) Round() (z Float64s) {
	var res Float64s
	res.set(0, math.RoundToEven(x.get(0)))
	res.set(1, math.RoundToEven(x.get(1)))
	return res
}

// Sqrt returns the elementwise square root of x.
//
//	z[i] = sqrt(x[i])
//
// The result is correctly rounded. Sqrt(+Inf) = +Inf, Sqrt(±0) = ±0, and
// Sqrt(x) is NaN if x < 0 or x is NaN. The sign and payload of a NaN result
// are unspecified.
func (x Float64s) Sqrt() (z Float64s) {
	var res Float64s
	res.set(0, math.Sqrt(x.get(0)))
	res.set(1, math.Sqrt(x.get(1)))
	return res
}

// Store stores the elements of x into a slice. If len(s) < x.Len(), it panics.
func (x Float64s) Store(s []float64) {
	_ = s[len(x.v)-1]
	copy(s, x.v[:])
}

// StorePart stores n=min(len(s), x.Len()) elements of x into s and returns n.
func (x Float64s) StorePart(s []float64) (n int) {
	return copy(s, x.v[:])
}

// String returns x in the form "{x[0],x[1],...}". Each element is formatted
// like the %v format specifier.
func (x Float64s) String() string {
	return simdfmt.SliceToString([]float64{x.get(0), x.get(1)})
}

// Sub subtracts y from x elementwise.
//
//	z[i] = x[i] - y[i]
func (x Float64s) Sub(y Float64s) (z Float64s) {
	var res Float64s
	res.set(0, x.get(0)-y.get(0))
	res.set(1, x.get(1)-y.get(1))
	return res
}

// ToBits returns the IEEE 754 binary representation of each element of x.
func (x Float64s) ToBits() (z Uint64s) {
	for i := range z.v {
		z.v[i] = math.Float64bits(x.v[i])
	}
	return z
}

// Trunc returns the integer value of each element of x, rounded toward zero.
//
//	z[i] = trunc(x[i])
//
// Special cases follow IEEE 754: Trunc(±0) = ±0, Trunc(±Inf) = ±Inf,
// Trunc(x) = -0 for -1 < x < -0, and Trunc(NaN) = NaN. The sign and payload of
// a NaN result are unspecified.
func (x Float64s) Trunc() (z Float64s) {
	var res Float64s
	res.set(0, math.Trunc(x.get(0)))
	res.set(1, math.Trunc(x.get(1)))
	return res
}

func (x *Mask8s) set(i int, v bool) {
	if v {
		x.m |= 1 << i
	} else {
		x.m &^= 1 << i
	}
}

func (x Mask8s) get(i int) bool {
	return x.m>>i&1 != 0
}

// And returns the bitwise AND of x and y.
//
//	z[i] = x[i] & y[i]
func (x Mask8s) And(y Mask8s) (z Mask8s) {
	return Mask8s{m: x.m & y.m}
}

// AndNot returns the bitwise AND NOT of x and y.
//
//	z[i] = x[i] &^ y[i]
func (x Mask8s) AndNot(y Mask8s) (z Mask8s) {
	return Mask8s{m: x.m &^ y.m}
}

// Not returns the bitwise negation of x.
//
//	z[i] = ^x[i]
func (x Mask8s) Not() (z Mask8s) {
	return Mask8s{m: ^x.m & 0xffff}
}

// Or returns the bitwise OR of x and y.
//
//	z[i] = x[i] | y[i]
func (x Mask8s) Or(y Mask8s) (z Mask8s) {
	return Mask8s{m: x.m | y.m}
}

// Xor returns the bitwise XOR of x and y.
//
//	z[i] = x[i] ^ y[i]
func (x Mask8s) Xor(y Mask8s) (z Mask8s) {
	return Mask8s{m: x.m ^ y.m}
}

// String returns x in the form "{x[0],x[1],...}", where 0 means false and 1
// means true.
func (x Mask8s) String() string {
	var s [16]int8
	x.ToInt8s().Neg().Store(s[:])
	return simdfmt.SliceToString(s[:])
}

// ToInt8s converts the mask to a vector, where element i is set to ^0 (all bits
// set, e.g., -1) if mask element i is "true", and 0 otherwise.
func (x Mask8s) ToInt8s() (z Int8s) {
	for i := range z.v {
		if x.get(i) {
			z.v[i] = -1
		}
	}
	return z
}

func (x *Mask16s) set(i int, v bool) {
	if v {
		x.m |= 1 << i
	} else {
		x.m &^= 1 << i
	}
}

func (x Mask16s) get(i int) bool {
	return x.m>>i&1 != 0
}

// And returns the bitwise AND of x and y.
//
//	z[i] = x[i] & y[i]
func (x Mask16s) And(y Mask16s) (z Mask16s) {
	return Mask16s{m: x.m & y.m}
}

// AndNot returns the bitwise AND NOT of x and y.
//
//	z[i] = x[i] &^ y[i]
func (x Mask16s) AndNot(y Mask16s) (z Mask16s) {
	return Mask16s{m: x.m &^ y.m}
}

// Not returns the bitwise negation of x.
//
//	z[i] = ^x[i]
func (x Mask16s) Not() (z Mask16s) {
	return Mask16s{m: ^x.m & 0xff}
}

// Or returns the bitwise OR of x and y.
//
//	z[i] = x[i] | y[i]
func (x Mask16s) Or(y Mask16s) (z Mask16s) {
	return Mask16s{m: x.m | y.m}
}

// Xor returns the bitwise XOR of x and y.
//
//	z[i] = x[i] ^ y[i]
func (x Mask16s) Xor(y Mask16s) (z Mask16s) {
	return Mask16s{m: x.m ^ y.m}
}

// String returns x in the form "{x[0],x[1],...}", where 0 means false and 1
// means true.
func (x Mask16s) String() string {
	var s [8]int16
	x.ToInt16s().Neg().Store(s[:])
	return simdfmt.SliceToString(s[:])
}

// ToInt16s converts the mask to a vector, where element i is set to ^0 (all bits
// set, e.g., -1) if mask element i is "true", and 0 otherwise.
func (x Mask16s) ToInt16s() (z Int16s) {
	for i := range z.v {
		if x.get(i) {
			z.v[i] = -1
		}
	}
	return z
}

func (x *Mask32s) set(i int, v bool) {
	if v {
		x.m |= 1 << i
	} else {
		x.m &^= 1 << i
	}
}

func (x Mask32s) get(i int) bool {
	return x.m>>i&1 != 0
}

// And returns the bitwise AND of x and y.
//
//	z[i] = x[i] & y[i]
func (x Mask32s) And(y Mask32s) (z Mask32s) {
	return Mask32s{m: x.m & y.m}
}

// AndNot returns the bitwise AND NOT of x and y.
//
//	z[i] = x[i] &^ y[i]
func (x Mask32s) AndNot(y Mask32s) (z Mask32s) {
	return Mask32s{m: x.m &^ y.m}
}

// Not returns the bitwise negation of x.
//
//	z[i] = ^x[i]
func (x Mask32s) Not() (z Mask32s) {
	return Mask32s{m: ^x.m & 0xf}
}

// Or returns the bitwise OR of x and y.
//
//	z[i] = x[i] | y[i]
func (x Mask32s) Or(y Mask32s) (z Mask32s) {
	return Mask32s{m: x.m | y.m}
}

// Xor returns the bitwise XOR of x and y.
//
//	z[i] = x[i] ^ y[i]
func (x Mask32s) Xor(y Mask32s) (z Mask32s) {
	return Mask32s{m: x.m ^ y.m}
}

// String returns x in the form "{x[0],x[1],...}", where 0 means false and 1
// means true.
func (x Mask32s) String() string {
	var s [4]int32
	x.ToInt32s().Neg().Store(s[:])
	return simdfmt.SliceToString(s[:])
}

// ToInt32s converts the mask to a vector, where element i is set to ^0 (all bits
// set, e.g., -1) if mask element i is "true", and 0 otherwise.
func (x Mask32s) ToInt32s() (z Int32s) {
	for i := range z.v {
		if x.get(i) {
			z.v[i] = -1
		}
	}
	return z
}

func (x *Mask64s) set(i int, v bool) {
	if v {
		x.m |= 1 << i
	} else {
		x.m &^= 1 << i
	}
}

func (x Mask64s) get(i int) bool {
	return x.m>>i&1 != 0
}

// And returns the bitwise AND of x and y.
//
//	z[i] = x[i] & y[i]
func (x Mask64s) And(y Mask64s) (z Mask64s) {
	return Mask64s{m: x.m & y.m}
}

// AndNot returns the bitwise AND NOT of x and y.
//
//	z[i] = x[i] &^ y[i]
func (x Mask64s) AndNot(y Mask64s) (z Mask64s) {
	return Mask64s{m: x.m &^ y.m}
}

// Not returns the bitwise negation of x.
//
//	z[i] = ^x[i]
func (x Mask64s) Not() (z Mask64s) {
	return Mask64s{m: ^x.m & 0x3}
}

// Or returns the bitwise OR of x and y.
//
//	z[i] = x[i] | y[i]
func (x Mask64s) Or(y Mask64s) (z Mask64s) {
	return Mask64s{m: x.m | y.m}
}

// Xor returns the bitwise XOR of x and y.
//
//	z[i] = x[i] ^ y[i]
func (x Mask64s) Xor(y Mask64s) (z Mask64s) {
	return Mask64s{m: x.m ^ y.m}
}

// String returns x in the form "{x[0],x[1],...}", where 0 means false and 1
// means true.
func (x Mask64s) String() string {
	var s [2]int64
	x.ToInt64s().Neg().Store(s[:])
	return simdfmt.SliceToString(s[:])
}

// ToInt64s converts the mask to a vector, where element i is set to ^0 (all bits
// set, e.g., -1) if mask element i is "true", and 0 otherwise.
func (x Mask64s) ToInt64s() (z Int64s) {
	for i := range z.v {
		if x.get(i) {
			z.v[i] = -1
		}
	}
	return z
}

func newT(lo, hi uint64) Uint64s {
	return Uint64s{v: [2]uint64{lo, hi}}
}

// mwl returns the 128-bit product of the lower halves of x and y
func (x Uint64s) mwl(y Uint64s) Uint64s {
	hi, lo := bits.Mul64(x.v[0], y.v[0])
	return newT(lo, hi)
}

var (
	// For mK, bits J such that J mod 5 == K are set
	m0 = newT(0x1084210842108421, 0x2108421084210842)
	m1 = newT(0x2108421084210842, 0x4210842108421084)
	m2 = newT(0x4210842108421084, 0x8421084210842108)
	m3 = newT(0x8421084210842108, 0x0842108421084210)
	m4 = newT(0x0842108421084210, 0x1084210842108421)
)

func (x Uint64s) clmul(y Uint64s) Uint64s {
	x0 := x.And(m0)
	x1 := x.And(m1)
	x2 := x.And(m2)
	x3 := x.And(m3)
	x4 := x.And(m4)

	y0 := y.And(m0)
	y1 := y.And(m1)
	y2 := y.And(m2)
	y3 := y.And(m3)
	y4 := y.And(m4)

	// sum of x, y indices == K mod 5; mask index = K
	z := (x0.mwl(y0)).Xor(x1.mwl(y4)).Xor(x4.mwl(y1)).Xor(x2.mwl(y3)).Xor(x3.mwl(y2)).And(m0)
	z = (x3.mwl(y3)).Xor(x2.mwl(y4)).Xor(x4.mwl(y2)).Xor(x0.mwl(y1)).Xor(x1.mwl(y0)).And(m1).Or(z)
	z = (x1.mwl(y1)).Xor(x3.mwl(y4)).Xor(x4.mwl(y3)).Xor(x0.mwl(y2)).Xor(x2.mwl(y0)).And(m2).Or(z)
	z = (x4.mwl(y4)).Xor(x0.mwl(y3)).Xor(x3.mwl(y0)).Xor(x1.mwl(y2)).Xor(x2.mwl(y1)).And(m3).Or(z)
	z = (x2.mwl(y2)).Xor(x0.mwl(y4)).Xor(x4.mwl(y0)).Xor(x1.mwl(y3)).Xor(x3.mwl(y1)).And(m4).Or(z)

	return z
}

// CarrylessMulEven computes the elementwise carryless multiplication of
// even-indexed elements of x and y. The result of each carryless multiply is
// twice the width of the input elements. The high bits are stored in elements
// z[2*i+1] and the low bits are stored in elements z[2*i].
//
//	concat(z[2*i+1], z[2*i]) = clmul(x[2*i], y[2*i])
//
// A carryless multiplication uses bitwise XOR instead of add-with-carry.
// For example, to compute the carryless multiply of 0b1110 and 0b1011:
//
//	     1110
//	   ⊗ 1011
//	  ───────
//	     1110
//	    1110
//	   0000
//	⊕ 1110
//	  ───────
//	  1100010
//
// Carryless multiply can also be viewed as multiplying polynomials with
// coefficients from GF(2). For example, the above example can be represented as
//
//	  (x^3 + x^2 + x^1) * (x^3 + x^1 + x^0)
//	= (x^6 + x^5 + (1^1)x^4 + (1^1)x^3 + (1^1)x^2 + x^1)
//	= (x^6 + x^5 + x^1)
//
// Performance: If the CPU has no carryless multiply instruction at the vector
// size in use, this is implemented with narrower instructions, or with
// software if it has none at all. That is slower than the instruction, and
// can be the case even when [Emulated] returns false.
func (x Uint64s) CarrylessMulEven(y Uint64s) (z Uint64s) {
	return x.clmul(y)
}

// CarrylessMulEvenOdd computes the elementwise carryless multiplication of
// even-indexed elements of x and odd-indexed elements of y. The result of each
// carryless multiply is twice the width of the input elements. The high bits
// are stored in elements z[2*i+1] and the low bits are stored in elements
// z[2*i].
//
//	concat(z[2*i+1], z[2*i]) = clmul(x[2*i], y[2*i+1])
//
// See [CarrylessMulEven] for details about carryless multiply.
//
// Performance: If the CPU has no carryless multiply instruction at the vector
// size in use, this is implemented with narrower instructions, or with
// software if it has none at all. That is slower than the instruction, and
// can be the case even when [Emulated] returns false.
func (x Uint64s) CarrylessMulEvenOdd(y Uint64s) (z Uint64s) {
	y.v[0] = y.v[1]
	return x.clmul(y)
}

// CarrylessMulOdd computes the elementwise carryless multiplication of
// odd-indexed elements of x and y. The result of each carryless multiply is
// twice the width of the input elements. The high bits are stored in elements
// z[2*i+1] and the low bits are stored in elements z[2*i].
//
//	concat(z[2*i+1], z[2*i]) = clmul(x[2*i+1], y[2*i+1])
//
// See [CarrylessMulEven] for details about carryless multiply.
//
// Performance: If the CPU has no carryless multiply instruction at the vector
// size in use, this is implemented with narrower instructions, or with
// software if it has none at all. That is slower than the instruction, and
// can be the case even when [Emulated] returns false.
func (x Uint64s) CarrylessMulOdd(y Uint64s) (z Uint64s) {
	x.v[0] = x.v[1]
	y.v[0] = y.v[1]
	return x.clmul(y)
}

// CarrylessMulOddEven computes the elementwise carryless multiplication of
// odd-indexed elements of x and even-indexed elements of y. The result of each
// carryless multiply is twice the width of the input elements. The high bits
// are stored in elements z[2*i+1] and the low bits are stored in elements
// z[2*i].
//
//	concat(z[2*i+1], z[2*i]) = clmul(x[2*i+1], y[2*i])
//
// See [CarrylessMulEven] for details about carryless multiply.
//
// Performance: If the CPU has no carryless multiply instruction at the vector
// size in use, this is implemented with narrower instructions, or with
// software if it has none at all. That is slower than the instruction, and
// can be the case even when [Emulated] returns false.
func (x Uint64s) CarrylessMulOddEven(y Uint64s) (z Uint64s) {
	x.v[0] = x.v[1]
	return x.clmul(y)
}

// OnesCount counts the number of one bits ("population count") in
// each element.
//
//	z[i] = bits.OnesCount(x[i])
func (x Int8s) OnesCount() (z Int8s) {
	for i := range z.v {
		z.v[i] = int8(bits.OnesCount8(uint8(x.v[i])))
	}
	return z
}

// OnesCount counts the number of one bits ("population count") in
// each element.
//
//	z[i] = bits.OnesCount(x[i])
func (x Uint8s) OnesCount() (z Uint8s) {
	for i := range z.v {
		z.v[i] = uint8(bits.OnesCount8(uint8(x.v[i])))
	}
	return z
}

const (
	by8  = 0x0101010101010101
	by16 = 0x0001000100010001
)

// BroadcastInt8s returns a vector with the input x assigned to all elements of the
// result.
func BroadcastInt8s(x int8) (z Int8s) {
	for i := range z.v {
		z.v[i] = x
	}
	return z
}

// BroadcastInt16s returns a vector with the input x assigned to all elements of the
// result.
func BroadcastInt16s(x int16) (z Int16s) {
	for i := range z.v {
		z.v[i] = x
	}
	return z
}

// BroadcastInt32s returns a vector with the input x assigned to all elements of the
// result.
func BroadcastInt32s(x int32) (z Int32s) {
	for i := range z.v {
		z.v[i] = x
	}
	return z
}

// BroadcastInt64s returns a vector with the input x assigned to all elements of the
// result.
func BroadcastInt64s(x int64) (z Int64s) {
	for i := range z.v {
		z.v[i] = x
	}
	return z
}

// BroadcastUint8s returns a vector with the input x assigned to all elements of the
// result.
func BroadcastUint8s(x uint8) (z Uint8s) {
	for i := range z.v {
		z.v[i] = x
	}
	return z
}

// BroadcastUint16s returns a vector with the input x assigned to all elements of the
// result.
func BroadcastUint16s(x uint16) (z Uint16s) {
	for i := range z.v {
		z.v[i] = x
	}
	return z
}

// BroadcastUint32s returns a vector with the input x assigned to all elements of the
// result.
func BroadcastUint32s(x uint32) (z Uint32s) {
	for i := range z.v {
		z.v[i] = x
	}
	return z
}

// BroadcastUint64s returns a vector with the input x assigned to all elements of the
// result.
func BroadcastUint64s(x uint64) (z Uint64s) {
	for i := range z.v {
		z.v[i] = x
	}
	return z
}

// BroadcastFloat32s returns a vector with the input x assigned to all elements of the
// result.
func BroadcastFloat32s(x float32) (z Float32s) {
	for i := range z.v {
		z.v[i] = x
	}
	return z
}

// BroadcastFloat64s returns a vector with the input x assigned to all elements of the
// result.
func BroadcastFloat64s(x float64) (z Float64s) {
	for i := range z.v {
		z.v[i] = x
	}
	return z
}

// All returns true when all positions in mask x are true.
func (x Mask8s) All() bool {
	return x.m == 0xffff
}

// Any returns true when any position in mask x is true.
func (x Mask8s) Any() bool {
	return x.m != 0
}

// None returns true when no positions in mask x are set.
func (x Mask8s) None() bool {
	return x.m == 0
}

// All returns true when all positions in mask x are true.
func (x Mask16s) All() bool {
	return x.m == 0xff
}

// Any returns true when any position in mask x is true.
func (x Mask16s) Any() bool {
	return x.m != 0
}

// None returns true when no positions in mask x are set.
func (x Mask16s) None() bool {
	return x.m == 0
}

// All returns true when all positions in mask x are true.
func (x Mask32s) All() bool {
	return x.m == 0xf
}

// Any returns true when any position in mask x is true.
func (x Mask32s) Any() bool {
	return x.m != 0
}

// None returns true when no positions in mask x are set.
func (x Mask32s) None() bool {
	return x.m == 0
}

// All returns true when all positions in mask x are true.
func (x Mask64s) All() bool {
	return x.m == 0x3
}

// Any returns true when any position in mask x is true.
func (x Mask64s) Any() bool {
	return x.m != 0
}

// None returns true when no positions in mask x are set.
func (x Mask64s) None() bool {
	return x.m == 0
}

// TrailingZeros returns the number of low-order false (zero) elements in mask
// x. If the mask is entirely false, it returns x.Len().
func (x Mask8s) TrailingZeros() int {
	return bits.TrailingZeros32(uint32(x.m) | 1<<16)
}

// TrailingZeros returns the number of low-order false (zero) elements in mask
// x. If the mask is entirely false, it returns x.Len().
func (x Mask16s) TrailingZeros() int {
	return bits.TrailingZeros32(uint32(x.m) | 1<<8)
}

// TrailingZeros returns the number of low-order false (zero) elements in mask
// x. If the mask is entirely false, it returns x.Len().
func (x Mask32s) TrailingZeros() int {
	return bits.TrailingZeros32(uint32(x.m) | 1<<4)
}

// TrailingZeros returns the number of low-order false (zero) elements in mask
// x. If the mask is entirely false, it returns x.Len().
func (x Mask64s) TrailingZeros() int {
	return bits.TrailingZeros32(uint32(x.m) | 1<<2)
}

// Width-changing conversions. These keep the vector width, so narrowing
// conversions fill the low elements of the result and zero the rest, and
// widening conversions convert only the low elements of x.

// ExtendToInt16 sign-extends each element of x to int16.
//
//	z[i] = int16(x[i])
//
// Only the low z.Len() elements of x are converted.
// The remaining elements of x are ignored.
func (x Int8s) ExtendToInt16() (z Int16s) {
	for i := 0; i < 8; i++ {
		z.set(i, int16(x.get(i)))
	}
	return z
}

// ExtendToInt32 sign-extends each element of x to int32.
//
//	z[i] = int32(x[i])
//
// Only the low z.Len() elements of x are converted.
// The remaining elements of x are ignored.
func (x Int16s) ExtendToInt32() (z Int32s) {
	for i := 0; i < 4; i++ {
		z.set(i, int32(x.get(i)))
	}
	return z
}

// ExtendToInt64 sign-extends each element of x to int64.
//
//	z[i] = int64(x[i])
//
// Only the low z.Len() elements of x are converted.
// The remaining elements of x are ignored.
func (x Int32s) ExtendToInt64() (z Int64s) {
	for i := 0; i < 2; i++ {
		z.set(i, int64(x.get(i)))
	}
	return z
}

// ExtendToUint16 zero-extends each element of x to uint16.
//
//	z[i] = uint16(x[i])
//
// Only the low z.Len() elements of x are converted.
// The remaining elements of x are ignored.
func (x Uint8s) ExtendToUint16() (z Uint16s) {
	for i := 0; i < 8; i++ {
		z.set(i, uint16(x.get(i)))
	}
	return z
}

// ExtendToUint32 zero-extends each element of x to uint32.
//
//	z[i] = uint32(x[i])
//
// Only the low z.Len() elements of x are converted.
// The remaining elements of x are ignored.
func (x Uint16s) ExtendToUint32() (z Uint32s) {
	for i := 0; i < 4; i++ {
		z.set(i, uint32(x.get(i)))
	}
	return z
}

// ExtendToUint64 zero-extends each element of x to uint64.
//
//	z[i] = uint64(x[i])
//
// Only the low z.Len() elements of x are converted.
// The remaining elements of x are ignored.
func (x Uint32s) ExtendToUint64() (z Uint64s) {
	for i := 0; i < 2; i++ {
		z.set(i, uint64(x.get(i)))
	}
	return z
}

// TruncToInt8 converts each element of x to int8 by discarding its high
// bits.
//
//	z[i] = int8(x[i])
//
// The results are stored in the low x.Len() elements of z.
// The remaining elements of z are zero.
func (x Int16s) TruncToInt8() (z Int8s) {
	for i := 0; i < 8; i++ {
		z.set(i, int8(x.get(i)))
	}
	return z
}

// TruncToInt16 converts each element of x to int16 by discarding its high
// bits.
//
//	z[i] = int16(x[i])
//
// The results are stored in the low x.Len() elements of z.
// The remaining elements of z are zero.
func (x Int32s) TruncToInt16() (z Int16s) {
	for i := 0; i < 4; i++ {
		z.set(i, int16(x.get(i)))
	}
	return z
}

// TruncToInt32 converts each element of x to int32 by discarding its high
// bits.
//
//	z[i] = int32(x[i])
//
// The results are stored in the low x.Len() elements of z.
// The remaining elements of z are zero.
func (x Int64s) TruncToInt32() (z Int32s) {
	for i := 0; i < 2; i++ {
		z.set(i, int32(x.get(i)))
	}
	return z
}

// TruncToUint8 converts each element of x to uint8 by discarding its high
// bits.
//
//	z[i] = uint8(x[i])
//
// The results are stored in the low x.Len() elements of z.
// The remaining elements of z are zero.
func (x Uint16s) TruncToUint8() (z Uint8s) {
	for i := 0; i < 8; i++ {
		z.set(i, uint8(x.get(i)))
	}
	return z
}

// TruncToUint16 converts each element of x to uint16 by discarding its high
// bits.
//
//	z[i] = uint16(x[i])
//
// The results are stored in the low x.Len() elements of z.
// The remaining elements of z are zero.
func (x Uint32s) TruncToUint16() (z Uint16s) {
	for i := 0; i < 4; i++ {
		z.set(i, uint16(x.get(i)))
	}
	return z
}

// TruncToUint32 converts each element of x to uint32 by discarding its high
// bits.
//
//	z[i] = uint32(x[i])
//
// The results are stored in the low x.Len() elements of z.
// The remaining elements of z are zero.
func (x Uint64s) TruncToUint32() (z Uint32s) {
	for i := 0; i < 2; i++ {
		z.set(i, uint32(x.get(i)))
	}
	return z
}

// SaturateToInt8 converts each element of x to int8, saturating values
// that are outside the range of int8.
//
//	z[i] = sat(x[i])
//
// The results are stored in the low x.Len() elements of z.
// The remaining elements of z are zero.
func (x Int16s) SaturateToInt8() (z Int8s) {
	for i := 0; i < 8; i++ {
		z.set(i, int8(min(max(x.get(i), math.MinInt8), math.MaxInt8)))
	}
	return z
}

// SaturateToUint8 converts each element of x to uint8, saturating values
// that are outside the range of uint8. Negative values become 0.
//
//	z[i] = sat(x[i])
//
// The results are stored in the low x.Len() elements of z.
// The remaining elements of z are zero.
func (x Int16s) SaturateToUint8() (z Uint8s) {
	for i := 0; i < 8; i++ {
		z.set(i, uint8(min(max(x.get(i), 0), math.MaxUint8)))
	}
	return z
}

// SaturateToUint8 converts each element of x to uint8, saturating values
// that are outside the range of uint8.
//
//	z[i] = sat(x[i])
//
// The results are stored in the low x.Len() elements of z.
// The remaining elements of z are zero.
func (x Uint16s) SaturateToUint8() (z Uint8s) {
	for i := 0; i < 8; i++ {
		z.set(i, uint8(min(x.get(i), math.MaxUint8)))
	}
	return z
}

// SaturateToInt16 converts each element of x to int16, saturating values
// that are outside the range of int16.
//
//	z[i] = sat(x[i])
//
// The results are stored in the low x.Len() elements of z.
// The remaining elements of z are zero.
func (x Int32s) SaturateToInt16() (z Int16s) {
	for i := 0; i < 4; i++ {
		z.set(i, int16(min(max(x.get(i), math.MinInt16), math.MaxInt16)))
	}
	return z
}

// SaturateToUint16 converts each element of x to uint16, saturating values
// that are outside the range of uint16. Negative values become 0.
//
//	z[i] = sat(x[i])
//
// The results are stored in the low x.Len() elements of z.
// The remaining elements of z are zero.
func (x Int32s) SaturateToUint16() (z Uint16s) {
	for i := 0; i < 4; i++ {
		z.set(i, uint16(min(max(x.get(i), 0), math.MaxUint16)))
	}
	return z
}

// SaturateToUint16 converts each element of x to uint16, saturating values
// that are outside the range of uint16.
//
//	z[i] = sat(x[i])
//
// The results are stored in the low x.Len() elements of z.
// The remaining elements of z are zero.
func (x Uint32s) SaturateToUint16() (z Uint16s) {
	for i := 0; i < 4; i++ {
		z.set(i, uint16(min(x.get(i), math.MaxUint16)))
	}
	return z
}

// SaturateToInt32 converts each element of x to int32, saturating values
// that are outside the range of int32.
//
//	z[i] = sat(x[i])
//
// The results are stored in the low x.Len() elements of z.
// The remaining elements of z are zero.
func (x Int64s) SaturateToInt32() (z Int32s) {
	for i := 0; i < 2; i++ {
		z.set(i, int32(min(max(x.get(i), math.MinInt32), math.MaxInt32)))
	}
	return z
}

// SaturateToUint32 converts each element of x to uint32, saturating values
// that are outside the range of uint32. Negative values become 0.
//
//	z[i] = sat(x[i])
//
// The results are stored in the low x.Len() elements of z.
// The remaining elements of z are zero.
func (x Int64s) SaturateToUint32() (z Uint32s) {
	for i := 0; i < 2; i++ {
		z.set(i, uint32(min(max(x.get(i), 0), math.MaxUint32)))
	}
	return z
}

// SaturateToUint32 converts each element of x to uint32, saturating values
// that are outside the range of uint32.
//
//	z[i] = sat(x[i])
//
// The results are stored in the low x.Len() elements of z.
// The remaining elements of z are zero.
func (x Uint64s) SaturateToUint32() (z Uint32s) {
	for i := 0; i < 2; i++ {
		z.set(i, uint32(min(x.get(i), math.MaxUint32)))
	}
	return z
}

// ConvertToFloat64 converts each element of x to float64.
//
//	z[i] = float64(x[i])
//
// Only the low z.Len() elements of x are converted.
// The remaining elements of x are ignored.
func (x Float32s) ConvertToFloat64() (z Float64s) {
	for i := 0; i < 2; i++ {
		z.set(i, float64(x.get(i)))
	}
	return z
}

// ConvertToFloat32 converts each element of x to float32.
//
//	z[i] = float32(x[i])
//
// The results are rounded to the nearest representable value, or ±inf if they
// cannot be represented.
//
// The results are stored in the low x.Len() elements of z.
// The remaining elements of z are zero.
func (x Float64s) ConvertToFloat32() (z Float32s) {
	for i := 0; i < 2; i++ {
		z.set(i, float32(x.get(i)))
	}
	return z
}

// ConvertToFloat64 converts each element of x to float64.
//
//	z[i] = float64(x[i])
//
// Only the low z.Len() elements of x are converted.
// The remaining elements of x are ignored.
func (x Int32s) ConvertToFloat64() (z Float64s) {
	for i := 0; i < 2; i++ {
		z.set(i, float64(x.get(i)))
	}
	return z
}

// ConvertToInt32 converts each element of x to int32.
//
//	z[i] = int32(x[i])
//
// When a conversion is inexact, this truncates the result (rounds toward zero).
//
// The handling of NaN and values whose truncated result is outside the
// representable range of int32 is architecture-dependent. ARM64 and WASM map
// NaN to 0 and saturate out-of-range values (including ±Inf). AMD64 returns
// math.MinInt32 (the integer indefinite value) for NaN and all out-of-range
// values.
//
//	trunc(x)          ARM64/WASM  AMD64
//	----------------  ----------  --------
//	NaN               0           MinInt32
//	< MinInt32, -Inf  MinInt32    MinInt32
//	> MaxInt32, +Inf  MaxInt32    MinInt32
//
// The results are stored in the low x.Len() elements of z.
// The remaining elements of z are zero.
func (x Float64s) ConvertToInt32() (z Int32s) {
	for i := 0; i < 2; i++ {
		z.set(i, int32(x.get(i)))
	}
	return z
}

func reduceMaxSlice[E int8 | int16 | int32 | int64 | uint8 | uint16 | uint32 | uint64 | float32 | float64](v []E) E {
	z := v[0]
	for _, e := range v[1:] {
		z = max(z, e)
	}
	return z
}

func reduceMinSlice[E int8 | int16 | int32 | int64 | uint8 | uint16 | uint32 | uint64 | float32 | float64](v []E) E {
	z := v[0]
	for _, e := range v[1:] {
		z = min(z, e)
	}
	return z
}

// ReduceMax returns the largest element of x.
//
//	z = max(x[0], x[1], ...)
func (x Int8s) ReduceMax() (z int8) { return reduceMaxSlice(x.v[:]) }

// ReduceMin returns the smallest element of x.
//
//	z = min(x[0], x[1], ...)
func (x Int8s) ReduceMin() (z int8) { return reduceMinSlice(x.v[:]) }

// ReduceMax returns the largest element of x.
//
//	z = max(x[0], x[1], ...)
func (x Int16s) ReduceMax() (z int16) { return reduceMaxSlice(x.v[:]) }

// ReduceMin returns the smallest element of x.
//
//	z = min(x[0], x[1], ...)
func (x Int16s) ReduceMin() (z int16) { return reduceMinSlice(x.v[:]) }

// ReduceMax returns the largest element of x.
//
//	z = max(x[0], x[1], ...)
func (x Int32s) ReduceMax() (z int32) { return reduceMaxSlice(x.v[:]) }

// ReduceMin returns the smallest element of x.
//
//	z = min(x[0], x[1], ...)
func (x Int32s) ReduceMin() (z int32) { return reduceMinSlice(x.v[:]) }

// ReduceMax returns the largest element of x.
//
//	z = max(x[0], x[1], ...)
func (x Int64s) ReduceMax() (z int64) { return reduceMaxSlice(x.v[:]) }

// ReduceMin returns the smallest element of x.
//
//	z = min(x[0], x[1], ...)
func (x Int64s) ReduceMin() (z int64) { return reduceMinSlice(x.v[:]) }

// ReduceMax returns the largest element of x.
//
//	z = max(x[0], x[1], ...)
func (x Uint8s) ReduceMax() (z uint8) { return reduceMaxSlice(x.v[:]) }

// ReduceMin returns the smallest element of x.
//
//	z = min(x[0], x[1], ...)
func (x Uint8s) ReduceMin() (z uint8) { return reduceMinSlice(x.v[:]) }

// ReduceMax returns the largest element of x.
//
//	z = max(x[0], x[1], ...)
func (x Uint16s) ReduceMax() (z uint16) { return reduceMaxSlice(x.v[:]) }

// ReduceMin returns the smallest element of x.
//
//	z = min(x[0], x[1], ...)
func (x Uint16s) ReduceMin() (z uint16) { return reduceMinSlice(x.v[:]) }

// ReduceMax returns the largest element of x.
//
//	z = max(x[0], x[1], ...)
func (x Uint32s) ReduceMax() (z uint32) { return reduceMaxSlice(x.v[:]) }

// ReduceMin returns the smallest element of x.
//
//	z = min(x[0], x[1], ...)
func (x Uint32s) ReduceMin() (z uint32) { return reduceMinSlice(x.v[:]) }

// ReduceMax returns the largest element of x.
//
//	z = max(x[0], x[1], ...)
func (x Uint64s) ReduceMax() (z uint64) { return reduceMaxSlice(x.v[:]) }

// ReduceMin returns the smallest element of x.
//
//	z = min(x[0], x[1], ...)
func (x Uint64s) ReduceMin() (z uint64) { return reduceMinSlice(x.v[:]) }

// ReduceMax returns the largest element of x.
//
//	z = max(x[0], x[1], ...)
//
// If any element is NaN, the result is NaN, and -0 is considered less than +0.
// This matches Go's max built-in and the IEEE 754-2019 maximum operation. Note
// that on AMD64 (and only AMD64), it differs from [Max].
func (x Float32s) ReduceMax() (z float32) { return reduceMaxSlice(x.v[:]) }

// ReduceMin returns the smallest element of x.
//
//	z = min(x[0], x[1], ...)
//
// If any element is NaN, the result is NaN, and -0 is considered less than +0.
// This matches Go's min built-in and the IEEE 754-2019 minimum operation. Note
// that on AMD64 (and only AMD64), it differs from [Min].
func (x Float32s) ReduceMin() (z float32) { return reduceMinSlice(x.v[:]) }

// ReduceMax returns the largest element of x.
//
//	z = max(x[0], x[1], ...)
//
// If any element is NaN, the result is NaN, and -0 is considered less than +0.
// This matches Go's max built-in and the IEEE 754-2019 maximum operation. Note
// that on AMD64 (and only AMD64), it differs from [Max].
func (x Float64s) ReduceMax() (z float64) { return reduceMaxSlice(x.v[:]) }

// ReduceMin returns the smallest element of x.
//
//	z = min(x[0], x[1], ...)
//
// If any element is NaN, the result is NaN, and -0 is considered less than +0.
// This matches Go's min built-in and the IEEE 754-2019 minimum operation. Note
// that on AMD64 (and only AMD64), it differs from [Min].
func (x Float64s) ReduceMin() (z float64) { return reduceMinSlice(x.v[:]) }

// lanesToWords packs the lanes of v into two 64-bit words, with lane 0 in the
// low bits of the first word. This defines the lane order of reshapes
// independently of the platform's byte order.
func lanesToWords[E uint8 | uint16 | uint32 | uint64](v []E) (w [2]uint64) {
	bits := 128 / len(v)
	for i, e := range v {
		w[i*bits/64] |= uint64(e) << (i * bits % 64)
	}
	return w
}

// wordsToLanes is the inverse of lanesToWords.
func wordsToLanes[E uint8 | uint16 | uint32 | uint64](w [2]uint64, v []E) {
	bits := 128 / len(v)
	for i := range v {
		v[i] = E(w[i*bits/64] >> (i * bits % 64))
	}
}
