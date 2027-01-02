// Copyright 2017 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package big

import (
	"math"
	"sync"
)

var threeOnce struct {
	sync.Once
	v *Float
}

func three() *Float {
	threeOnce.Do(func() {
		threeOnce.v = NewFloat(3.0)
	})
	return threeOnce.v
}

// Sqrt sets z to the rounded square root of x, and returns it.
//
// If z's precision is 0, it is changed to x's precision before the
// operation. Rounding is performed according to z's precision and
// rounding mode, and z's accuracy reports the result's error relative
// to the exact square root.
//
// The function panics if x < 0. The value of z is undefined in that
// case.
func (z *Float) Sqrt(x *Float) *Float {
	if debugFloat {
		x.validate()
	}

	if z.prec == 0 {
		z.prec = x.prec
	}

	if x.Sign() == -1 {
		// following IEEE754-2008 (section 7.2)
		panic(ErrNaN{"square root of negative operand"})
	}

	// handle ±0 and +∞
	if x.form != finite {
		z.acc = Exact
		z.form = x.form
		z.neg = x.neg // IEEE754-2008 requires √±0 = ±0
		return z
	}

	// Work with a separate mantissa so that x.MantExp doesn't change
	// z's precision or rounding mode, even when z == x.
	var m Float
	b := int64(x.MantExp(&m))
	// Make the exponent even, keeping 1/4 <= m < 1 and 1/2 <= √m < 1.
	if b&1 != 0 {
		m.exp--
		b++
	}

	// Compute at least one extra bit (the rounding bit). The remainder
	// supplies the sticky bit for the final rounding.
	prec, mode := z.prec, z.mode
	var sbit uint
	var ok bool
	// Allow room for the rounding bit, guard bits and exact products.
	if prec < MaxPrec/2-sqrtGuardBits {
		z.prec, z.mode = prec+1, ToZero
		sbit, ok = z.sqrtInverse(&m)
		z.prec, z.mode = prec, mode
	}
	if !ok {
		sbit = z.sqrtInt(&m)
	}
	z.neg = false
	z.setExpAndRound(b/2, sbit)
	return z
}

const sqrtGuardBits = 32

// sqrtInverse computes √x rounded down to z.prec bits and returns 1
// if inexact. If the estimate is too far off, it returns ok == false.
// It requires 1/4 <= x < 1 and z.mode == ToZero.
// Avoid division by solving
//
//	1/t² - x = 0
//
// for t (using Newton's method), and then inverting.
func (z *Float) sqrtInverse(x *Float) (sbit uint, ok bool) {
	// let
	//   f(t) = 1/t² - x
	// then
	//   g(t) = f(t)/f'(t) = -½t(1 - xt²)
	// and the next guess is given by
	//   t2 = t - g(t) = ½t(3 - xt²)
	// Reuse the temporary mantissas for the final square and correction.
	stk := getStack()
	defer stk.free()
	n := int(z.prec/_W) + 1
	u := &Float{mant: stk.nat(2*n + 2)}
	v := &Float{mant: stk.nat(2*n + 2)}
	three := three()
	ng := func(t *Float) *Float {
		u.prec = t.prec
		v.prec = t.prec
		u.Mul(t, t)     // u = t²
		v.Mul(x, u)     // v = xt²
		u.Sub(three, v) // u = 3 - xt²
		v.Mul(t, u)     // v = t(3 - xt²)
		v.exp--         //   = ½t(3 - xt²)
		return t.Set(v)
	}

	xf, _ := x.Float64()
	sqi := &Float{mant: stk.nat(2*n + 2)}
	sqi.SetFloat64(1 / math.Sqrt(xf))
	for prec := z.prec + sqrtGuardBits; sqi.prec < prec; {
		// Leave room for rounding errors in each Newton step.
		sqi.prec = min(2*sqi.prec-4, prec)
		sqi = ng(sqi)
	}
	// sqi = 1/√x

	// Truncate x/√x, then check the approximation by squaring it
	// exactly. Reuse u for the square and v for the adjacent float.
	z.Mul(x, sqi)
	u.prec = MaxPrec
	v.prec = z.prec
	// √x has exponent 0, so its last bit has weight 2**-z.prec.
	ulp := &Float{prec: 1, form: finite, mant: nat{1 << (_W - 1)}, exp: 1 - int32(z.prec)}
	// Accept the estimate only if it and its neighbor bracket √x.
	// An unusually poor estimate must not lead to a linear search.
	cmp := u.Mul(z, z).Cmp(x)
	if cmp == 0 {
		return 0, true
	}
	if cmp > 0 {
		v.Sub(z, ulp)
	} else {
		v.Add(z, ulp)
	}
	switch u.Mul(v, v).Cmp(x) {
	case cmp:
		return 0, false // both on the same side
	case 0:
		z.Set(v)
		return 0, true
	case -1:
		z.Set(v) // v is the lower neighbor
	}
	return 1, true
}

// sqrtInt computes √m by integer square root when the approximation
// didn't bracket it or the working precision wouldn't fit in a Float.
func (z *Float) sqrtInt(m *Float) uint {
	// Keep enough whole words to include the rounding bit. Scaling
	// m by 2**(2*n*_W) gives a square root with exactly n words.
	// Dropping the fractional part before taking the integer square
	// root cannot change its floor, but can affect the sticky bit.
	stk := getStack()
	defer stk.free()
	n := int(z.prec/_W) + 1
	// First try an exact root without padding a small input to
	// a potentially much larger result precision.
	for k := min(n, len(m.mant)); ; k = n {
		a := stk.nat(2 * k)
		var sbit uint
		if d := len(a) - len(m.mant); d >= 0 {
			clear(a[:d])
			copy(a[d:], m.mant)
		} else {
			sbit = m.mant.sticky(uint(-d) * _W)
			copy(a, m.mant[-d:])
		}
		if m.exp < 0 && rshVU(a, a, 1) != 0 {
			sbit = 1
		}
		z.mant = z.mant.sqrt(stk, a)
		if sbit == 0 && stk.nat(2*k).sqr(stk, z.mant).cmp(a) == 0 {
			return 0
		}
		if k == n {
			return 1
		}
	}
}
