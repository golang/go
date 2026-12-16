// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build goexperiment.simdstable && (amd64 || arm64 || wasm)

// TODO(go.dev/issue/83549): reflect doesn't yet support calls that pass SIMD
// values as parameters or results on platforms that pass arguments in
// registers, and panics instead. Once it does, these tests should check that
// such calls return the right result on all platforms, rather than that they
// panic.

package reflect_test

import (
	"internal/abi"
	. "reflect"
	"runtime"
	"simd/archsimd"
	"strings"
	"testing"
)

// These platforms all support Int32x4.

//go:noinline
func simdAdd(x, y archsimd.Int32x4) archsimd.Int32x4 { return x.Add(y) }

//go:noinline
func simdResult() archsimd.Int32x4 { return archsimd.BroadcastInt32x4(7) }

type simdStruct struct {
	V archsimd.Int32x4
	P *int
}

//go:noinline
func simdInStruct(s simdStruct) int { return *s.P + int(s.V.Elem(0)) }

type myInt32x4 archsimd.Int32x4

//go:noinline
func simdDefined(x myInt32x4) myInt32x4 { return x }

//go:noinline
func simdPointer(p *archsimd.Int32x4, s []archsimd.Int32x4) int32 {
	return p.Add(s[0]).Elem(0)
}

// skipIfNoInt32x4 skips the test if the CPU doesn't support the Int32x4
// operations these tests use. On amd64, they require AVX. arm64 and wasm always
// support them.
func skipIfNoInt32x4(t *testing.T) {
	if runtime.GOARCH == "amd64" && !archsimd.X86.AVX() {
		t.Skip("requires AVX")
	}
}

// simdRegABI reports whether SIMD values are passed in registers, in which
// case reflect calls that pass them must panic.
const simdRegABI = abi.FloatArgRegs > 0

// checkSIMDCall checks a reflect call, made by call, that passes SIMD values as
// parameters or results. If SIMD values are passed in registers, call must
// panic. Otherwise, it must return want.
func checkSIMDCall(t *testing.T, name string, want any, call func() any) {
	t.Helper()
	var got, r any
	func() {
		defer func() { r = recover() }()
		got = call()
	}()
	if simdRegABI {
		if s, ok := r.(string); !ok || !strings.Contains(s, "SIMD") {
			t.Errorf("%s: got result %v and panic %v, want SIMD panic", name, got, r)
		}
		return
	}
	if r != nil {
		t.Errorf("%s: unexpected panic: %v", name, r)
	} else if got != want {
		t.Errorf("%s: got %v, want %v", name, got, want)
	}
}

// TestSIMDCall checks each reflect API that makes calls, using simd/archsimd
// types, which are always hardware vectors. TestReflectCall in package simd
// covers the portable simd types, which can also be emulated.
func TestSIMDCall(t *testing.T) {
	skipIfNoInt32x4(t)

	x := archsimd.LoadInt32x4([]int32{1, 2, 3, 4})
	y := archsimd.LoadInt32x4([]int32{10, 20, 30, 40})
	sum := simdAdd(x, y)
	typ := TypeOf(x)

	checkSIMDCall(t, "Call", sum, func() any {
		return ValueOf(simdAdd).Call([]Value{ValueOf(x), ValueOf(y)})[0].Interface()
	})
	checkSIMDCall(t, "Call with only a result", simdResult(), func() any {
		return ValueOf(simdResult).Call(nil)[0].Interface()
	})
	k := 5
	checkSIMDCall(t, "Call with a struct", 6, func() any {
		return ValueOf(simdInStruct).Call([]Value{ValueOf(simdStruct{x, &k})})[0].Interface()
	})
	checkSIMDCall(t, "Call with a defined type", myInt32x4(x), func() any {
		return ValueOf(simdDefined).Call([]Value{ValueOf(myInt32x4(x))})[0].Interface()
	})
	checkSIMDCall(t, "Method", sum, func() any {
		return ValueOf(x).MethodByName("Add").Call([]Value{ValueOf(y)})[0].Interface()
	})
	checkSIMDCall(t, "Method.Func", sum, func() any {
		m, _ := typ.MethodByName("Add")
		return m.Func.Call([]Value{ValueOf(x), ValueOf(y)})[0].Interface()
	})
	checkSIMDCall(t, "method value", sum, func() any {
		f := ValueOf(x).MethodByName("Add").Interface().(func(archsimd.Int32x4) archsimd.Int32x4)
		return f(y)
	})
	checkSIMDCall(t, "MakeFunc", sum, func() any {
		var f func(x, y archsimd.Int32x4) archsimd.Int32x4
		ValueOf(&f).Elem().Set(MakeFunc(TypeOf(f), func(in []Value) []Value {
			return []Value{ValueOf(simdAdd(in[0].Interface().(archsimd.Int32x4), in[1].Interface().(archsimd.Int32x4)))}
		}))
		return f(x, y)
	})
	checkSIMDCall(t, "FuncOf", x, func() any {
		f := MakeFunc(FuncOf([]Type{typ}, []Type{typ}, false), func(in []Value) []Value { return in })
		return f.Call([]Value{ValueOf(x)})[0].Interface()
	})
	checkSIMDCall(t, "StructOf", x, func() any {
		st := StructOf([]StructField{{Name: "V", Type: typ}})
		f := MakeFunc(FuncOf([]Type{st}, []Type{typ}, false), func(in []Value) []Value {
			return []Value{in[0].Field(0)}
		})
		arg := New(st).Elem()
		arg.Field(0).Set(ValueOf(x))
		return f.Call([]Value{arg})[0].Interface()
	})
	checkSIMDCall(t, "ArrayOf", x, func() any {
		at := ArrayOf(1, typ)
		f := MakeFunc(FuncOf([]Type{at}, []Type{typ}, false), func(in []Value) []Value {
			return []Value{in[0].Index(0)}
		})
		arg := New(at).Elem()
		arg.Index(0).Set(ValueOf(x))
		return f.Call([]Value{arg})[0].Interface()
	})
}

// TestSIMDCallAllowed checks reflect calls that involve SIMD types but don't
// pass a SIMD value as a parameter or result. These work on all platforms.
func TestSIMDCallAllowed(t *testing.T) {
	skipIfNoInt32x4(t)

	x := archsimd.LoadInt32x4([]int32{1, 2, 3, 4})
	y := archsimd.LoadInt32x4([]int32{10, 20, 30, 40})

	// A method value's receiver is passed as a pointer.
	if got, want := ValueOf(x).MethodByName("String").Call(nil)[0].String(), x.String(); got != want {
		t.Errorf("String: got %q, want %q", got, want)
	}
	if got, want := ValueOf(x).MethodByName("Len").Call(nil)[0].Int(), int64(x.Len()); got != want {
		t.Errorf("Len: got %d, want %d", got, want)
	}
	if got, want := ValueOf(x).MethodByName("String").Interface().(func() string)(), x.String(); got != want {
		t.Errorf("String method value: got %q, want %q", got, want)
	}

	// Pointers to and slices of SIMD values are passed like any other.
	got := ValueOf(simdPointer).Call([]Value{ValueOf(&x), ValueOf([]archsimd.Int32x4{y})})[0].Int()
	if want := int64(simdPointer(&x, []archsimd.Int32x4{y})); got != want {
		t.Errorf("simdPointer: got %d, want %d", got, want)
	}
}
