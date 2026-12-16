// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build goexperiment.simdstable

package simd_test

import (
	"reflect"
	"runtime"
	"simd"
	"strings"
	"testing"
)

func simdRecoverInline(dst *any) {
	v := simd.BroadcastInt32s(1)
	if v.ReduceSum() != int32(v.Len()) {
		panic("unexpected simd sum")
	}
	*dst = recover()
}

//go:noinline
func simdRecoverNoInline(dst *any) {
	v := simd.BroadcastInt32s(1)
	if v.ReduceSum() != int32(v.Len()) {
		panic("unexpected simd sum")
	}
	*dst = recover()
}

//go:noinline
func simdRecoverWithArg(dst *any, tag int) {
	v := simd.BroadcastInt32s(int32(tag))
	if v.ReduceSum() != int32(tag)*int32(v.Len()) {
		panic("unexpected simd sum")
	}
	*dst = recover()
}

//go:noinline
func plainRecover(dst *any) {
	*dst = recover()
}

//go:noinline
func nonSimdCallsSimdRecover(dst *any) {
	simdRecoverNoInline(dst)
}

//go:noinline
func simdOuterCallsSimdRecover(dst *any) {
	v := simd.BroadcastInt32s(1)
	if v.ReduceSum() != int32(v.Len()) {
		panic("unexpected simd sum")
	}
	simdRecoverNoInline(dst)
}

//go:noinline
func simdOuterCallsPlainRecover(dst *any) {
	v := simd.BroadcastInt32s(1)
	if v.ReduceSum() != int32(v.Len()) {
		panic("unexpected simd sum")
	}
	plainRecover(dst)
}

func TestRecoverDirect(t *testing.T) {
	t.Run("inline", func(t *testing.T) {
		var got any
		func() {
			defer simdRecoverInline(&got)
			panic("boom-inline")
		}()
		if got != "boom-inline" {
			t.Fatalf("got %v, want %q", got, "boom-inline")
		}
	})

	t.Run("noinline", func(t *testing.T) {
		var got any
		func() {
			defer simdRecoverNoInline(&got)
			panic("boom-noinline")
		}()
		if got != "boom-noinline" {
			t.Fatalf("got %v, want %q", got, "boom-noinline")
		}
	})

	t.Run("with-arg", func(t *testing.T) {
		var got any
		func() {
			defer simdRecoverWithArg(&got, 3)
			panic("boom-arg")
		}()
		if got != "boom-arg" {
			t.Fatalf("got %v, want %q", got, "boom-arg")
		}
	})

	t.Run("heap-defer-in-loop", func(t *testing.T) {
		var got any
		func() {
			for i := 1; i <= 1; i++ {
				defer simdRecoverWithArg(&got, i)
			}
			panic("boom-loop")
		}()
		if got != "boom-loop" {
			t.Fatalf("got %v, want %q", got, "boom-loop")
		}
	})

	t.Run("no-panic", func(t *testing.T) {
		got := any("sentinel")
		simdRecoverNoInline(&got)
		if got != nil {
			t.Fatalf("got %v, want nil", got)
		}
	})
}

func TestRecoverMustNotRecover(t *testing.T) {
	cases := []struct {
		name string
		run  func(inner *any)
	}{
		{
			name: "closure-calling-simd",
			run: func(inner *any) {
				defer func() {
					simdRecoverNoInline(inner)
				}()
				panic("must-propagate")
			},
		},
		{
			name: "closure-calling-simd-inline",
			run: func(inner *any) {
				defer func() {
					simdRecoverInline(inner)
				}()
				panic("must-propagate")
			},
		},
		{
			name: "non-simd-calling-simd",
			run: func(inner *any) {
				defer nonSimdCallsSimdRecover(inner)
				panic("must-propagate")
			},
		},
		{
			name: "simd-calling-simd",
			run: func(inner *any) {
				defer simdOuterCallsSimdRecover(inner)
				panic("must-propagate")
			},
		},
		{
			name: "simd-calling-plain",
			run: func(inner *any) {
				defer simdOuterCallsPlainRecover(inner)
				panic("must-propagate")
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var outer, inner any
			func() {
				defer func() {
					outer = recover()
				}()
				tc.run(&inner)
			}()
			if inner != nil {
				t.Errorf("inner recover got %v, want nil", inner)
			}
			if outer != "must-propagate" {
				t.Errorf("outer recover got %v, want %q", outer, "must-propagate")
			}
		})
	}
}

type simdRecoverer struct {
	tag int32
}

//go:noinline
func (s simdRecoverer) RecoverVal(dst *any) {
	v := simd.BroadcastInt32s(s.tag)
	if v.ReduceSum() != s.tag*int32(v.Len()) {
		panic("unexpected simd sum")
	}
	*dst = recover()
}

//go:noinline
func (s *simdRecoverer) RecoverPtr(dst *any) {
	v := simd.BroadcastInt32s(s.tag)
	if v.ReduceSum() != s.tag*int32(v.Len()) {
		panic("unexpected simd sum")
	}
	*dst = recover()
}

type embeddedSimdRecoverer struct {
	simdRecoverer
}

type recoverInterface interface {
	RecoverVal(dst *any)
}

func simdReflectMakeFunc(args []reflect.Value) []reflect.Value {
	v := simd.BroadcastInt32s(1)
	if v.ReduceSum() != int32(v.Len()) {
		panic("unexpected simd sum")
	}
	dst := args[0].Interface().(*any)
	*dst = recover()
	return nil
}

func TestRecoverMethods(t *testing.T) {
	r := simdRecoverer{tag: 2}
	emb := embeddedSimdRecoverer{simdRecoverer: r}

	t.Run("value-receiver", func(t *testing.T) {
		var got any
		func() {
			defer r.RecoverVal(&got)
			panic("val")
		}()
		if got != "val" {
			t.Fatalf("got %v, want %q", got, "val")
		}
	})

	t.Run("ptr-to-value-wrapper", func(t *testing.T) {
		var got any
		func() {
			defer (&r).RecoverVal(&got)
			panic("ptr-val")
		}()
		if got != "ptr-val" {
			t.Fatalf("got %v, want %q", got, "ptr-val")
		}
	})

	t.Run("ptr-receiver", func(t *testing.T) {
		var got any
		func() {
			defer (&r).RecoverPtr(&got)
			panic("ptr")
		}()
		if got != "ptr" {
			t.Fatalf("got %v, want %q", got, "ptr")
		}
	})

	t.Run("interface-value", func(t *testing.T) {
		var iface recoverInterface = r
		var got any
		func() {
			defer iface.RecoverVal(&got)
			panic("iface-val")
		}()
		if got != "iface-val" {
			t.Fatalf("got %v, want %q", got, "iface-val")
		}
	})

	t.Run("interface-ptr", func(t *testing.T) {
		var iface recoverInterface = &r
		var got any
		func() {
			defer iface.RecoverVal(&got)
			panic("iface-ptr")
		}()
		if got != "iface-ptr" {
			t.Fatalf("got %v, want %q", got, "iface-ptr")
		}
	})

	t.Run("method-value", func(t *testing.T) {
		mv := r.RecoverVal
		var got any
		func() {
			defer mv(&got)
			panic("mv")
		}()
		if got != "mv" {
			t.Fatalf("got %v, want %q", got, "mv")
		}
	})

	t.Run("ptr-method-value", func(t *testing.T) {
		mv := (&r).RecoverVal
		var got any
		func() {
			defer mv(&got)
			panic("ptr-mv")
		}()
		if got != "ptr-mv" {
			t.Fatalf("got %v, want %q", got, "ptr-mv")
		}
	})

	t.Run("method-expr", func(t *testing.T) {
		me := simdRecoverer.RecoverVal
		var got any
		func() {
			defer me(r, &got)
			panic("me")
		}()
		if got != "me" {
			t.Fatalf("got %v, want %q", got, "me")
		}
	})

	t.Run("embedded-val", func(t *testing.T) {
		var got any
		func() {
			defer emb.RecoverVal(&got)
			panic("emb-val")
		}()
		if got != "emb-val" {
			t.Fatalf("got %v, want %q", got, "emb-val")
		}
	})

	t.Run("embedded-ptr", func(t *testing.T) {
		var got any
		func() {
			defer (&emb).RecoverVal(&got)
			panic("emb-ptr")
		}()
		if got != "emb-ptr" {
			t.Fatalf("got %v, want %q", got, "emb-ptr")
		}
	})

	t.Run("reflect-method-val", func(t *testing.T) {
		f := reflect.ValueOf(r).MethodByName("RecoverVal").Interface().(func(*any))
		var got any
		func() {
			defer f(&got)
			panic("reflect-val")
		}()
		if got != "reflect-val" {
			t.Fatalf("got %v, want %q", got, "reflect-val")
		}
	})

	t.Run("reflect-method-ptr", func(t *testing.T) {
		f := reflect.ValueOf(&r).MethodByName("RecoverPtr").Interface().(func(*any))
		var got any
		func() {
			defer f(&got)
			panic("reflect-ptr")
		}()
		if got != "reflect-ptr" {
			t.Fatalf("got %v, want %q", got, "reflect-ptr")
		}
	})

	t.Run("reflect-makefunc", func(t *testing.T) {
		f := reflect.MakeFunc(reflect.TypeOf((func(*any))(nil)), simdReflectMakeFunc).Interface().(func(*any))
		var got any
		func() {
			defer f(&got)
			panic("makefunc")
		}()
		if got != "makefunc" {
			t.Fatalf("got %v, want %q", got, "makefunc")
		}

		// Nested reflect.MakeFunc must NOT recover.
		var outer, inner any
		func() {
			defer func() { outer = recover() }()
			defer func() { f(&inner) }()
			panic("makefunc-nested")
		}()
		if inner != nil || outer != "makefunc-nested" {
			t.Fatalf("nested makefunc: inner=%v outer=%v, want nil / %q", inner, outer, "makefunc-nested")
		}
	})

	t.Run("method-nested-must-not-recover", func(t *testing.T) {
		var outer, inner any
		func() {
			defer func() { outer = recover() }()
			defer func() { r.RecoverVal(&inner) }()
			panic("method-nested")
		}()
		if inner != nil || outer != "method-nested" {
			t.Fatalf("nested method: inner=%v outer=%v, want nil / %q", inner, outer, "method-nested")
		}
	})
}

//go:noinline
func genSimdRecover[T any](dst *any, _ T) {
	v := simd.BroadcastInt32s(1)
	if v.ReduceSum() != int32(v.Len()) {
		panic("unexpected simd sum")
	}
	*dst = recover()
}

type genSimdRecoverer[T any] struct {
	tag T
}

//go:noinline
func (g genSimdRecoverer[T]) RecoverVal(dst *any) {
	v := simd.BroadcastInt32s(1)
	if v.ReduceSum() != int32(v.Len()) {
		panic("unexpected simd sum")
	}
	_ = g.tag
	*dst = recover()
}

//go:noinline
func (g *genSimdRecoverer[T]) RecoverPtr(dst *any) {
	v := simd.BroadcastInt32s(1)
	if v.ReduceSum() != int32(v.Len()) {
		panic("unexpected simd sum")
	}
	_ = g.tag
	*dst = recover()
}

func TestRecoverGeneric(t *testing.T) {
	t.Run("func-int", func(t *testing.T) {
		var got any
		func() {
			defer genSimdRecover(&got, 42)
			panic("gen-int")
		}()
		if got != "gen-int" {
			t.Fatalf("got %v, want %q", got, "gen-int")
		}
	})

	t.Run("func-string", func(t *testing.T) {
		var got any
		func() {
			defer genSimdRecover(&got, "abc")
			panic("gen-str")
		}()
		if got != "gen-str" {
			t.Fatalf("got %v, want %q", got, "gen-str")
		}
	})

	t.Run("method-val-and-ptr", func(t *testing.T) {
		g := genSimdRecoverer[string]{tag: "x"}
		var got any
		func() {
			defer g.RecoverVal(&got)
			panic("gen-meth-val")
		}()
		if got != "gen-meth-val" {
			t.Fatalf("val: got %v, want %q", got, "gen-meth-val")
		}

		got = nil
		func() {
			defer (&g).RecoverVal(&got)
			panic("gen-meth-ptr-val")
		}()
		if got != "gen-meth-ptr-val" {
			t.Fatalf("ptr-val: got %v, want %q", got, "gen-meth-ptr-val")
		}

		got = nil
		func() {
			defer (&g).RecoverPtr(&got)
			panic("gen-meth-ptr")
		}()
		if got != "gen-meth-ptr" {
			t.Fatalf("ptr: got %v, want %q", got, "gen-meth-ptr")
		}
	})

	t.Run("generic-nested-must-not-recover", func(t *testing.T) {
		var outer, inner any
		func() {
			defer func() { outer = recover() }()
			defer func() { genSimdRecover(&inner, 42) }()
			panic("gen-nested")
		}()
		if inner != nil || outer != "gen-nested" {
			t.Fatalf("nested generic: inner=%v outer=%v, want nil / %q", inner, outer, "gen-nested")
		}
	})
}

var pkgVarSimdRecover = func(dst *any) {
	v := simd.BroadcastInt32s(1)
	if v.ReduceSum() != int32(v.Len()) {
		panic("unexpected simd sum")
	}
	*dst = recover()
}

func TestRecoverClosures(t *testing.T) {
	t.Run("inline-simd-closure", func(t *testing.T) {
		var got any
		func() {
			defer func() {
				v := simd.BroadcastInt32s(1)
				if v.ReduceSum() != int32(v.Len()) {
					panic("unexpected simd sum")
				}
				got = recover()
			}()
			panic("closure")
		}()
		if got != "closure" {
			t.Fatalf("got %v, want %q", got, "closure")
		}
	})

	t.Run("pkg-var-simd-closure", func(t *testing.T) {
		var got any
		func() {
			defer pkgVarSimdRecover(&got)
			panic("pkgvar")
		}()
		if got != "pkgvar" {
			t.Fatalf("got %v, want %q", got, "pkgvar")
		}

		var outer, inner any
		func() {
			defer func() { outer = recover() }()
			defer func() { pkgVarSimdRecover(&inner) }()
			panic("pkgvar-nested")
		}()
		if inner != nil || outer != "pkgvar-nested" {
			t.Fatalf("nested pkgvar: inner=%v outer=%v, want nil / %q", inner, outer, "pkgvar-nested")
		}
	})
}

func yieldOnce(yield func() bool) {
	yield()
}

//go:noinline
func simdRangeRecover(dst *any) {
	v := simd.BroadcastInt32s(1)
	if v.ReduceSum() != int32(v.Len()) {
		panic("unexpected simd sum")
	}
	for range yieldOnce {
		*dst = recover()
	}
}

func TestRecoverRangeFunc(t *testing.T) {
	t.Run("direct", func(t *testing.T) {
		var got any
		func() {
			defer simdRangeRecover(&got)
			panic("rangefunc")
		}()
		if got != "rangefunc" {
			t.Fatalf("got %v, want %q", got, "rangefunc")
		}
	})

	t.Run("nested-must-not-recover", func(t *testing.T) {
		var outer, inner any
		func() {
			defer func() { outer = recover() }()
			defer func() { simdRangeRecover(&inner) }()
			panic("rangefunc-nested")
		}()
		if inner != nil || outer != "rangefunc-nested" {
			t.Fatalf("nested rangefunc: inner=%v outer=%v, want nil / %q", inner, outer, "rangefunc-nested")
		}
	})
}

func simdCallerInline() (callerName string, frames []string) {
	v := simd.BroadcastInt32s(1)
	if v.ReduceSum() != int32(v.Len()) {
		panic("unexpected simd sum")
	}
	pc, _, _, ok := runtime.Caller(1)
	if ok {
		callerName = runtime.FuncForPC(pc).Name()
	}
	var pcs [16]uintptr
	n := runtime.Callers(1, pcs[:])
	it := runtime.CallersFrames(pcs[:n])
	for {
		f, more := it.Next()
		frames = append(frames, f.Function)
		if !more {
			break
		}
	}
	return callerName, frames
}

//go:noinline
func simdCallerNoInline() (callerName string, frames []string) {
	v := simd.BroadcastInt32s(1)
	if v.ReduceSum() != int32(v.Len()) {
		panic("unexpected simd sum")
	}
	pc, _, _, ok := runtime.Caller(1)
	if ok {
		callerName = runtime.FuncForPC(pc).Name()
	}
	var pcs [16]uintptr
	n := runtime.Callers(1, pcs[:])
	it := runtime.CallersFrames(pcs[:n])
	for {
		f, more := it.Next()
		frames = append(frames, f.Function)
		if !more {
			break
		}
	}
	return callerName, frames
}

//go:noinline
func simdStackCapture() string {
	v := simd.BroadcastInt32s(1)
	if v.ReduceSum() != int32(v.Len()) {
		panic("unexpected simd sum")
	}
	buf := make([]byte, 8192)
	n := runtime.Stack(buf, false)
	return string(buf[:n])
}

//go:noinline
func invokeSimdCallerInline() (string, []string) {
	return simdCallerInline()
}

//go:noinline
func invokeSimdCallerNoInline() (string, []string) {
	return simdCallerNoInline()
}

func TestSimdCallerAndStack(t *testing.T) {
	for _, tc := range []struct {
		name       string
		fn         func() (string, []string)
		wantCaller string
		selfSubstr string
	}{
		{"inline", invokeSimdCallerInline, "simd_test.invokeSimdCallerInline", "simdCallerInline"},
		{"noinline", invokeSimdCallerNoInline, "simd_test.invokeSimdCallerNoInline", "simdCallerNoInline"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			caller, frames := tc.fn()
			if caller != tc.wantCaller {
				t.Errorf("runtime.Caller(1) = %q, want %q\nframes: %v", caller, tc.wantCaller, frames)
			}
			selfCount := 0
			for _, f := range frames {
				if strings.Contains(f, tc.selfSubstr) {
					selfCount++
				}
			}
			if selfCount != 1 {
				t.Errorf("expected exactly 1 frame matching %q, got %d in %v", tc.selfSubstr, selfCount, frames)
			}
		})
	}

	t.Run("runtime-stack-no-duplicate-dispatcher", func(t *testing.T) {
		stack := simdStackCapture()
		if got := strings.Count(stack, "simdStackCapture"); got != 1 {
			t.Errorf("expected simdStackCapture once in runtime.Stack, got %d:\n%s", got, stack)
		}
	})
}
