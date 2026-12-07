// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build goexperiment.simdstable

package testdata_test

import (
	"runtime"
	"simd"
	"simd/testdata/pkg"
	"strings"
	"testing"
)

func TestCrossPackageRecover(t *testing.T) {
	t.Run("inline", func(t *testing.T) {
		var got any
		func() {
			defer pkg.RecoverInline(&got)
			panic("xpkg-inline")
		}()
		if got != "xpkg-inline" {
			t.Fatalf("got %v, want %q", got, "xpkg-inline")
		}
	})

	t.Run("noinline", func(t *testing.T) {
		var got any
		func() {
			defer pkg.RecoverNoInline(&got)
			panic("xpkg-noinline")
		}()
		if got != "xpkg-noinline" {
			t.Fatalf("got %v, want %q", got, "xpkg-noinline")
		}
	})

	t.Run("methods", func(t *testing.T) {
		r := pkg.Recoverer{Tag: 4}
		var got any
		func() {
			defer r.RecoverVal(&got)
			panic("xpkg-val")
		}()
		if got != "xpkg-val" {
			t.Fatalf("val: got %v, want %q", got, "xpkg-val")
		}

		got = nil
		func() {
			defer (&r).RecoverVal(&got)
			panic("xpkg-ptr-val")
		}()
		if got != "xpkg-ptr-val" {
			t.Fatalf("ptr-val: got %v, want %q", got, "xpkg-ptr-val")
		}

		got = nil
		func() {
			defer (&r).RecoverPtr(&got)
			panic("xpkg-ptr")
		}()
		if got != "xpkg-ptr" {
			t.Fatalf("ptr: got %v, want %q", got, "xpkg-ptr")
		}
	})

	t.Run("generic-func", func(t *testing.T) {
		var got any
		func() {
			defer pkg.GenRecover(&got, 123)
			panic("xpkg-gen")
		}()
		if got != "xpkg-gen" {
			t.Fatalf("got %v, want %q", got, "xpkg-gen")
		}
	})

	t.Run("generic-method", func(t *testing.T) {
		g := pkg.GenRecoverer[int]{Tag: 7}
		var got any
		func() {
			defer g.RecoverVal(&got)
			panic("xpkg-gen-meth")
		}()
		if got != "xpkg-gen-meth" {
			t.Fatalf("got %v, want %q", got, "xpkg-gen-meth")
		}
	})

	t.Run("nested-must-not-recover", func(t *testing.T) {
		var outer, inner any
		func() {
			defer func() { outer = recover() }()
			defer func() { pkg.RecoverNoInline(&inner) }()
			panic("xpkg-nested")
		}()
		if inner != nil || outer != "xpkg-nested" {
			t.Fatalf("nested: inner=%v outer=%v, want nil / %q", inner, outer, "xpkg-nested")
		}
	})
}

//go:noinline
func callCrossPkgCallerInline() string {
	return pkg.CallerNameInline()
}

//go:noinline
func callCrossPkgCallerNoInline() string {
	return pkg.CallerNameNoInline()
}

func TestCrossPackageCaller(t *testing.T) {
	if got := callCrossPkgCallerInline(); !strings.HasSuffix(got, ".callCrossPkgCallerInline") {
		t.Errorf("CallerNameInline: got %q, want suffix .callCrossPkgCallerInline", got)
	}
	if got := callCrossPkgCallerNoInline(); !strings.HasSuffix(got, ".callCrossPkgCallerNoInline") {
		t.Errorf("CallerNameNoInline: got %q, want suffix .callCrossPkgCallerNoInline", got)
	}
}

//go:noinline
func simdTestHelper(t *testing.T) {
	t.Helper()
	v := simd.BroadcastInt32s(1)
	if v.ReduceSum() != int32(v.Len()) {
		t.Fatalf("unexpected simd sum")
	}
	t.Log("SIMD_HELPER_LOG")
}

func TestSimdHelperLog(t *testing.T) {
	_, _, line, ok := runtime.Caller(0)
	if !ok {
		t.Fatal("runtime.Caller(0) failed")
	}
	t.Logf("EXPECTED_CALLER_LINE=%d", line+5)
	simdTestHelper(t)
}
