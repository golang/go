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

//go:noinline
func reflectAdd(x, y simd.Int32s) simd.Int32s { return x.Add(y) }

// TestReflectCall checks that a reflect call passing SIMD values either works
// or panics. It panics when the simd types are implemented with hardware
// vectors on a platform that passes them in registers, and works otherwise.
//
// TestSIMDCall in package reflect checks each reflect API that makes calls,
// using simd/archsimd types. This test is here instead because it depends on
// the GODEBUG=simd setting, which "go test simd -run-godebugs" varies: in
// emulated mode, the simd types are ordinary structs, so calls work.
//
// TODO(go.dev/issue/83549): Once reflect supports calls that pass SIMD values,
// check that the call works in all configurations.
func TestReflectCall(t *testing.T) {
	wantPanic := !simd.Emulated() && (runtime.GOARCH == "amd64" || runtime.GOARCH == "arm64")

	xs := make([]int32, simd.VectorBits()/32)
	ys := make([]int32, len(xs))
	for i := range xs {
		xs[i] = int32(i + 1)
		ys[i] = int32(10 * (i + 1))
	}
	x, y := simd.LoadInt32s(xs), simd.LoadInt32s(ys)

	defer func() {
		r := recover()
		if !wantPanic {
			if r != nil {
				t.Fatalf("unexpected panic: %v", r)
			}
			return
		}
		if s, ok := r.(string); !ok || !strings.Contains(s, "SIMD") {
			t.Fatalf("got panic %v, want SIMD panic", r)
		}
	}()
	got := reflect.ValueOf(reflectAdd).Call([]reflect.Value{reflect.ValueOf(x), reflect.ValueOf(y)})[0].Interface()
	if want := reflectAdd(x, y); got != want {
		t.Errorf("got %v, want %v", got, want)
	}
}
