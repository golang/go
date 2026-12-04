// Copyright 2009 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build cgo

package reflect_test

import (
	. "reflect"
	"runtime/cgo"
	"testing"
	"unsafe"
)

type nih struct {
	_ cgo.Incomplete
	x int
}

var global_nih = nih{x: 7}

func TestNotInHeapDeref(t *testing.T) {
	// See issue 48399.
	v := ValueOf((*nih)(nil))
	v.Elem()
	shouldPanic("reflect: call of reflect.Value.Field on zero Value", func() { v.Elem().Field(0) })

	v = ValueOf(&global_nih)
	if got := v.Elem().Field(1).Int(); got != 7 {
		t.Fatalf("got %d, want 7", got)
	}

	v = ValueOf((*nih)(unsafe.Pointer(new(int))))
	shouldPanic("reflect: reflect.Value.Elem on an invalid notinheap pointer", func() { v.Elem() })
	shouldPanic("reflect: reflect.Value.Pointer on an invalid notinheap pointer", func() { v.Pointer() })
	shouldPanic("reflect: reflect.Value.UnsafePointer on an invalid notinheap pointer", func() { v.UnsafePointer() })
}

func (p *nih) Get() int { return p.x }

// nihOuter has fields of not-in-heap type,
// so it is itself a not-in-heap type.
type nihOuter struct {
	N   nih
	Arr [2]nih
}

var global_nihOuter = nihOuter{N: nih{x: 10}, Arr: [2]nih{{x: 11}, {x: 12}}}

// checkNotInHeapPtr checks that v, a Value of type *nih built by reflect,
// behaves like ValueOf(want).
//
// A pointer to a not-in-heap type is not direct-iface, so a Value holding
// one must refer to memory holding the pointer (flagIndir), not hold the
// pointer itself in its pointer word. The mistake this defends against is
// building such a Value as if the type were direct-iface; every way of
// dereferencing the Value then misreads the pointee's first word as the
// pointer.
func checkNotInHeapPtr(t *testing.T, name string, v Value, want *nih) {
	t.Helper()
	// Exercise several ways of dereferencing a Value holding a *nih.
	if got := v.Interface().(*nih); got != want {
		t.Errorf("%s: Interface() = %p, want %p", name, got, want)
	}
	if got := v.Pointer(); got != uintptr(unsafe.Pointer(want)) {
		t.Errorf("%s: Pointer() = %#x, want %p", name, got, want)
	}
	if got := v.Elem().Field(1).Int(); got != int64(want.x) {
		t.Errorf("%s: Elem().Field(1).Int() = %d, want %d", name, got, want.x)
	}
	if got := v.MethodByName("Get").Call(nil)[0].Int(); got != int64(want.x) {
		t.Errorf("%s: Get() = %d, want %d", name, got, want.x)
	}
	var q *nih
	ValueOf(&q).Elem().Set(v)
	if q != want {
		t.Errorf("%s: Set stored %p, want %p", name, q, want)
	}
}

func TestNotInHeapPointerValue(t *testing.T) {
	// Exercise each way reflect makes a Value holding a *nih from an
	// address, and check each with checkNotInHeapPtr. Making and
	// dereferencing such a Value are separate code paths that must agree
	// on where the pointer is stored, so check every pairing.
	outer := ValueOf(&global_nihOuter).Elem()
	for _, tt := range []struct {
		name string
		v    Value
		want *nih
	}{
		{"Elem().Addr()", ValueOf(&global_nih).Elem().Addr(), &global_nih},
		{"Field(0).Addr()", outer.Field(0).Addr(), &global_nihOuter.N},
		{"Index(1).Addr()", outer.Field(1).Index(1).Addr(), &global_nihOuter.Arr[1]},
		{"NewAt", NewAt(TypeFor[*nih]().Elem(), unsafe.Pointer(&global_nih)), &global_nih},
	} {
		checkNotInHeapPtr(t, tt.name, tt.v, tt.want)
	}

	// So does converting a []nih to a *[2]nih.
	arr := &global_nihOuter.Arr
	v := ValueOf(arr[:]).Convert(TypeFor[*[2]nih]())
	if got := v.Interface().(*[2]nih); got != arr || v.Pointer() != uintptr(unsafe.Pointer(arr)) {
		t.Errorf("Convert to *[2]nih: Interface() = %p, Pointer() = %#x, want %p", got, v.Pointer(), arr)
	}

	if v := NewAt(TypeFor[*nih]().Elem(), nil); !v.IsNil() {
		t.Errorf("NewAt(nih, nil).IsNil() = false, want true")
	}
}
