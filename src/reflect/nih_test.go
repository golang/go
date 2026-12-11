// Copyright 2009 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build cgo

package reflect_test

import (
	"internal/runtime/sys"
	. "reflect"
	"runtime/cgo"
	"slices"
	"sort"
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
	shouldPanic("reflect: call of reflect.Value.Field with zero Value", func() { v.Elem().Field(0) })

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

// nihSys is a not-in-heap type that uses the runtime's marker directly.
type nihSys struct {
	_ sys.NotInHeap
	x int
}

// nihFields has fields of unnamed not-in-heap types. Tests take these
// types from here, which makes the compiler emit their descriptors
// without those of their pointer and slice types. To keep it that way,
// nothing else should mention these types.
type nihFields struct {
	Array  [3]nihSys
	Struct struct {
		N nihSys
		Y int
	}
}

// nihTypes returns not-in-heap types whose pointer and slice types are not
// linked into the binary, so that PointerTo and SliceOf must synthesize
// them: an unnamed array and struct type made by the compiler, which
// links in the pointer type only of a defined type, and an array and
// struct type made at run time by ArrayOf and StructOf.
func nihTypes() []Type {
	fields := TypeFor[*nihFields]().Elem()
	elem := TypeFor[*nihSys]().Elem()
	return []Type{
		fields.Field(0).Type,
		fields.Field(1).Type,
		ArrayOf(5, elem),
		StructOf([]StructField{{Name: "N", Type: elem}}),
	}
}

// TestNotInHeapPointerAndSliceTypes checks that the pointer and slice
// types of not-in-heap types that reflect synthesizes are laid out like
// the ones the compiler makes.
func TestNotInHeapPointerAndSliceTypes(t *testing.T) {
	links := TypeLinks()
	for _, typ := range nihTypes() {
		for _, tt := range []struct {
			compiler, reflect Type
		}{
			{TypeFor[*nih](), PointerTo(typ)},
			{TypeFor[[]nih](), SliceOf(typ)},
		} {
			// This test relies on reflect building the type at run time,
			// rather than getting a compiler-built type.
			if slices.Contains(links, tt.reflect.String()) {
				t.Errorf("test bug: %v is linked into the test binary", tt.reflect)
			}
			if got, want := LayoutOf(tt.reflect), LayoutOf(tt.compiler); got != want {
				t.Errorf("LayoutOf(%v) = %+v, want %+v, as for %v", tt.reflect, got, want, tt.compiler)
			}
		}

		// New decides whether it may allocate a type from its pointer type.
		shouldPanic("reflect: New of type that may not be allocated in heap (possibly undefined cgo C type)", func() { New(typ) })
	}
}

// mustPanicNotAllocatable checks that f panics with exactly the message
// reflect uses to refuse an allocation of a not-in-heap type,
// in which what describes the operation.
func mustPanicNotAllocatable(t *testing.T, what string, f func()) {
	t.Helper()
	want := "reflect: " + what + " that may not be allocated in heap (possibly undefined cgo C type)"
	defer func() {
		t.Helper()
		switch r := recover(); r {
		case nil:
			t.Errorf("%s: did not panic", what)
		case want:
		default:
			t.Errorf("%s: panicked with %q, want %q", what, r, want)
		}
	}()
	f()
}

// global_nihMem is memory outside the heap for tests
// to treat as a value of a not-in-heap type.
var global_nihMem [64]uint64

// TestNotInHeapAlloc checks that not-in-heap types can't be heap
// allocated through any of the ways reflect allocates.
func TestNotInHeapAlloc(t *testing.T) {
	addr := unsafe.Pointer(&global_nihMem)
	for _, typ := range append(nihTypes(), TypeFor[*nih]().Elem()) {
		st := SliceOf(typ)
		existing := SliceAt(typ, addr, 1)
		empty := New(st).Elem()
		for _, tt := range []struct {
			what string
			f    func()
		}{
			{"New of type", func() { New(typ) }},
			{"MakeSlice of slice of type", func() { MakeSlice(st, 0, 1) }},
			{"Grow of slice of type", func() { empty.Grow(1) }},
			{"Grow of slice of type", func() { Append(existing, existing.Index(0)) }},
			{"Grow of slice of type", func() { AppendSlice(empty, existing) }},
			{"ChanOf of type", func() { ChanOf(BothDir, typ) }},
			{"MapOf with key type", func() { MapOf(typ, TypeFor[int]()) }},
			{"MapOf with element type", func() { MapOf(TypeFor[int](), typ) }},
		} {
			mustPanicNotAllocatable(t, tt.what, tt.f)
		}

		// A slice with no capacity has no backing array to allocate.
		if s := MakeSlice(st, 0, 0); s.Len() != 0 || s.Cap() != 0 {
			t.Errorf("MakeSlice(%v, 0, 0) has len %d, cap %d", st, s.Len(), s.Cap())
		}
	}

	// Pointers to not-in-heap types are ordinary values.
	New(TypeFor[*nih]())
	MakeSlice(TypeFor[[]*nih](), 1, 1)
	MakeMap(MapOf(TypeFor[int](), TypeFor[*nih]()))
}

// nihVariadic returns the length of its variadic parameter.
func nihVariadic(ns ...nih) int {
	return len(ns)
}

// TestNotInHeapCallVariadic checks calls of a function whose variadic
// parameter has a not-in-heap element type. Passing arguments for it
// would allocate a slice of them, but passing none, or an existing
// slice, allocates nothing.
func TestNotInHeapCallVariadic(t *testing.T) {
	f := ValueOf(nihVariadic)
	if got := f.Call(nil)[0].Int(); got != 0 {
		t.Errorf("Call with no variadic arguments returned %d, want 0", got)
	}
	if got := f.CallSlice([]Value{ValueOf(global_nihOuter.Arr[:])})[0].Int(); got != 2 {
		t.Errorf("CallSlice with a slice of 2 returned %d, want 2", got)
	}
	mustPanicNotAllocatable(t, "MakeSlice of slice of type", func() { f.Call([]Value{ValueOf(&global_nih).Elem()}) })
}

// nihPtrs holds a pointer to not-in-heap memory next to a GC pointer.
type nihPtrs struct {
	p *nih
	q *int
}

// nihFunc has parameters and results that refer to not-in-heap memory
// mixed with ones that hold GC pointers.
type nihFunc func(p *nih, s []nih, q *int, t []int, o nihPtrs) (*nih, []nih, *int, nihPtrs)

// nihFuncScalars is nihFunc with each word that refers to not-in-heap
// memory replaced by a uintptr, which is how it must be passed.
type nihFuncScalars func(p uintptr, s struct{ p, len, cap uintptr }, q *int, t []int, o struct {
	p uintptr
	q *int
}) (uintptr, struct{ p, len, cap uintptr }, *int, struct {
	p uintptr
	q *int
})

// TestNotInHeapFuncLayout checks that reflect passes words that refer
// to not-in-heap memory as integers, not as GC pointers, in registers
// and on the stack.
func TestNotInHeapFuncLayout(t *testing.T) {
	type layout struct {
		size, argSize, retOffset   uintptr
		stack, gc, inRegs, outRegs []byte
	}
	layoutOf := func(typ, rcvr Type) layout {
		ft, argSize, retOffset, stack, gc, inRegs, outRegs, _ := FuncLayout(typ, rcvr)
		return layout{ft.Size(), argSize, retOffset, stack, gc, inRegs, outRegs}
	}
	check := func(t *testing.T) {
		// A method's receiver is passed as it is stored in an interface.
		// For a *nih that is a pointer to the *nih, which is a GC pointer
		// like any other, so compare it with a *int receiver.
		for _, rcvr := range []Type{nil, TypeFor[*nih]()} {
			wantRcvr := rcvr
			if rcvr != nil {
				wantRcvr = TypeFor[*int]()
			}
			got := layoutOf(TypeFor[nihFunc](), rcvr)
			want := layoutOf(TypeFor[nihFuncScalars](), wantRcvr)
			if !DeepEqual(got, want) {
				t.Errorf("receiver %v: layout = %+v, want %+v", rcvr, got, want)
			}
		}
	}
	// With the platform's own register assignment, which leaves
	// some of the values on the stack once the registers run out.
	t.Run("Default", check)
	// With everything on the stack.
	t.Run("Stack", func(t *testing.T) {
		defer SetArgRegs(SetArgRegs(0, 0, 0))
		check(t)
	})
}

// TestNotInHeapCopy checks that reflect refuses to copy a value of a
// not-in-heap type into memory of its own, and still operates on such
// values where they are.
func TestNotInHeapCopy(t *testing.T) {
	const conv = "conversion to interface of value of type"
	f := func() {}
	v := ValueOf(&global_nih).Elem()
	typ := v.Type()
	if v.CanInterface() || v.CanConvert(typ) {
		t.Errorf("CanInterface() = %v, CanConvert() = %v, want false, false", v.CanInterface(), v.CanConvert(typ))
	}
	var i any
	for _, tt := range []struct {
		what string
		f    func()
	}{
		{conv, func() { v.Interface() }},
		{conv, func() { TypeAssert[any](v) }},
		{conv, func() { ValueOf(&i).Elem().Set(v) }},
		{"Convert of value of type", func() { v.Convert(typ) }},
		// A function with such a parameter or result cannot be
		// written in Go, so take one from another function.
		{"function with parameter of type", func() {
			NewAt(FuncOf([]Type{typ}, nil, false), unsafe.Pointer(&f)).Elem().Call([]Value{v})
		}},
		{"function with result of type", func() {
			MakeFunc(FuncOf(nil, []Type{typ}, false), func([]Value) []Value { return nil })
		}},
	} {
		mustPanicNotAllocatable(t, tt.what, tt.f)
	}

	// The value can still be used where it is, and a zero value, which is
	// not addressable, can still be made and copied in place.
	v.Set(v)
	if z := Zero(typ); !z.IsZero() || z.CanAddr() {
		t.Errorf("Zero: IsZero() = %v, CanAddr() = %v, want true, false", z.IsZero(), z.CanAddr())
	}
	if !v.Equal(v) || v.IsZero() {
		t.Errorf("Equal(itself) = %v, IsZero() = %v, want true, false", v.Equal(v), v.IsZero())
	}
	if !DeepEqual(v.Addr().Interface(), v.Addr().Interface()) {
		t.Errorf("DeepEqual of pointers to the value = false")
	}

	// A slice cannot be converted to an array of a not-in-heap type,
	// which would copy the elements, but can be converted to a pointer
	// to one.
	s := ValueOf(global_nihOuter.Arr[:])
	arrayType := TypeFor[*[2]nih]().Elem()
	mustPanicNotAllocatable(t, "Convert to type", func() { s.Convert(arrayType) })
	if !s.CanConvert(PointerTo(arrayType)) {
		t.Errorf("CanConvert([]nih to *[2]nih) = false, want true")
	}

	// Elements are set, zeroed, copied and swapped in place. Swapper,
	// and sort.Slice, which uses its own copy of it, swap an element
	// larger than a word through a temporary, but swapping is still an
	// operation in place, like *p, *q = *q, *p.
	outers := global_nihOuters[:]
	for i, x := range []int{2, 0, 1} {
		outers[i].N.x = x
	}
	ov := ValueOf(outers)
	for _, step := range []struct {
		name string
		f    func()
		want [3]int
	}{
		{"Copy", func() { Copy(ov.Slice(1, 2), ov.Slice(0, 1)) }, [3]int{2, 2, 1}},
		{"SetZero", func() { ov.Index(1).SetZero() }, [3]int{2, 0, 1}},
		{"Swapper", func() { Swapper(outers)(0, 1) }, [3]int{0, 2, 1}},
		{"sort.Slice", func() { sort.Slice(outers, func(i, j int) bool { return outers[i].N.x < outers[j].N.x }) }, [3]int{0, 1, 2}},
	} {
		step.f()
		if got := [3]int{outers[0].N.x, outers[1].N.x, outers[2].N.x}; got != step.want {
			t.Errorf("after %s: elements have x = %v, want %v", step.name, got, step.want)
		}
	}
}

// global_nihOuters is modified in place by TestNotInHeapCopy.
var global_nihOuters [3]nihOuter
