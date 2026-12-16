// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package abi_test

import (
	"internal/abi"
	"internal/runtime/sys"
	"reflect"
	"testing"
)

// fromReflect returns the type descriptor of t, which may have been made
// by package reflect.
func fromReflect(t reflect.Type) *abi.Type {
	return abi.TypeOf(reflect.Zero(reflect.PointerTo(t)).Interface()).Elem()
}

// Defined types of every kind whose descriptor has kind-specific data
// before the UncommonType, plus one that has none (uInt). Each has one
// exported and one unexported method, except where the kind can't.
type (
	uInt       int
	uArray     [2]int
	uChan      chan int
	uFunc      func(int) int
	uInterface interface{ M() }
	uMap       map[int]int
	uPointer   *int
	uSlice     []int
	uStruct    struct{ X int }
)

func (uInt) M()    {}
func (uInt) m()    {}
func (uArray) M()  {}
func (uArray) m()  {}
func (uChan) M()   {}
func (uChan) m()   {}
func (uFunc) M()   {}
func (uFunc) m()   {}
func (uMap) M()    {}
func (uMap) m()    {}
func (uSlice) M()  {}
func (uSlice) m()  {}
func (uStruct) M() {}
func (uStruct) m() {}

type stringer interface{ String() string }

// TestUncommon checks that Type.Uncommon finds the UncommonType in
// descriptors of every kind, by comparing the method counts it finds
// there with the ones known from the declarations above. An UncommonType
// at the wrong offset would be some other part of the descriptor.
func TestUncommon(t *testing.T) {
	for _, tt := range []struct {
		name           string
		typ            *abi.Type
		mcount, xcount uint16
	}{
		{"uInt", abi.TypeFor[uInt](), 2, 1},
		{"uArray", abi.TypeFor[uArray](), 2, 1},
		{"uChan", abi.TypeFor[uChan](), 2, 1},
		{"uFunc", abi.TypeFor[uFunc](), 2, 1},
		{"uInterface", abi.TypeFor[uInterface](), 0, 0}, // an interface's methods are elsewhere
		{"uMap", abi.TypeFor[uMap](), 2, 1},
		{"uPointer", abi.TypeFor[uPointer](), 0, 0}, // a defined pointer type can't have methods
		{"*uStruct", abi.TypeFor[*uStruct](), 2, 1},
		{"uSlice", abi.TypeFor[uSlice](), 2, 1},
		{"uStruct", abi.TypeFor[uStruct](), 2, 1},
		{"StructOf(stringer)", fromReflect(reflect.StructOf([]reflect.StructField{
			{Name: "Stringer", Type: reflect.TypeFor[stringer](), Anonymous: true},
		})), 1, 1},
		{"StructOf(stringer, nih)", fromReflect(reflect.StructOf([]reflect.StructField{
			{Name: "Stringer", Type: reflect.TypeFor[stringer](), Anonymous: true},
			{Name: "N", Type: reflect.TypeFor[*nih]().Elem()},
		})), 1, 1},
		{"ArrayOf(5, nih)", fromReflect(reflect.ArrayOf(5, reflect.TypeFor[*nih]().Elem())), 0, 0},
	} {
		u := tt.typ.Uncommon()
		if u == nil {
			t.Errorf("%s: Uncommon() = nil", tt.name)
			continue
		}
		if u.Mcount != tt.mcount || u.Xcount != tt.xcount {
			t.Errorf("%s: Mcount, Xcount = %d, %d, want %d, %d", tt.name, u.Mcount, u.Xcount, tt.mcount, tt.xcount)
		}
	}

	// Types without an UncommonType.
	for _, tt := range []struct {
		name string
		typ  *abi.Type
	}{
		{"[]int", abi.TypeFor[[]int]()},
		{"*int", abi.TypeFor[*int]()},
		{"struct{ X int }", abi.TypeFor[struct{ X int }]()},
		{"func()", abi.TypeFor[func()]()},
	} {
		if u := tt.typ.Uncommon(); u != nil {
			t.Errorf("%s: Uncommon() = %p, want nil", tt.name, u)
		}
	}
}

type nih struct {
	_ sys.NotInHeap
	x int
}

type definedNIH [1]nih

// nihFields has fields of unnamed not-in-heap types, which have an
// UncommonType only to mark them not-in-heap.
type nihFields struct {
	Array       [3]nih
	Struct      struct{ N nih }
	Empty       [0]nih
	ArrayStruct [2]struct{ A [1]nih }
}

// TestNotInHeap checks NotInHeap on type descriptors made by the compiler.
func TestNotInHeap(t *testing.T) {
	fields := abi.TypeFor[*nihFields]().Elem()
	field := func(i int) *abi.Type { return fields.StructType().Fields[i].Typ }
	nihType := reflect.TypeFor[*nih]().Elem()
	for _, tt := range []struct {
		name string
		typ  *abi.Type
		want bool
	}{
		{"sys.NotInHeap", abi.TypeFor[*sys.NotInHeap]().Elem(), true},
		{"nih", abi.TypeFor[*nih]().Elem(), true},
		{"definedNIH", abi.TypeFor[*definedNIH]().Elem(), true},
		{"nihFields", fields, true},
		{"[3]nih", field(0), true},
		{"struct{ N nih }", field(1), true},
		{"[0]nih", field(2), true},
		{"[2]struct{ A [1]nih }", field(3), true},

		{"*nih", abi.TypeFor[*nih](), false},
		{"[]nih", abi.TypeFor[[]nih](), false},
		{"[2]*nih", abi.TypeFor[[2]*nih](), false},
		{"map[int]*nih", abi.TypeFor[map[int]*nih](), false},
		{"uInt", abi.TypeFor[uInt](), false},
		{"int", abi.TypeFor[int](), false},
		{"struct{ X int }", abi.TypeFor[struct{ X int }](), false},

		// Types made by package reflect.
		{"ArrayOf(5, nih)", fromReflect(reflect.ArrayOf(5, nihType)), true},
		{"ArrayOf(0, nih)", fromReflect(reflect.ArrayOf(0, nihType)), true},
		{"StructOf(nih)", fromReflect(reflect.StructOf([]reflect.StructField{{Name: "N", Type: nihType}})), true},
		{"StructOf(ArrayOf(5, nih))", fromReflect(reflect.StructOf([]reflect.StructField{{Name: "A", Type: reflect.ArrayOf(5, nihType)}})), true},
		{"StructOf(stringer, nih)", fromReflect(reflect.StructOf([]reflect.StructField{
			{Name: "Stringer", Type: reflect.TypeFor[stringer](), Anonymous: true},
			{Name: "N", Type: nihType},
		})), true},
		{"ArrayOf(5, *nih)", fromReflect(reflect.ArrayOf(5, reflect.TypeFor[*nih]())), false},
	} {
		if got := tt.typ.NotInHeap(); got != tt.want {
			t.Errorf("%s: NotInHeap() = %v, want %v", tt.name, got, tt.want)
		}
	}
}
