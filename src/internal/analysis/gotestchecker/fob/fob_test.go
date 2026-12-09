// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package fob

import (
	"bytes"
	"math"
	"reflect"
	"strings"
	"testing"
	"time"
)

// Types for TestRoundTrip.
type (
	testBasics struct {
		B   bool
		I   int
		I8  int8
		I16 int16
		I32 int32
		I64 int64
		U   uint
		U8  uint8
		U16 uint16
		U32 uint32
		U64 uint64
		UP  uintptr
		F32 float32
		F64 float64
		C64 complex64
		C   complex128
		S   string
	}

	testKey struct {
		Name string
		N    [2]int
	}

	testNamedBytes []myByte
	myByte         byte

	testComposite struct {
		Basics    testBasics
		Ptr       *testBasics
		PtrZero   *int // non-nil pointer to zero
		Slice     []string
		Bytes     []byte
		NamedB    testNamedBytes
		Array     [3]int16
		Map       map[string]int
		StructKey map[testKey][]*int
		Nested    map[int]map[string]bool
		List      *testList
		hidden    chan int // ignored
	}

	// A testList is a recursive type.
	testList struct {
		Value int
		Next  *testList
	}
)

func TestRoundTrip(t *testing.T) {
	zero := 0
	seven := 7
	values := []any{
		testBasics{},
		testBasics{
			B: true, I: -1, I8: -128, I16: 300, I32: math.MinInt32, I64: math.MaxInt64,
			U: 1, U8: 255, U16: 65535, U32: math.MaxUint32, U64: math.MaxUint64, UP: 42,
			F32: 1.5, F64: math.Inf(-1), C64: complex(1, -2), C: complex(math.Pi, 0),
			S: "hello, 世界",
		},
		testBasics{F64: math.Copysign(0, -1)}, // -0 is not zero
		testComposite{
			Basics:    testBasics{I: 1},
			Ptr:       &testBasics{S: "x"},
			PtrZero:   &zero,
			Slice:     []string{"a", "", "c"},
			Bytes:     []byte{0, 1, 255},
			NamedB:    testNamedBytes{1, 2},
			Array:     [3]int16{1, 0, -1},
			Map:       map[string]int{"one": 1, "two": 2, "zero": 0},
			StructKey: map[testKey][]*int{{"a", [2]int{1, 2}}: {&seven, nil}, {}: nil},
			Nested:    map[int]map[string]bool{1: {"t": true}, 2: nil},
			List:      &testList{1, &testList{2, &testList{3, nil}}},
		},
	}

	for _, v := range values {
		fr, err := New(reflect.TypeOf(v))
		if err != nil {
			t.Fatalf("New(%T): %v", v, err)
		}
		data := fr.Append(nil, v)
		got := reflect.New(fr.t)
		fr.Decode(data, got.Interface())
		if !reflect.DeepEqual(got.Elem().Interface(), v) {
			t.Errorf("round trip of %T:\n got %#v\nwant %#v", v, got.Elem().Interface(), v)
		}
		// Re-encoding the decoded value yields the same bytes.
		if data2 := fr.Append(nil, got.Elem().Interface()); !bytes.Equal(data, data2) {
			t.Errorf("re-encoding of %T differs:\n%x\n%x", v, data, data2)
		}
	}
}

// TestEmptyElements checks the decoding of long sequences of
// non-zero-sized elements whose encodings are empty.
func TestEmptyElements(t *testing.T) {
	type T struct {
		X struct{}
		y int // non-zero size, but not encoded
	}
	fr, err := New(reflect.TypeFor[[]T]())
	if err != nil {
		t.Fatal(err)
	}
	v := make([]T, 1000)
	data := fr.Append(nil, v)
	if len(data) != 2 { // uvarint(1000)
		t.Errorf("encoding is %d bytes, want 2", len(data))
	}
	var got []T
	fr.Decode(data, &got)
	if len(got) != len(v) {
		t.Errorf("decoded %d elements, want %d", len(got), len(v))
	}
}

// TestNothings checks that huge arrays and slices of elements of
// zero size are encoded (as nothing) without iterating over them, and
// that a huge array does not cause a huge allocation by New.
func TestNothings(t *testing.T) {
	type T struct {
		A [1 << 30]struct{}
		B [1 << 30][0]int
		C struct{ X, Y struct{} } // zero size, though two fields
		D []struct{}
		E map[struct{}]int
		F [1 << 20]byte
		N int
	}
	fr, err := New(reflect.TypeFor[T]())
	if err != nil {
		t.Fatal(err)
	}
	if fr.fields[5].codec.zeroLen != 1<<20 {
		t.Errorf("zeroLen of [1<<20]byte = %d", fr.fields[5].codec.zeroLen)
	}

	v := &T{
		D: make([]struct{}, 1<<30),
		E: map[struct{}]int{{}: 2},
		N: 1,
	}
	v.F[1] = 1
	data := fr.Append(nil, *v)
	// bitmap: bits 3-6 for D, E, F, N (A, B, C encode as nothing, and are zero)
	if data[0] != 0b01111000 {
		t.Errorf("bitmap = %08b", data[0])
	}
	got := new(T)
	fr.Decode(data, got)
	if len(got.D) != len(v.D) || got.E[struct{}{}] != 2 || got.F != v.F || got.N != 1 {
		t.Errorf("round trip: got D=%d E=%v F[1]=%d N=%d", len(got.D), got.E, got.F[1], got.N)
	}

}

// TestCanonical checks that values that decode identically are
// encoded identically.
func TestCanonical(t *testing.T) {
	type T struct {
		S  []int
		M  map[string]int
		P  struct{ X []int }
		SS [][]int          // element: zero-length slice (not omitted)
		MM []map[string]int // element: zero-length map (not omitted)
	}
	fr, err := New(reflect.TypeFor[T]())
	if err != nil {
		t.Fatal(err)
	}
	nils := T{SS: [][]int{nil}, MM: []map[string]int{nil}}
	empties := T{S: []int{}, M: map[string]int{}, P: struct{ X []int }{X: []int{}},
		SS: [][]int{{}}, MM: []map[string]int{{}}}
	a := fr.Append(nil, nils)
	b := fr.Append(nil, empties)
	if !bytes.Equal(a, b) {
		t.Errorf("nil and empty encodings differ: %v, %v", a, b)
	}
	// Empty slices and maps decode as nil.
	var got T
	fr.Decode(b, &got)
	if !reflect.DeepEqual(got, nils) {
		t.Errorf("decoding empty values: got %#v, want %#v", got, nils)
	}
}

// TestMapDeterminism checks that the encoding of a map is
// independent of insertion and iteration order.
func TestMapDeterminism(t *testing.T) {
	fr, err := New(reflect.TypeFor[map[string]int]())
	if err != nil {
		t.Fatal(err)
	}
	m1 := make(map[string]int)
	m2 := make(map[string]int)
	for i := range 100 {
		m1[strings.Repeat("x", i)] = i
		m2[strings.Repeat("x", 99-i)] = 99 - i
	}
	want := fr.Append(nil, m1)
	for range 10 {
		if got := fr.Append(nil, m2); !bytes.Equal(got, want) {
			t.Fatal("encodings of equal maps differ")
		}
	}
}

// Types for TestUnsupported.
type (
	gobEncoder    struct{ X int }
	binaryMarshal struct{ X int }
	textMarshal   struct{ X int }
)

func (gobEncoder) GobEncode() ([]byte, error)       { return nil, nil }
func (*binaryMarshal) UnmarshalBinary([]byte) error { return nil }
func (textMarshal) MarshalText() ([]byte, error)    { return nil, nil }

func TestUnsupported(t *testing.T) {
	for _, test := range []struct {
		t    reflect.Type
		want string // substring of error
	}{
		{reflect.TypeFor[struct{ X any }](), "unsupported type interface {}"},
		{reflect.TypeFor[struct{ X error }](), "unsupported type error"},
		{reflect.TypeFor[struct{ F func() }](), "unsupported type func()"},
		{reflect.TypeFor[[]chan int](), "unsupported type chan int"},
		{reflect.TypeFor[map[float64]int](), "floating-point"},
		{reflect.TypeFor[map[[2]complex64]int](), "floating-point"},
		{reflect.TypeFor[map[struct{ F float32 }]int](), "floating-point"},
		{reflect.TypeFor[map[*int]int](), "pointer"},
		{reflect.TypeFor[map[struct{ x int }]int](), "unexported field"},
		{reflect.TypeFor[struct{ x, y int }](), "no exported fields"},
		{reflect.TypeFor[*gobEncoder](), "GobEncode"},
		{reflect.TypeFor[[]binaryMarshal](), "UnmarshalBinary"},
		{reflect.TypeFor[struct{ T textMarshal }](), "MarshalText"},
		{reflect.TypeFor[struct{ T time.Time }](), "GobEncode"},
	} {
		_, err := New(test.t)
		if err == nil {
			t.Errorf("New(%v) succeeded unexpectedly", test.t)
		} else if !strings.Contains(err.Error(), test.want) {
			t.Errorf("New(%v) = %v, want error containing %q", test.t, err, test.want)
		}
	}

	// Unsupported unexported fields are ignored.
	if _, err := New(reflect.TypeFor[struct {
		X int
		c chan int
		i any
	}]()); err != nil {
		t.Errorf("unexported fields not ignored: %v", err)
	}
}

func TestCyclic(t *testing.T) {
	fr, err := New(reflect.TypeFor[*testList]())
	if err != nil {
		t.Fatal(err)
	}
	cyclic := &testList{Value: 1}
	cyclic.Next = cyclic
	defer func() {
		if r := recover(); r == nil {
			t.Error("encoding of cyclic value did not panic")
		} else if !strings.Contains(r.(string), "nested too deeply") {
			t.Errorf("unexpected panic: %v", r)
		}
	}()
	fr.Append(nil, cyclic)
}
