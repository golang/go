// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package wasm

import (
	"bytes"
	"cmd/internal/obj/wasm"
	"testing"
)

// TestInitStackSwitchingTypes verifies that newTypes and
// initStackSwitchingTypes register the Go function signature (i32) -> (i32) at
// index 0, the () -> () signature at wasm.EmptyFuncTypeIndex (1), and the
// continuation type (cont 1) at wasm.ContinuationTypeIndex (2), encode their
// type-section bytes, and preserve those indices across subsequent lookupType
// calls.
func TestInitStackSwitchingTypes(t *testing.T) {
	types := newTypes()
	initStackSwitchingTypes(&types)

	if len(types) != 3 {
		t.Fatalf("len(types) = %d, want 3", len(types))
	}
	if ft := types[0]; ft.isCont || !bytes.Equal(ft.Params, []byte{I32}) || !bytes.Equal(ft.Results, []byte{I32}) {
		t.Errorf("types[0] = %+v, want func (i32) -> (i32)", ft)
	}
	if ft := types[wasm.EmptyFuncTypeIndex]; ft.isCont || len(ft.Params) != 0 || len(ft.Results) != 0 {
		t.Errorf("types[%d] = %+v, want func () -> ()", wasm.EmptyFuncTypeIndex, ft)
	}
	if ct := types[wasm.ContinuationTypeIndex]; !ct.isCont || ct.contOf != wasm.EmptyFuncTypeIndex {
		t.Errorf("types[%d] = %+v, want (cont %d)", wasm.ContinuationTypeIndex, ct, wasm.EmptyFuncTypeIndex)
	}

	wantBytes := [][]byte{
		{0x60, 0x01, I32, 0x01, I32},
		{0x60, 0x00, 0x00},
		{0x5d, byte(wasm.EmptyFuncTypeIndex)},
	}
	var buf bytes.Buffer
	for i, want := range wantBytes {
		buf.Reset()
		writeFuncType(&buf, types[i])
		if got := buf.Bytes(); !bytes.Equal(got, want) {
			t.Errorf("writeFuncType(types[%d]) = % x, want % x", i, got, want)
		}
	}

	// Subsequent lookups of () -> () must reuse wasm.EmptyFuncTypeIndex without shifting later types.
	if got := lookupType(&wasmFuncType{Params: []byte{}, Results: []byte{}}, &types); got != wasm.EmptyFuncTypeIndex {
		t.Errorf("lookupType(() -> ()) = %d, want %d", got, wasm.EmptyFuncTypeIndex)
	}

	// Adding a new function type must append at index 3 without disturbing indices 0..2.
	if got := lookupType(&wasmFuncType{Params: []byte{I64}, Results: []byte{I64}}, &types); got != 3 {
		t.Errorf("lookupType((i64) -> (i64)) = %d, want 3", got)
	}
}

// TestWriteValTypesContRef verifies that writeValTypes expands contRef to
// (ref null $ContinuationTypeIndex) (0x63 <s33>).
func TestWriteValTypesContRef(t *testing.T) {
	var w bytes.Buffer
	writeValTypes(&w, []byte{I64, contRef})
	want := []byte{0x02, I64, 0x63, byte(wasm.ContinuationTypeIndex)}
	if !bytes.Equal(w.Bytes(), want) {
		t.Errorf("got % x, want % x", w.Bytes(), want)
	}
}

// TestTags checks the contents of the tag section under GOWASM=stackswitch:
// $yield and $exit, both tags with attribute 0 and type () -> ().
func TestTags(t *testing.T) {
	var buf bytes.Buffer
	writeTags(&buf)
	want := []byte{
		0x02,
		0x00, 0x01, // tag 0 ($yield): exception attribute, type () -> ()
		0x00, 0x01, // tag 1 ($exit): exception attribute, type () -> ()
	}
	if got := buf.Bytes(); !bytes.Equal(got, want) {
		t.Errorf("tag section = % x, want % x", got, want)
	}
}
