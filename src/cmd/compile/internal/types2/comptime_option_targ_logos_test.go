// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package types2

import (
	"cmd/compile/internal/syntax"
	"strings"
	"testing"
)

func TestComptimeOptionTypeArguments(t *testing.T) {
	const src = `package sample

import "comptime"

type Pair struct {
	A int
	b int
}

func checkOptionForms[T any]() int {
	const (
		optIntSize   = comptime.SizeOf[int64?]()
		optIntAlign  = comptime.AlignOf[int64?]()
		optIntHasPtr = comptime.HasPointers[int64?]()
		optPtrHasPtr = comptime.HasPointers[*int64?]()
		optPairUnexp = comptime.HasUnexported[Pair?]()
		optArrSize   = comptime.SizeOf[[3]int64?]()
		arrOfOptLen  = comptime.Len[[3](int64?)]()
	)
	type OptElem = comptime.Elem[[3](int64?)]
	var slot OptElem = 7
	out := optIntSize + optIntAlign + optArrSize + arrOfOptLen + int(slot ?? 0)
	if optIntHasPtr {
		out += 1000
	}
	if optPtrHasPtr {
		out += 100
	}
	if optPairUnexp {
		out += 200
	}
	const if comptime.IsStruct[Pair?]() {
		out += 10000
	}
	const if comptime.IsInterface[error?]() {
		out += 10
	}
	const if comptime.IsPointer[*int64?]() {
		out += 20000
	}
	const if comptime.IsPointer[*(int64?)]() {
		out += 20
	}
	const if comptime.IsSlice[[](int64?)]() {
		out += 30
	}
	const if comptime.IsMap[map[string](int64?)]() {
		out += 40
	}
	const if comptime.IsArray[[2]int64?]() {
		out += 30000
	}
	const if comptime.IsArray[[2](int64?)]() {
		out += 50
	}
	const if comptime.AssignableTo[int64?, int64?]() && comptime.ConvertibleTo[int64?, int64?]() && comptime.Implements[error?, error]() {
		out += 5
	}
	const if comptime.TypeOf[int64?]() == comptime.TypeOf[T]() {
		out += 1
	}
	return out
}

func runChecks() int {
	return checkOptionForms[int64?]() + checkOptionForms[int64]()
}
`
	f, err := syntax.Parse(syntax.NewFileBase("opt_targs.lgo"), strings.NewReader(src), nil, nil, syntax.LogosMode)
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	conf := Config{Logos: true}
	if _, err := conf.Check("example.com/app/sample", []*syntax.File{f}, nil); err != nil {
		t.Fatalf("check option type arguments: %v", err)
	}

	// Verify const for comptime.Fields[Pair?]() parses Pair? as an option type
	// and reports [comptime::const_for_fields] rather than "Pair? is not a type".
	const badFieldsSrc = `package bad

import "comptime"

type Pair struct { A int }

func walkOpt[T any](p Pair?) {
	const for _, f := range comptime.Fields[Pair?]() {
		_ = f.Name
	}
}
`
	bf, err := syntax.Parse(syntax.NewFileBase("bad_fields.lgo"), strings.NewReader(badFieldsSrc), nil, nil, syntax.LogosMode)
	if err != nil {
		t.Fatalf("parse bad_fields: %v", err)
	}
	_, err = conf.Check("example.com/app/bad", []*syntax.File{bf}, nil)
	if err == nil {
		t.Fatal("expected comptime.Fields[Pair?]() to fail")
	}
	if strings.Contains(err.Error(), "is not a type") {
		t.Fatalf("expected Pair? to parse as an option type, got %v", err)
	}
	if !strings.Contains(err.Error(), "[comptime::const_for_fields]") {
		t.Fatalf("expected [comptime::const_for_fields] diagnostic, got %v", err)
	}
}
