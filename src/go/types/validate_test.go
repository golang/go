// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package types_test

import (
	"go/ast"
	"go/parser"
	"go/token"
	"go/types/internal/validate"
	"testing"

	. "go/types"
)

func TestBrokenCodeInvariants(t *testing.T) {
	tests := []struct {
		name string
		src  string
	}{
		{
			name: "cyclic aliases",
			src: `package p
				type A = B
				type B = A`,
		},
		{
			name: "cyclic defined types",
			src: `package p
				type A B
				type B A`,
		},
		{
			name: "mutually recursive alias and struct",
			src: `package p
				type A = struct { b B }
				type B = struct { a A }`,
		},
		{
			name: "broken method receiver",
			src: `package p
				func (r Undeclared) M() {}`,
		},
		{
			name: "generic receiver with wrong param count",
			src: `package p
				type T[A, B any] struct{}
				func (r T[A]) M() {}`,
		},
		{
			name: "broken signature parameters and results",
			src: `package p
				func f(a undeclared) (b undeclared) { return }`,
		},
		{
			name: "broken short var decl in func body",
			src: `package p
				func f() {
					x := undeclared
					_ = x
				}`,
		},
		{
			name: "broken struct fields",
			src: `package p
				type S struct {
					f undeclared
				}`,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			fset := token.NewFileSet()
			f, err := parser.ParseFile(fset, "test.go", tt.src, 0)
			if err != nil {
				t.Fatal(err)
			}
			conf := Config{
				Error: func(error) {}, // ignore expected errors
			}
			info := Info{
				Types:     make(map[ast.Expr]TypeAndValue),
				Defs:      make(map[*ast.Ident]Object),
				Uses:      make(map[*ast.Ident]Object),
				Implicits: make(map[ast.Node]Object),
				Scopes:    make(map[ast.Node]*Scope),
			}
			pkg, _ := conf.Check("p", fset, []*ast.File{f}, &info)
			if vs := validate.CheckInvariants(pkg, &info, true); len(vs) > 0 {
				for _, v := range vs {
					t.Errorf("invariant violated: %v", v.Err)
				}
			}
		})
	}
}
