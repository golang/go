// Copyright 2013 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// To avoid a cyclic dependency with go/parser, this file is in a separate package.

package ast_test

import (
	"go/ast"
	"go/format"
	"go/parser"
	"go/token"
	"strings"
	"testing"
)

const input = `package p

type t1 struct{}
type t2 struct{}

func f1() {}
func f1() {}
func f2() {}

func (*t1) f1() {}
func (t1) f1() {}
func (t1) f2() {}

func (t2) f1() {}
func (t2) f2() {}
func (x *t2) f2() {}
`

// Calling ast.MergePackageFiles with ast.FilterFuncDuplicates
// keeps a duplicate entry with attached documentation in favor
// of one without, and it favors duplicate entries appearing
// later in the source over ones appearing earlier. This is why
// (*t2).f2 is kept and t2.f2 is eliminated in this test case.
const golden = `package p

type t1 struct{}
type t2 struct{}

func f1() {}
func f2() {}

func (t1) f1() {}
func (t1) f2() {}

func (t2) f1() {}

func (x *t2) f2() {}
`

func TestFilterDuplicates(t *testing.T) {
	// parse input
	fset := token.NewFileSet()
	file, err := parser.ParseFile(fset, "", input, 0) // requires object resolution
	if err != nil {
		t.Fatal(err)
	}

	// create package
	files := map[string]*ast.File{"": file}
	pkg, err := ast.NewPackage(fset, files, nil, nil)
	if err != nil {
		t.Fatal(err)
	}

	// filter
	merged := ast.MergePackageFiles(pkg, ast.FilterFuncDuplicates)

	// pretty-print
	var buf strings.Builder
	if err := format.Node(&buf, fset, merged); err != nil {
		t.Fatal(err)
	}
	output := buf.String()

	if output != golden {
		t.Errorf("incorrect output:\n%s", output)
	}
}

func TestFilterEmbeddedType(t *testing.T) {
	tests := []struct {
		field string
		name  string
	}{
		{"Plain", "Plain"},
		{"*pkg.Plain", "Plain"},
		{"plain", "plain"},
		{"Box[int]", "Box"},
		{"Box[List[int]]", "Box"},
		{"*Box[hidden]", "Box"},
		{"pkg.Box[int]", "Box"},
		{"*pkg.Box[int]", "Box"},
		{"Pair[int, string]", "Pair"},
		{"*Pair[int, string]", "Pair"},
		{"pkg.Pair[int, string]", "Pair"},
		{"*pkg.Pair[int, string]", "Pair"},
		{"box[int]", "box"},
		{"*pkg.pair[int, string]", "pair"},
		{"*pkg.hidden[int]", "hidden"},
	}
	for _, test := range tests {
		t.Run(test.field, func(t *testing.T) {
			for _, mode := range []string{"FileExports", "PackageExports", "FilterFile", "FilterDecl"} {
				t.Run(mode, func(t *testing.T) {
					fset := token.NewFileSet()
					file, err := parser.ParseFile(fset, "", "package p; type S struct { "+test.field+" }", parser.SkipObjectResolution)
					if err != nil {
						t.Fatal(err)
					}
					decl := file.Decls[0]
					st := decl.(*ast.GenDecl).Specs[0].(*ast.TypeSpec).Type.(*ast.StructType)
					field := st.Fields.List[0]
					// Filter by the embedded name, not the enclosing type S.
					filter := func(name string) bool { return name == test.name && ast.IsExported(name) }
					want := ast.IsExported(test.name)
					var got bool
					switch mode {
					case "FileExports", "PackageExports":
						if mode == "FileExports" {
							got = ast.FileExports(file)
						} else {
							got = ast.PackageExports(&ast.Package{Files: map[string]*ast.File{"": file}})
						}
						if !got {
							t.Fatalf("%s removed exported type S", mode)
						}
					case "FilterFile":
						got = ast.FilterFile(file, filter)
					case "FilterDecl":
						got = ast.FilterDecl(decl, filter)
					}
					if (mode == "FilterFile" || mode == "FilterDecl") && got != want {
						t.Errorf("%s returned %t, want %t", mode, got, want)
					}
					if want {
						if len(st.Fields.List) != 1 || st.Fields.List[0] != field {
							t.Error("embedded field was removed or changed")
						}
					} else if len(st.Fields.List) != 0 {
						t.Error("embedded field was not removed")
					}
					if st.Incomplete == want {
						t.Errorf("Incomplete = %t, want %t", st.Incomplete, !want)
					}
				})
			}
		})
	}
}
