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
		// Non-generic embedded types.
		{"Plain", "Plain"},
		{"*pkg.Plain", "Plain"},
		{"plain", "plain"},

		// Instantiated types with one type argument.
		{"Box[int]", "Box"},
		{"Box[List[int]]", "Box"},
		{"*Box[hidden]", "Box"},
		{"pkg.Box[int]", "Box"},
		{"*pkg.Box[int]", "Box"},

		// Instantiated types with multiple type arguments.
		{"Pair[int, string]", "Pair"},
		{"*Pair[int, string]", "Pair"},
		{"pkg.Pair[int, string]", "Pair"},
		{"*pkg.Pair[int, string]", "Pair"},

		// Unexported instantiated types.
		{"box[int]", "box"},
		{"*pkg.pair[int, string]", "pair"},
		{"*pkg.hidden[int]", "hidden"},
	}
	modes := []string{"FileExports", "PackageExports", "FilterFile", "FilterDecl"}

	for _, test := range tests {
		for _, mode := range modes {
			t.Run(test.field+"/"+mode, func(t *testing.T) {
				// Parse a fresh struct because each filter modifies the AST in place.
				src := "package p; type S struct { " + test.field + " }"
				file, err := parser.ParseFile(token.NewFileSet(), "", src, parser.SkipObjectResolution)
				if err != nil {
					t.Fatal(err)
				}

				// Save the original field so we can check that it is preserved.
				decl := file.Decls[0].(*ast.GenDecl)
				spec := decl.Specs[0].(*ast.TypeSpec)
				st := spec.Type.(*ast.StructType)
				field := st.Fields.List[0]

				// Export filters keep S because it is exported. The custom filter
				// only matches the embedded field name, so S depends on that field.
				filter := func(name string) bool { return name == test.name && ast.IsExported(name) }
				wantField := ast.IsExported(test.name)
				wantDeclaration := wantField
				var gotDeclaration bool
				switch mode {
				case "FileExports":
					gotDeclaration = ast.FileExports(file)
					wantDeclaration = true
				case "PackageExports":
					pkg := &ast.Package{Files: map[string]*ast.File{"": file}}
					gotDeclaration = ast.PackageExports(pkg)
					wantDeclaration = true
				case "FilterFile":
					gotDeclaration = ast.FilterFile(file, filter)
				case "FilterDecl":
					gotDeclaration = ast.FilterDecl(decl, filter)
				}
				if gotDeclaration != wantDeclaration {
					t.Errorf("%s returned %t, want %t", mode, gotDeclaration, wantDeclaration)
				}

				// Check the remaining fields and whether the struct was marked incomplete.
				fields := st.Fields.List
				if wantField {
					if len(fields) != 1 || fields[0] != field {
						t.Error("embedded field was removed or changed")
					}
				} else if len(fields) != 0 {
					t.Error("embedded field was not removed")
				}
				if got, want := st.Incomplete, !wantField; got != want {
					t.Errorf("Incomplete = %t, want %t", got, want)
				}
			})
		}
	}
}
