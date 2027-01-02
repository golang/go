// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build darwin || linux

package contraire

import (
	"go/ast"
	"go/parser"
	"go/token"
	"go/types"
	"go/types/internal/validate"
)

// check parses, type-checks, and validates src.
func check(src string) (out tcOutcome, invIDs []string) {
	defer func() {
		if r := recover(); r != nil {
			// If we panic, invIDs is always empty.
			out = panik
		}
	}()

	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, "p.go", src, 0)
	if err != nil {
		return parseErr, nil
	}
	info := types.Info{
		Types:     make(map[ast.Expr]types.TypeAndValue),
		Defs:      make(map[*ast.Ident]types.Object),
		Uses:      make(map[*ast.Ident]types.Object),
		Implicits: make(map[ast.Node]types.Object),
		Scopes:    make(map[ast.Node]*types.Scope),
	}
	conf := types.Config{
		Error:    func(error) {},
		Importer: importerSingleton,
	}
	pkg, err := conf.Check("p", fset, []*ast.File{f}, &info)
	for _, v := range validate.CheckInvariants(pkg, &info, err != nil) {
		invIDs = append(invIDs, v.ID)
	}
	if err != nil {
		return typeErr, invIDs
	}
	return success, invIDs
}

var importerSingleton = &importer{}

type importer struct{}

func (importer) Import(path string) (*types.Package, error) {
	return types.Unsafe, nil
}
