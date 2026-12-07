// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build darwin

package contraire

import (
	"go/ast"
	"go/parser"
	"go/token"
	"go/types"
)

// check parses and type-checks src.
func check(src string) (out tcOutcome) {
	defer func() {
		if r := recover(); r != nil {
			out = panik
		}
	}()

	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, "p.go", src, 0)
	if err != nil {
		return parseErr
	}
	conf := types.Config{Error: func(error) {}}
	if _, err := conf.Check("p", fset, []*ast.File{f}, nil); err != nil {
		return typeErr
	}
	return success
}
