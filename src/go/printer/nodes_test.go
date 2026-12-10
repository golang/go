// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package printer

import (
	"go/ast"
	"go/token"
	"testing"
)

func TestStripParens1(t *testing.T) {
	paren := func(x ast.Expr) *ast.ParenExpr {
		return &ast.ParenExpr{X: x}
	}

	pnil := paren(nil)
	x := ast.NewIdent("x")
	px := paren(x)
	bin := &ast.BinaryExpr{X: paren(ast.NewIdent("a")), Op: token.ADD, Y: paren(ast.NewIdent("b"))}
	pbin := paren(bin)

	tests := []struct {
		name string
		in   ast.Expr
		px   *ast.ParenExpr
		x    ast.Expr
	}{
		{"nil", nil, nil, nil},
		{"(nil)", pnil, pnil, nil},
		{"(((nil)))", paren(paren(pnil)), pnil, nil},
		{"x", x, nil, x},
		{"(x)", px, px, x},
		{"((x))", paren(px), px, x},
		{"(((x)))", paren(paren(px)), px, x},
		{"(a) + (b)", bin, nil, bin},
		{"((a) + (b))", pbin, pbin, bin},
		{"(((a) + (b)))", paren(pbin), pbin, bin},
		{"((((a) + (b))))", paren(paren(pbin)), pbin, bin},
	}

	for _, test := range tests {
		px, x := stripParens1(test.in)
		if px != test.px || x != test.x {
			t.Errorf("stripParens1(%s): got %v, %v; want %v, %v", test.name, px, x, test.px, test.x)
		}
	}
}
