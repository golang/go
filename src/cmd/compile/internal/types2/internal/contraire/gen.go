// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package contraire

import "fmt"

// newGenerator returns a new generator.
func newGenerator(cfg *Config) *generator {
	return &generator{cfg: cfg}
}

// A generator generates Contraire ASTs.
type generator struct {
	cfg *Config // immutable
	s   *state  // mutable
}

type state struct {
	usesUnsafe    bool
	constDecls    []*constDecl
	typeDecls     []*typeDecl
	typeExprDepth int
}

func (g *generator) genProg() *prog {
	g.s = &state{}

	// Generate all of the LHS information for the constant and type declarations.
	// This way, names are available for both forward and backward references
	// when generating the RHS information. This allows for cycles.
	g.s.constDecls = g.declareConstLHSs()
	g.s.typeDecls = g.declareTypeLHSs()

	g.declareConstRHSs()
	g.declareTypeRHSs()

	// Package declarations into a program.
	var decls []decl
	for _, d := range g.s.constDecls {
		decls = append(decls, d)
	}
	for _, d := range g.s.typeDecls {
		decls = append(decls, d)
	}
	return &prog{decls: decls, usesUnsafe: g.s.usesUnsafe}
}

func (g *generator) declareConstLHSs() []*constDecl {
	decls := make([]*constDecl, oneToN(g.cfg.ConstDeclMaxCount))
	for i := range decls {
		decls[i] = &constDecl{name: fmt.Sprintf("c%d", i)}
	}
	return decls
}

func (g *generator) declareConstRHSs() {
	for _, d := range g.s.constDecls {
		d.expr = g.genConstExpr()
	}
}

func (g *generator) declareTypeLHSs() []*typeDecl {
	decls := make([]*typeDecl, oneToN(g.cfg.TypeDeclMaxCount))
	for i := range decls {
		decls[i] = &typeDecl{
			name:  fmt.Sprintf("T%d", i),
			alias: chooseBernoulli(g.cfg.PTypeIsAlias),
		}
	}
	return decls
}

func (g *generator) declareTypeRHSs() {
	for _, d := range g.s.typeDecls {
		d.expr = g.genTypeExpr()
	}
}

func (g *generator) genConstExpr() constExpr {
	return chooseCDF(
		alt[constExpr]{g.cfg.PConstName, g.genConstName},
		alt[constExpr]{g.cfg.PConstLtrl, g.genConstLtrl},
		alt[constExpr]{g.cfg.PConstUnsafeSizeof, g.genConstUnsafeSizeof},
	)
}

func (g *generator) genConstName() constExpr {
	return &constName{name: chooseUniform(g.s.constDecls).name}
}

var constLtrlSingleton = &constLtrl{}

func (g *generator) genConstLtrl() constExpr {
	return constLtrlSingleton
}

func (g *generator) genConstUnsafeSizeof() constExpr {
	g.s.usesUnsafe = true
	return &constUnsafeSizeof{expr: g.genTypeExpr()}
}

func (g *generator) genTypeExpr() typeExpr {
	// Limit the branching depth of type expressions.
	if g.s.typeExprDepth >= g.cfg.TypeExprMaxDepth {
		return g.genTypeBasic()
	}
	g.s.typeExprDepth++
	res := chooseCDF(
		alt[typeExpr]{g.cfg.PTypeName, g.genTypeDeclName},
		alt[typeExpr]{g.cfg.PTypeLtrl, g.genTypeLtrl},
	)
	g.s.typeExprDepth--
	return res
}

func (g *generator) genTypeDeclName() typeExpr {
	return &typeName{name: chooseUniform(g.s.typeDecls).name}
}

func (g *generator) genTypeLtrl() typeExpr {
	return chooseCDF(
		alt[typeExpr]{g.cfg.PTypeMap, g.genTypeMap},
		alt[typeExpr]{g.cfg.PTypeBasic, g.genTypeBasic},
		alt[typeExpr]{g.cfg.PTypeArray, g.genTypeArray},
		alt[typeExpr]{g.cfg.PTypeSlice, g.genTypeSlice},
		alt[typeExpr]{g.cfg.PTypePointer, g.genTypePointer},
	)
}

func (g *generator) genTypeMap() typeExpr {
	return &typeMap{key: g.genTypeExpr(), elem: g.genTypeExpr()}
}

var typeBasicSingleton = &typeBasic{}

func (g *generator) genTypeBasic() typeExpr {
	return typeBasicSingleton
}

func (g *generator) genTypeArray() typeExpr {
	return &typeArray{size: g.genConstExpr(), elem: g.genTypeExpr()}
}

func (g *generator) genTypeSlice() typeExpr {
	return &typeSlice{elem: g.genTypeExpr()}
}

func (g *generator) genTypePointer() typeExpr {
	return &typePointer{expr: g.genTypeExpr()}
}
