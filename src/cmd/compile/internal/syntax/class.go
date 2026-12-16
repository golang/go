// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package syntax

import (
	"unicode"
	"unicode/utf8"
)

// This file implements class declarations, an experimental extension
// to the Go syntax. Classes are desugared by the parser into ordinary
// Go declarations, so the type checker and the rest of the compiler
// never see them.
//
//	ClassDecl   = "class" identifier [ TypeParams ]
//	              [ "extends" TypeName { "," TypeName } ]
//	              [ "implements" TypeName { "," TypeName } ]
//	              "{" { ClassMember ";" } "}" .
//	ClassMember = FieldDecl | "func" MethodName Signature [ FunctionBody ] .
//
// "class", "extends" and "implements" are not keywords: they are
// recognized only in these positions. A top-level declaration can
// never start with an identifier in regular Go, so existing code
// that uses "class" as an identifier keeps compiling.
//
// Given
//
//	class Dog[T any] extends Animal implements Speaker {
//		Breed string
//		func init(breed string) { this.Breed = breed }
//		func Speak() string     { return super.Speak() + "!" }
//	}
//
// the parser produces
//
//	type Dog[T any] struct {
//		Animal
//		Breed string
//	}
//
//	func NewDog[T any](breed string) (this *Dog[T]) {
//		this = new(Dog[T])
//		super := &this.Animal
//		_ = super
//		{ this.Breed = breed }
//		return
//	}
//
//	func (this *Dog[T]) Speak() string {
//		super := &this.Animal
//		_ = super
//		{ return super.Speak() + "!" }
//	}
//
//	func _[T any]() { var _ Speaker = (*Dog[T])(nil) }
//
// Methods always have a pointer receiver named "this". A method named
// "init" is the constructor: it becomes the function NewC (newC if C is
// not exported), which allocates the object and returns it. "super" is
// defined only when the class extends exactly one type; it points to
// the embedded base, so super.M() calls the base method, not an override.

// classMember is a method parsed inside a class body.
type classMember struct {
	pos    Pos
	pragma Pragma
	name   *Name
	tparam []*Field
	typ    *FuncType
	body   *BlockStmt
}

// classDecl parses a class declaration and returns the equivalent
// Go declarations. The "class" identifier has been consumed.
func (p *parser) classDecl(pos Pos) []Decl {
	if trace {
		defer p.trace("classDecl")()
	}

	pragma := p.takePragma()
	name := p.name()

	var tparams []*Field
	if p.got(_Lbrack) {
		if p.tok == _Rbrack {
			p.syntaxError("empty type parameter list")
			p.next()
		} else {
			tparams = p.paramList(nil, nil, _Rbrack, true, false)
		}
	}

	var bases, ifaces []Expr
	if p.tok == _Name && p.lit == "extends" {
		p.next()
		bases = p.classTypeList()
	}
	if p.tok == _Name && p.lit == "implements" {
		p.next()
		ifaces = p.classTypeList()
	}

	styp := new(StructType)
	styp.pos = p.pos()
	for _, b := range bases {
		p.addField(styp, b.Pos(), nil, b, nil)
	}

	var methods []*classMember
	var ctor *classMember
	if !p.got(_Lbrace) {
		p.syntaxError("expected { after class header")
		p.advance(_Lbrace, _Semi)
		p.got(_Lbrace)
	}
	p.list("class body", _Semi, _Rbrace, func() bool {
		if p.tok != _Func {
			p.clearPragma()
			p.fieldDecl(styp)
			return false
		}
		m := new(classMember)
		m.pos = p.pos()
		m.pragma = p.takePragma()
		p.next()
		m.name = p.name()
		m.tparam, m.typ = p.funcType("method")
		if p.tok == _Lbrace {
			m.body = p.funcBody()
		}
		if m.name.Value == "init" {
			switch {
			case ctor != nil:
				p.errorAt(m.pos, "class "+name.Value+" has more than one constructor")
			case len(m.typ.ResultList) > 0:
				p.errorAt(m.pos, "constructor must not have results")
			case m.body == nil:
				p.errorAt(m.pos, "constructor must have a body")
			default:
				ctor = m
			}
			return false
		}
		methods = append(methods, m)
		return false
	})

	// type Name[T] struct { ... }
	td := new(TypeDecl)
	td.pos = pos
	td.Pragma = pragma
	td.Name = name
	td.TParamList = tparams
	td.Type = styp
	decls := []Decl{td}

	// super is defined only with a single, unambiguous base.
	super := ""
	if len(bases) == 1 {
		super = embeddedName(bases[0])
	}

	if ctor != nil {
		decls = append(decls, newConstructor(name, tparams, super, ctor))
	}

	for _, m := range methods {
		f := new(FuncDecl)
		f.pos = m.pos
		f.Pragma = m.pragma
		f.Recv = newField(m.pos, NewName(m.pos, "this"), newIndirect(m.pos, classType(m.pos, name, tparams)))
		f.Name = m.name
		f.TParamList = m.tparam // rejected by type checker
		f.Type = m.typ
		f.Body = m.body
		if f.Body != nil && super != "" {
			// Nest the body so it may declare its own "super".
			body := f.Body
			f.Body = newBlock(body.Pos(), append(superStmts(body.Pos(), super), body)...)
			f.Body.Rbrace = body.Rbrace
		}
		decls = append(decls, f)
	}

	// func _[T]() { var _ I = (*Name[T])(nil) }
	for _, iface := range ifaces {
		ipos := iface.Pos()
		v := new(VarDecl)
		v.pos = ipos
		v.NameList = []*Name{NewName(ipos, "_")}
		v.Type = iface
		v.Values = newCall(ipos, newParen(ipos, newIndirect(ipos, classType(ipos, name, tparams))), NewName(ipos, "nil"))

		ds := new(DeclStmt)
		ds.pos = ipos
		ds.DeclList = []Decl{v}

		f := new(FuncDecl)
		f.pos = ipos
		f.Name = NewName(ipos, "_")
		f.TParamList = cloneFields(tparams)
		f.Type = new(FuncType)
		f.Type.pos = ipos
		f.Body = newBlock(ipos, ds)
		decls = append(decls, f)
	}

	return decls
}

// classTypeList parses TypeName { "," TypeName }.
func (p *parser) classTypeList() []Expr {
	list := []Expr{p.qualifiedName(nil)}
	for p.got(_Comma) {
		list = append(list, p.qualifiedName(nil))
	}
	return list
}

// newConstructor returns
//
//	func NewName[T](params) (this *Name[T]) {
//		this = new(Name[T])
//		super := &this.Base // if super != ""
//		_ = super
//		{ body }
//		return
//	}
func newConstructor(name *Name, tparams []*Field, super string, m *classMember) *FuncDecl {
	pos := m.pos
	// NewDog for Dog, newDog for dog.
	r, size := utf8.DecodeRuneInString(name.Value)
	fname := "new" + string(unicode.ToUpper(r)) + name.Value[size:]
	if isExported(name.Value) {
		fname = "New" + name.Value
	}

	this := NewName(pos, "this")
	m.typ.ResultList = []*Field{newField(pos, this, newIndirect(pos, classType(pos, name, tparams)))}

	bpos := m.body.Pos()
	stmts := []Stmt{newAssign(bpos, 0, NewName(bpos, "this"), newCall(bpos, NewName(bpos, "new"), classType(bpos, name, tparams)))}
	if super != "" {
		stmts = append(stmts, superStmts(bpos, super)...)
	}
	stmts = append(stmts, m.body)
	ret := new(ReturnStmt)
	ret.pos = m.body.Rbrace
	stmts = append(stmts, ret)

	f := new(FuncDecl)
	f.pos = pos
	f.Pragma = m.pragma
	f.Name = NewName(m.name.Pos(), fname)
	f.TParamList = cloneFields(tparams)
	if len(m.tparam) > 0 {
		// Type checker reports the error; keep them so it can.
		f.TParamList = append(f.TParamList, m.tparam...)
	}
	f.Type = m.typ
	f.Body = newBlock(bpos, stmts...)
	f.Body.Rbrace = m.body.Rbrace
	return f
}

// superStmts returns "super := &this.base; _ = super".
func superStmts(pos Pos, base string) []Stmt {
	sel := new(SelectorExpr)
	sel.pos = pos
	sel.X = NewName(pos, "this")
	sel.Sel = NewName(pos, base)

	addr := new(Operation)
	addr.pos = pos
	addr.Op = And
	addr.X = sel

	return []Stmt{
		newAssign(pos, Def, NewName(pos, "super"), addr),
		newAssign(pos, 0, NewName(pos, "_"), NewName(pos, "super")),
	}
}

// embeddedName returns the field name of embedded type x.
func embeddedName(x Expr) string {
	switch x := x.(type) {
	case *Name:
		return x.Value
	case *SelectorExpr:
		return x.Sel.Value
	case *IndexExpr:
		return embeddedName(x.X)
	case *Operation:
		if x.Y == nil && x.Op == Mul {
			return embeddedName(x.X)
		}
	}
	return ""
}

// classType returns Name or Name[T1, T2, ...] using fresh nodes.
func classType(pos Pos, name *Name, tparams []*Field) Expr {
	x := Expr(NewName(pos, name.Value))
	if len(tparams) == 0 {
		return x
	}
	var args []Expr
	for _, f := range tparams {
		args = append(args, NewName(pos, f.Name.Value))
	}
	ix := new(IndexExpr)
	ix.pos = pos
	ix.X = x
	if len(args) == 1 {
		ix.Index = args[0]
	} else {
		l := new(ListExpr)
		l.pos = pos
		l.ElemList = args
		ix.Index = l
	}
	return ix
}

func newField(pos Pos, name *Name, typ Expr) *Field {
	f := new(Field)
	f.pos = pos
	f.Name = name
	f.Type = typ
	return f
}

func newAssign(pos Pos, op Operator, lhs, rhs Expr) *AssignStmt {
	a := new(AssignStmt)
	a.pos = pos
	a.Op = op
	a.Lhs = lhs
	a.Rhs = rhs
	return a
}

func newCall(pos Pos, fun Expr, args ...Expr) *CallExpr {
	c := new(CallExpr)
	c.pos = pos
	c.Fun = fun
	c.ArgList = args
	return c
}

func newParen(pos Pos, x Expr) *ParenExpr {
	p := new(ParenExpr)
	p.pos = pos
	p.X = x
	return p
}

func newBlock(pos Pos, list ...Stmt) *BlockStmt {
	b := new(BlockStmt)
	b.pos = pos
	b.List = list
	b.Rbrace = pos
	return b
}

// cloneFields deep-copies a type parameter list. Each declaration
// needs its own nodes: the type checker records objects per node.
func cloneFields(list []*Field) []*Field {
	if list == nil {
		return nil
	}
	out := make([]*Field, len(list))
	types := make(map[Expr]Expr) // keep shared types shared
	for i, f := range list {
		g := new(Field)
		g.pos = f.pos
		if f.Name != nil {
			g.Name = NewName(f.Name.pos, f.Name.Value)
		}
		if f.Type != nil {
			t, ok := types[f.Type]
			if !ok {
				t = cloneExpr(f.Type)
				types[f.Type] = t
			}
			g.Type = t
		}
		out[i] = g
	}
	return out
}

// cloneExpr deep-copies a type expression.
func cloneExpr(x Expr) Expr {
	switch x := x.(type) {
	case nil:
		return nil
	case *Name:
		return NewName(x.pos, x.Value)
	case *BasicLit:
		c := *x
		return &c
	case *SelectorExpr:
		c := *x
		c.X = cloneExpr(x.X)
		c.Sel = NewName(x.Sel.pos, x.Sel.Value)
		return &c
	case *IndexExpr:
		c := *x
		c.X = cloneExpr(x.X)
		c.Index = cloneExpr(x.Index)
		return &c
	case *ListExpr:
		c := *x
		c.ElemList = make([]Expr, len(x.ElemList))
		for i, e := range x.ElemList {
			c.ElemList[i] = cloneExpr(e)
		}
		return &c
	case *Operation:
		c := *x
		c.X = cloneExpr(x.X)
		c.Y = cloneExpr(x.Y)
		return &c
	case *ParenExpr:
		c := *x
		c.X = cloneExpr(x.X)
		return &c
	case *ArrayType:
		c := *x
		c.Len = cloneExpr(x.Len)
		c.Elem = cloneExpr(x.Elem)
		return &c
	case *SliceType:
		c := *x
		c.Elem = cloneExpr(x.Elem)
		return &c
	case *DotsType:
		c := *x
		c.Elem = cloneExpr(x.Elem)
		return &c
	case *MapType:
		c := *x
		c.Key = cloneExpr(x.Key)
		c.Value = cloneExpr(x.Value)
		return &c
	case *ChanType:
		c := *x
		c.Elem = cloneExpr(x.Elem)
		return &c
	case *StructType:
		c := *x
		c.FieldList = cloneFields(x.FieldList)
		return &c
	case *InterfaceType:
		c := *x
		c.MethodList = cloneFields(x.MethodList)
		return &c
	case *FuncType:
		c := *x
		c.ParamList = cloneFields(x.ParamList)
		c.ResultList = cloneFields(x.ResultList)
		return &c
	}
	return x
}
