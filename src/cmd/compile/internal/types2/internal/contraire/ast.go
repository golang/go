// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package contraire

type prog struct {
	decls      []decl
	usesUnsafe bool
}

// ============================== Decls ===============================

type decl interface {
	node
	decl()
}

type constDecl struct {
	name string
	expr constExpr
}

type typeDecl struct {
	name  string
	alias bool
	expr  typeExpr
}

func (*constDecl) decl() {}
func (*typeDecl) decl()  {}

// ============================== Consts ==============================

type constExpr interface {
	node
	constExpr()
}

type constName struct{ name string }
type constLtrl struct{}
type constUnsafeSizeof struct{ expr typeExpr }

func (*constName) constExpr()         {}
func (*constLtrl) constExpr()         {}
func (*constUnsafeSizeof) constExpr() {}

// ============================== Types ===============================

type typeExpr interface {
	node
	typeExpr()
}

type typeName struct{ name string }
type typeMap struct {
	key  typeExpr
	elem typeExpr
}
type typeBasic struct{}
type typeArray struct {
	size constExpr
	elem typeExpr
}
type typeSlice struct{ elem typeExpr }
type typePointer struct{ expr typeExpr }

func (*typeName) typeExpr()    {}
func (*typeMap) typeExpr()     {}
func (*typeBasic) typeExpr()   {}
func (*typeArray) typeExpr()   {}
func (*typeSlice) typeExpr()   {}
func (*typePointer) typeExpr() {}

// ============================== Visitor =============================

type node interface {
	receive(visitor)
}

type visitor interface {
	visitProg(*prog)
	visitConstDecl(*constDecl)
	visitTypeDecl(*typeDecl)
	visitConstName(*constName)
	visitConstLtrl(*constLtrl)
	visitConstUnsafeSizeof(*constUnsafeSizeof)
	visitTypeName(*typeName)
	visitTypeMap(*typeMap)
	visitTypeBasic(*typeBasic)
	visitTypeArray(*typeArray)
	visitTypeSlice(*typeSlice)
	visitTypePointer(*typePointer)
}

func (x *prog) receive(v visitor)              { v.visitProg(x) }
func (x *constDecl) receive(v visitor)         { v.visitConstDecl(x) }
func (x *typeDecl) receive(v visitor)          { v.visitTypeDecl(x) }
func (x *constName) receive(v visitor)         { v.visitConstName(x) }
func (x *constLtrl) receive(v visitor)         { v.visitConstLtrl(x) }
func (x *constUnsafeSizeof) receive(v visitor) { v.visitConstUnsafeSizeof(x) }
func (x *typeName) receive(v visitor)          { v.visitTypeName(x) }
func (x *typeMap) receive(v visitor)           { v.visitTypeMap(x) }
func (x *typeBasic) receive(v visitor)         { v.visitTypeBasic(x) }
func (x *typeArray) receive(v visitor)         { v.visitTypeArray(x) }
func (x *typeSlice) receive(v visitor)         { v.visitTypeSlice(x) }
func (x *typePointer) receive(v visitor)       { v.visitTypePointer(x) }
