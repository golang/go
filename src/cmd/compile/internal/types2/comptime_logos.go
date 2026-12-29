// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package types2

import (
	"cmd/compile/internal/syntax"
	. "internal/types/errors"
	"sync"
)

var (
	logosComptimeOnce sync.Once
	logosComptimePkg  *Package
	logosComptimeAny  Type
	// logosComptimeElem is the generic comptime.Elem. A known array
	// answers comptime.Elem with its element; an instance of this type
	// stands for the element while the array is still unknown.
	logosComptimeElem *Named
)

func logosComptimePackage() *Package {
	logosComptimeOnce.Do(func() {
		pkg := NewPackage("comptime", "comptime")
		logosComptimeAny = universeAny.Type()

		tagName := NewTypeName(nopos, pkg, "StructTag", nil)
		tagNamed := NewNamed(tagName, Typ[String], nil)
		tagNamed.AddMethod(NewFunc(nopos, pkg, "Get", NewSignatureType(
			NewVar(nopos, pkg, "", tagNamed),
			nil, nil,
			NewTuple(NewVar(nopos, pkg, "k", Typ[String])),
			NewTuple(NewVar(nopos, pkg, "", Typ[String])),
			false,
		)))
		pkg.Scope().Insert(tagName)

		typeName := NewTypeName(nopos, pkg, "Type", nil)
		typeNamed := NewNamed(typeName, NewStruct(nil, nil), nil)
		pkg.Scope().Insert(typeName)

		fieldName := NewTypeName(nopos, pkg, "Field", nil)
		fieldNamed := NewNamed(fieldName, NewStruct([]*Var{
			NewField(nopos, pkg, "Name", Typ[String], false),
			NewField(nopos, pkg, "Index", Typ[Int], false),
			NewField(nopos, pkg, "Type", typeNamed, false),
			NewField(nopos, pkg, "Tag", tagNamed, false),
			NewField(nopos, pkg, "Exported", Typ[Bool], false),
		}, nil), nil)
		pkg.Scope().Insert(fieldName)

		elemName := NewTypeName(nopos, pkg, "Elem", nil)
		elemNamed := NewNamed(elemName, logosComptimeAny.Underlying(), nil)
		elemNamed.SetTypeParams([]*TypeParam{NewTypeParam(NewTypeName(nopos, nil, "T", nil), logosComptimeAny)})
		pkg.Scope().Insert(elemName)
		logosComptimeElem = elemNamed

		addGeneric := func(name string, tparam string, params, results *Tuple) {
			tname := NewTypeName(nopos, nil, tparam, nil)
			tp := NewTypeParam(tname, logosComptimeAny)
			fn := NewFunc(nopos, pkg, name, NewSignatureType(nil, nil, []*TypeParam{tp}, params, results, false))
			pkg.Scope().Insert(fn)
		}
		addGeneric2 := func(name, tparam1, tparam2 string, params, results *Tuple) {
			tp1 := NewTypeParam(NewTypeName(nopos, nil, tparam1, nil), logosComptimeAny)
			tp2 := NewTypeParam(NewTypeName(nopos, nil, tparam2, nil), logosComptimeAny)
			fn := NewFunc(nopos, pkg, name, NewSignatureType(nil, nil, []*TypeParam{tp1, tp2}, params, results, false))
			pkg.Scope().Insert(fn)
		}
		fieldSlice := NewSlice(fieldNamed)
		addGeneric("Fields", "T", NewTuple(), NewTuple(NewVar(nopos, pkg, "", fieldSlice)))
		addGeneric("IsStruct", "T", NewTuple(), NewTuple(NewVar(nopos, pkg, "", Typ[Bool])))
		addGeneric("IsArray", "T", NewTuple(), NewTuple(NewVar(nopos, pkg, "", Typ[Bool])))
		addGeneric("Len", "T", NewTuple(), NewTuple(NewVar(nopos, pkg, "", Typ[Int])))
		addGeneric("IsInterface", "T", NewTuple(), NewTuple(NewVar(nopos, pkg, "", Typ[Bool])))
		addGeneric("IsPointer", "T", NewTuple(), NewTuple(NewVar(nopos, pkg, "", Typ[Bool])))
		addGeneric("IsSlice", "T", NewTuple(), NewTuple(NewVar(nopos, pkg, "", Typ[Bool])))
		addGeneric("IsMap", "T", NewTuple(), NewTuple(NewVar(nopos, pkg, "", Typ[Bool])))
		addGeneric("IsChan", "T", NewTuple(), NewTuple(NewVar(nopos, pkg, "", Typ[Bool])))
		addGeneric("IsFunc", "T", NewTuple(), NewTuple(NewVar(nopos, pkg, "", Typ[Bool])))
		addGeneric("IsBasic", "T", NewTuple(), NewTuple(NewVar(nopos, pkg, "", Typ[Bool])))
		addGeneric("SizeOf", "T", NewTuple(), NewTuple(NewVar(nopos, pkg, "", Typ[Int])))
		addGeneric("AlignOf", "T", NewTuple(), NewTuple(NewVar(nopos, pkg, "", Typ[Int])))
		addGeneric("HasPointers", "T", NewTuple(), NewTuple(NewVar(nopos, pkg, "", Typ[Bool])))
		addGeneric("HasUnexported", "T", NewTuple(), NewTuple(NewVar(nopos, pkg, "", Typ[Bool])))
		addGeneric("TypeName", "T", NewTuple(), NewTuple(NewVar(nopos, pkg, "", Typ[String])))
		addGeneric("TypeString", "T", NewTuple(), NewTuple(NewVar(nopos, pkg, "", Typ[String])))
		addGeneric("PkgPath", "T", NewTuple(), NewTuple(NewVar(nopos, pkg, "", Typ[String])))
		addGeneric("KindString", "T", NewTuple(), NewTuple(NewVar(nopos, pkg, "", Typ[String])))
		addGeneric("Comparable", "T", NewTuple(), NewTuple(NewVar(nopos, pkg, "", Typ[Bool])))
		addGeneric("NumField", "T", NewTuple(), NewTuple(NewVar(nopos, pkg, "", Typ[Int])))
		addGeneric("Bits", "T", NewTuple(), NewTuple(NewVar(nopos, pkg, "", Typ[Int])))
		addGeneric2("Implements", "T", "I", NewTuple(), NewTuple(NewVar(nopos, pkg, "", Typ[Bool])))
		addGeneric2("AssignableTo", "T", "U", NewTuple(), NewTuple(NewVar(nopos, pkg, "", Typ[Bool])))
		addGeneric2("ConvertibleTo", "T", "U", NewTuple(), NewTuple(NewVar(nopos, pkg, "", Typ[Bool])))
		addGeneric("TypeOf", "X", NewTuple(), NewTuple(NewVar(nopos, pkg, "", typeNamed)))
		pkg.Scope().Insert(NewFunc(nopos, pkg, "Error", NewSignatureType(
			nil, nil, nil,
			NewTuple(NewVar(nopos, pkg, "msg", Typ[String])),
			NewTuple(),
			false,
		)))

		logosEnsureComptimeViewAs(pkg)
		pkg.MarkComplete()
		logosComptimePkg = pkg
	})
	return logosComptimePkg
}

func logosComptimeEnsure(imp *Package) {
	for _, name := range []string{
		"StructTag", "Type", "Field", "Fields", "Elem",
		"IsStruct", "IsArray", "IsInterface", "IsPointer", "IsSlice", "IsMap",
		"IsChan", "IsFunc", "IsBasic",
		"Len", "SizeOf", "AlignOf", "HasPointers", "HasUnexported",
		"TypeName", "TypeString", "PkgPath", "KindString",
		"Comparable", "NumField", "Bits",
		"Implements", "AssignableTo", "ConvertibleTo",
		"TypeOf", "Error",
	} {
		if imp.Scope().Lookup(name) == nil {
			full := logosComptimePackage()
			if obj := full.Scope().Lookup(name); obj != nil {
				imp.Scope().Insert(obj)
			}
		}
	}
	logosEnsureComptimeViewAs(imp)
}

func (check *Checker) logosComptimeImport(pimp **Package, path, dir string) {
	if path != "comptime" || !check.conf.Logos {
		return
	}
	key := importKey{path, dir}
	if imp := check.impMap[key]; imp != nil {
		logosComptimeEnsure(imp)
		*pimp = imp
		return
	}
	imp := logosComptimePackage()
	logosComptimeEnsure(imp)
	check.impMap[key] = imp
	if check.pkgPathMap != nil {
		check.markImports(imp)
	}
	*pimp = imp
}

// logosComptimeDotImport rejects a dot import of the comptime package.
// The checker and the lowering find each intrinsic through the package
// name that qualifies it, so every use must name the package.
func (check *Checker) logosComptimeDotImport(path string, local *syntax.Name) bool {
	if path != "comptime" || !check.conf.Logos || local.Value != "." {
		return false
	}
	check.error(local, InvalidPkgUse, `[comptime::dot_import] cannot dot-import "comptime"; import it by name`)
	return true
}

func logosComptimeFunc(obj Object) (string, bool) {
	fn, ok := obj.(*Func)
	if !ok || fn.Pkg() != logosComptimePkg {
		return "", false
	}
	return fn.Name(), true
}

func (check *Checker) logosComptimeQualifier(e syntax.Expr) (*syntax.SelectorExpr, string, bool) {
	call, ok := e.(*syntax.CallExpr)
	if !ok {
		return nil, "", false
	}
	fun := call.Fun
	if idx, ok := fun.(*syntax.IndexExpr); ok {
		fun = idx.X
	}
	sel, ok := fun.(*syntax.SelectorExpr)
	if !ok {
		return nil, "", false
	}
	name, ok := sel.X.(*syntax.Name)
	if !ok {
		return nil, "", false
	}
	_, obj := check.lookupScope(name.Value)
	pn, ok := obj.(*PkgName)
	if !ok || pn.Imported() != logosComptimePkg {
		return nil, "", false
	}
	return sel, sel.Sel.Value, true
}
