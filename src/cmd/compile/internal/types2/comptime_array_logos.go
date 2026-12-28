// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package types2

import (
	"cmd/compile/internal/syntax"
	"go/constant"
	. "internal/types/errors"
	"slices"
)

// LoGo/s comptime array introspection (SPEC Sec 2.5, T-205):
// comptime.IsArray[T]() is a const-if predicate, comptime.Len[T]() a
// layout constant, and comptime.Elem[T] a type form. All three see T
// through the const-view and read-only-descendant wrappers that
// comptime.IsStruct sees through.

// logosPendingArrayLen marks an array type whose length expression evaluated
// to a dependent constant.Unknown during comptime generic declaration
// checking, deferring concrete length and index bounds checks until
// specialization while remaining distinct from an invalid/open -1 length.
const logosPendingArrayLen = -2

// logosComptimeArray returns the array type that comptime.IsArray,
// comptime.Len and comptime.Elem see in t, or nil when t is not an
// array under those wrappers.
func logosComptimeArray(t Type) *Array {
	for {
		switch u := Unalias(t).Underlying().(type) {
		case *ConstView:
			t = u.Elem
		case *ReadonlyDescendants:
			t = u.Elem
		default:
			a, _ := u.(*Array)
			return a
		}
	}
}

// logosComptimeElemSel reports whether e is the selector comptime.Elem:
// its package name resolves to the comptime package. A dot import of
// comptime is rejected (logosComptimeDotImport), so each use of Elem is
// such a selector.
func (check *Checker) logosComptimeElemSel(e syntax.Expr) (*syntax.SelectorExpr, *PkgName, bool) {
	sel, ok := e.(*syntax.SelectorExpr)
	if !ok || sel.Sel.Value != "Elem" {
		return nil, nil, false
	}
	name, ok := sel.X.(*syntax.Name)
	if !ok {
		return nil, nil, false
	}
	_, obj := check.lookupScope(name.Value)
	pn, ok := obj.(*PkgName)
	if !ok || pn.Imported() != logosComptimePkg {
		return nil, nil, false
	}
	return sel, pn, true
}

// logosComptimeElemType answers comptime.Elem[X] in type position. In a
// comptime position it names the element type of the array X, the type
// of v[i] for a value v of type X. While X is unknown to this check (see
// logosComptimeUnknown), the element type is the pending instance
// comptime.Elem[X]: it behaves like any, and introspection over it, or
// over a type that stores it, waits for the instantiation or the field.
// A known array keeps its element as it is, so [1]comptime.Elem[T]
// projects to the pending comptime.Elem[T] and [1][2]comptime.Elem[T] to
// the known shape [2]comptime.Elem[T].
func (check *Checker) logosComptimeElemType(e *syntax.IndexExpr) (Type, bool) {
	if !check.conf.Logos {
		return nil, false
	}
	sel, pn, ok := check.logosComptimeElemSel(e.X)
	if !ok {
		return nil, false
	}
	check.recordUse(sel.X.(*syntax.Name), pn)
	check.usedPkgNames[pn] = true
	check.recordUse(sel.Sel, check.logosComptimeObj("Elem"))
	if !check.logosComptimePosition() {
		check.error(syntax.StartPos(e), InvalidPkgUse, "[comptime::runtime_use] comptime.Elem is compile-time only")
		return Typ[Invalid], true
	}
	syntax.LogosTypeArguments(e)
	targs := syntax.UnpackListExpr(e.Index)
	if len(targs) != 1 {
		check.errorf(e.Index, WrongTypeArgCount, "comptime.Elem takes exactly one type argument, have %d", len(targs))
		return Typ[Invalid], true
	}
	targ := check.varType(targs[0])
	switch {
	case !isValid(targ):
		return Typ[Invalid], true
	case logosComptimeUnknown(targ):
		return check.instance(e.Pos(), logosComptimeElem, []Type{targ}, nil, check.context()), true
	}
	a := logosComptimeArray(targ)
	if a == nil {
		check.errorf(targs[0], InvalidTypeArg, "[comptime::not_array] comptime.Elem needs an array type, have %s", targ)
		return Typ[Invalid], true
	}
	return logosReadonlyProject(targ, a.Elem(), false), true
}

// logosLenCall folds comptime.Len[X]() for an array X whose shape this
// check knows. The length does not depend on the element type, so [2]T
// folds to 2 while T is still a type parameter.
func (check *Checker) logosLenCall(x *operand, targExpr syntax.Expr, targ Type) bool {
	a := logosComptimeArray(targ)
	if a == nil {
		check.errorf(targExpr, InvalidTypeArg, "[comptime::not_array] comptime.Len needs an array type, have %s", targ)
		x.invalidate()
		return true
	}
	x.mode_ = constant_
	x.typ_ = Typ[UntypedInt]
	if a.Len() == logosPendingArrayLen {
		x.val = constant.MakeUnknown()
	} else {
		x.val = constant.MakeInt64(a.Len())
	}
	return true
}

// logosComptimePending reports whether n stands for a type that this
// check does not know yet. Each named interface type of the comptime
// package does: an instance of comptime.Elem, made over a type
// parameter or another pending form, and the unbound f.Type of a const
// for (LogosConstFor.pendingType). Both behave like any.
func logosComptimePending(n *Named) bool {
	pkg := n.obj.pkg
	return pkg != nil && pkg == logosComptimePkg && IsInterface(n)
}

// logosComptimePendingType reports whether t is a pending comptime form.
func logosComptimePendingType(t Type) bool {
	n, ok := Unalias(t).(*Named)
	return ok && logosComptimePending(n)
}

// logosComptimeUnknown reports whether a comptime predicate, Len, or
// Elem over t waits for the instantiation or the field: through
// aliases, the wrappers the predicates see through (const views,
// read-only descendants, and options), and the declarations of defined
// and instantiated types, t is a type parameter or a pending comptime
// form. A defined type is seen through its declaration because its
// underlying type no longer names the pending form it was declared
// from. A known array shape around such a form is known.
func logosComptimeUnknown(t Type) bool {
	var seen []*Named
	for {
		switch u := Unalias(t).(type) {
		case *ConstView:
			t = u.Elem
		case *ReadonlyDescendants:
			t = u.Elem
		case *Option:
			t = u.Elem
		case *TypeParam:
			return true
		case *Named:
			if logosComptimePending(u) {
				return true
			}
			if slices.Contains(seen, u) {
				return false
			}
			seen = append(seen, u)
			if t = u.unpack().rhs(); t == nil {
				return false
			}
		default:
			return false
		}
	}
}

// logosComptimeStoresPending reports whether the storage of t holds a
// pending comptime form, so that its size, alignment, pointer and
// unexported-field facts, and its fields are not known until the
// instantiation or the field. An array element, a struct or tuple
// field, an option payload, a const view, and a read-only view are
// stored inline, and a defined or instantiated type stores what its
// declaration names. A pointer, slice, map, channel, function, or
// interface holds only a reference, so its layout does not depend on
// the element. A type parameter alone does not count: hasVarSize
// answers for it, and a const for over a struct that stores one still
// iterates its known fields.
func logosComptimeStoresPending(t Type) bool {
	return logosStoresPending(t, nil)
}

func logosStoresPending(t Type, seen []*Named) bool {
	switch u := Unalias(t).(type) {
	case *Named:
		if logosComptimePending(u) {
			return true
		}
		if slices.Contains(seen, u) {
			return false
		}
		rhs := u.unpack().rhs()
		return rhs != nil && logosStoresPending(rhs, append(seen, u))
	case *Array:
		return u.len == logosPendingArrayLen || logosStoresPending(u.elem, seen)
	case *Struct:
		for _, f := range u.fields {
			if logosStoresPending(f.typ, seen) {
				return true
			}
		}
	case *Option:
		return logosStoresPending(u.Elem, seen)
	case *ConstView:
		return logosStoresPending(u.Elem, seen)
	case *ReadonlyDescendants:
		return logosStoresPending(u.Elem, seen)
	case *LogosTuple:
		return logosStoresPending(u.Underlying(), seen)
	}
	return false
}
