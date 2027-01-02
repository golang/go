// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Package validate validates type-checked packages.
package validate

import (
	"cmd/compile/internal/types2"
	"fmt"
)

// Violation describes a single type-checker invariant violation.
type Violation struct {
	ID  string // stable identifier for the violated invariant
	Err error  // details of the specific violation
}

// CheckInvariants verifies structural well-formedness and consistency of
// a type-checked package and its recorded type information:
//  1. No Object has a nil Type().
//  2. Every *Func object dynamically has a *Signature type.
//  3. No compound type component (Pointer.Elem, Slice.Elem, Array.Elem,
//     Map.Key, Map.Elem, Chan.Elem, Struct.Field, Tuple.At, Interface.Method,
//     Interface.EmbeddedType, TypeParam.Constraint, Union.Term) is nil
//     (empty Signature.Params and Results are canonically nil *Tuples).
//  4. Accessor methods (Underlying, Rhs, Constraint, Unalias) never panic.
//  5. Typ[Invalid] is never published for typed objects (*Var, *Const, *TypeName,
//     *Func) or non-builtin expression types unless the package reported an error.
//     (Non-typed objects like *PkgName, *Builtin, and *Label, and built-in
//     expressions, have Typ[Invalid] by specification).
func CheckInvariants(pkg *types2.Package, info *types2.Info, hasErrors bool) []Violation {
	v := &validator{
		pkg:       pkg,
		info:      info,
		hasErrors: hasErrors,
		seenTypes: make(map[types2.Type]bool),
		seenObjs:  make(map[types2.Object]bool),
	}
	if pkg != nil {
		v.checkScope(pkg.Scope(), "pkg.Scope()")
	}
	v.checkInfo(info)
	return v.violations
}

type validator struct {
	pkg        *types2.Package
	info       *types2.Info
	hasErrors  bool
	seenTypes  map[types2.Type]bool
	seenObjs   map[types2.Object]bool
	violations []Violation
}

func (v *validator) errorf(id, format string, args ...any) {
	v.violations = append(v.violations, Violation{
		ID:  id,
		Err: fmt.Errorf(format, args...),
	})
}

func (v *validator) checkScope(s *types2.Scope, where string) {
	if s == nil {
		return
	}
	for _, name := range s.Names() {
		obj := s.Lookup(name)
		v.checkObject(obj, fmt.Sprintf("%s.Lookup(%q)", where, name))
	}
	for i := 0; i < s.NumChildren(); i++ {
		v.checkScope(s.Child(i), fmt.Sprintf("%s.Child(%d)", where, i))
	}
}

func (v *validator) checkInfo(info *types2.Info) {
	if info == nil {
		return
	}
	for ident, obj := range info.Defs {
		if obj != nil {
			v.checkObject(obj, fmt.Sprintf("Info.Defs[%s]", ident.Value))
		}
	}
	for ident, obj := range info.Uses {
		if obj != nil {
			v.checkObject(obj, fmt.Sprintf("Info.Uses[%s]", ident.Value))
		}
	}
	for node, obj := range info.Implicits {
		if obj != nil {
			v.checkObject(obj, fmt.Sprintf("Info.Implicits[%T]", node))
		}
	}
	for _, s := range info.Scopes {
		v.checkScope(s, "Info.Scopes")
	}
	for expr, tv := range info.Types {
		if tv.Type == nil {
			v.errorf("nil-expr-type", "Info.Types[%v] has nil Type", expr)
		} else if !tv.IsBuiltin() {
			v.checkType(tv.Type, fmt.Sprintf("Info.Types[%v]", expr))
		}
	}
}

func (v *validator) checkObject(obj types2.Object, where string) {
	if obj == nil || v.seenObjs[obj] {
		return
	}
	v.seenObjs[obj] = true

	// Invariant 1: obj.Type() must never be nil.
	typ := obj.Type()
	if typ == nil {
		v.errorf("nil-obj-type", "object %q (%T) at %v has nil Type() in %s", obj.Name(), obj, obj.Pos(), where)
		return
	}

	// Invariant 2: Func.Type() must dynamically be a *Signature.
	if fn, ok := obj.(*types2.Func); ok {
		if _, ok := typ.(*types2.Signature); !ok {
			v.errorf("func-non-signature", "func %s has type %T, want *Signature in %s", fn.Name(), typ, where)
		}
	}

	// PkgName, Builtin, and Label don't have a Go type; their Type()
	// is defined as Typ[Invalid] by specification.
	switch obj.(type) {
	case *types2.PkgName, *types2.Builtin, *types2.Label:
		return
	}

	v.checkType(typ, fmt.Sprintf("object %s", obj.Name()))
}

func (v *validator) checkType(typ types2.Type, where string) {
	if typ == nil {
		v.errorf("nil-type", "nil Type encountered at %s", where)
		return
	}
	if v.seenTypes[typ] {
		return
	}
	v.seenTypes[typ] = true

	// Safe Underlying() call: must never panic.
	var under types2.Type
	func() {
		defer func() {
			if r := recover(); r != nil {
				v.errorf("panic-underlying", "panic calling Underlying() on %T at %s: %v", typ, where, r)
			}
		}()
		under = typ.Underlying()
	}()
	if under == nil {
		v.errorf("nil-underlying", "type %T at %s has nil Underlying()", typ, where)
	}

	switch t := typ.(type) {
	case *types2.Basic:
		// Invariant: Typ[Invalid] is never published without a reported error.
		if t == types2.Typ[types2.Invalid] && !v.hasErrors {
			v.errorf("invalid-without-error", "Typ[Invalid] published at %s without reported package errors", where)
		}

	case *types2.Pointer:
		if t.Elem() == nil {
			v.errorf("nil-pointer-elem", "Pointer at %s has nil Elem()", where)
		} else {
			v.checkType(t.Elem(), where+".Elem()")
		}

	case *types2.Array:
		if t.Elem() == nil {
			v.errorf("nil-array-elem", "Array at %s has nil Elem()", where)
		} else {
			v.checkType(t.Elem(), where+".Elem()")
		}

	case *types2.Slice:
		if t.Elem() == nil {
			v.errorf("nil-slice-elem", "Slice at %s has nil Elem()", where)
		} else {
			v.checkType(t.Elem(), where+".Elem()")
		}

	case *types2.Map:
		if t.Key() == nil {
			v.errorf("nil-map-key", "Map at %s has nil Key()", where)
		} else {
			v.checkType(t.Key(), where+".Key()")
		}
		if t.Elem() == nil {
			v.errorf("nil-map-elem", "Map at %s has nil Elem()", where)
		} else {
			v.checkType(t.Elem(), where+".Elem()")
		}

	case *types2.Chan:
		if t.Elem() == nil {
			v.errorf("nil-chan-elem", "Chan at %s has nil Elem()", where)
		} else {
			v.checkType(t.Elem(), where+".Elem()")
		}

	case *types2.Struct:
		for i := 0; i < t.NumFields(); i++ {
			f := t.Field(i)
			if f == nil {
				v.errorf("nil-struct-field", "Struct at %s has nil Field(%d)", where, i)
			} else {
				v.checkObject(f, fmt.Sprintf("%s.Field(%d:%s)", where, i, f.Name()))
			}
		}

	case *types2.Tuple:
		for i := 0; i < t.Len(); i++ {
			elem := t.At(i)
			if elem == nil {
				v.errorf("nil-tuple-elem", "Tuple at %s has nil At(%d)", where, i)
			} else {
				v.checkObject(elem, fmt.Sprintf("%s.At(%d)", where, i))
			}
		}

	case *types2.Signature:
		if recv := t.Recv(); recv != nil {
			v.checkObject(recv, where+".Recv()")
		}
		if params := t.Params(); params != nil {
			v.checkType(params, where+".Params()")
		}
		if results := t.Results(); results != nil {
			v.checkType(results, where+".Results()")
		}
		v.checkTypeParamList(t.TypeParams(), where+".TypeParams()")
		v.checkTypeParamList(t.RecvTypeParams(), where+".RecvTypeParams()")

	case *types2.Interface:
		for i := 0; i < t.NumMethods(); i++ {
			m := t.Method(i)
			if m == nil {
				v.errorf("nil-interface-method", "Interface at %s has nil Method(%d)", where, i)
			} else {
				v.checkObject(m, fmt.Sprintf("%s.Method(%s)", where, m.Name()))
			}
		}
		for i := 0; i < t.NumEmbeddeds(); i++ {
			emb := t.EmbeddedType(i)
			if emb == nil {
				v.errorf("nil-interface-embedded", "Interface at %s has nil EmbeddedType(%d)", where, i)
			} else {
				v.checkType(emb, fmt.Sprintf("%s.EmbeddedType(%d)", where, i))
			}
		}

	case *types2.Named:
		if t.Obj() == nil {
			v.errorf("nil-named-obj", "Named at %s has nil Obj()", where)
		} else {
			v.checkObject(t.Obj(), where+".Obj()")
		}
		if targs := t.TypeArgs(); targs != nil {
			for i := 0; i < targs.Len(); i++ {
				v.checkType(targs.At(i), fmt.Sprintf("%s.TypeArgs(%d)", where, i))
			}
		}
		// Only check methods on origin types. On instantiated types (t.Origin() != t),
		// methods are lazily expanded from the origin; eagerly traversing methods of
		// instantiated types whose methods return further generic instances (e.g.
		// func (List[E]) Map[F any](...) List[F]) leads to infinite recursive method
		// instantiation.
		if t.Origin() == t {
			for i := 0; i < t.NumMethods(); i++ {
				m := t.Method(i)
				if m == nil {
					v.errorf("nil-named-method", "Named at %s has nil Method(%d)", where, i)
				} else {
					v.checkObject(m, fmt.Sprintf("%s.Method(%s)", where, m.Name()))
				}
			}
		}

	case *types2.Alias:
		func() {
			defer func() {
				if r := recover(); r != nil {
					v.errorf("panic-alias-rhs", "panic calling Rhs() on Alias at %s: %v", where, r)
				}
			}()
			rhs := t.Rhs()
			if rhs == nil {
				v.errorf("nil-alias-rhs", "Alias at %s has nil Rhs()", where)
			} else {
				v.checkType(rhs, where+".Rhs()")
			}
		}()
		func() {
			defer func() {
				if r := recover(); r != nil {
					v.errorf("panic-unalias", "panic calling Unalias() on Alias at %s: %v", where, r)
				}
			}()
			if actual := types2.Unalias(t); actual == nil {
				v.errorf("nil-unalias", "Unalias() returned nil on Alias at %s", where)
			}
		}()

	case *types2.TypeParam:
		func() {
			defer func() {
				if r := recover(); r != nil {
					v.errorf("panic-typeparam-constraint", "panic calling Constraint() on TypeParam at %s: %v", where, r)
				}
			}()
			c := t.Constraint()
			if c == nil {
				v.errorf("nil-typeparam-constraint", "TypeParam at %s has nil Constraint()", where)
			} else {
				v.checkType(c, where+".Constraint()")
			}
		}()
		if t.Obj() == nil {
			v.errorf("nil-typeparam-obj", "TypeParam at %s has nil Obj()", where)
		} else {
			v.checkObject(t.Obj(), where+".Obj()")
		}

	case *types2.Union:
		for i := 0; i < t.Len(); i++ {
			term := t.Term(i)
			if term == nil || term.Type() == nil {
				v.errorf("nil-union-term", "Union at %s has nil term at %d", where, i)
			} else {
				v.checkType(term.Type(), fmt.Sprintf("%s.Term(%d)", where, i))
			}
		}
	}
}

func (v *validator) checkTypeParamList(tparams *types2.TypeParamList, where string) {
	if tparams == nil {
		return
	}
	for i := 0; i < tparams.Len(); i++ {
		tp := tparams.At(i)
		if tp == nil {
			v.errorf("nil-typeparam", "%s at index %d is nil", where, i)
		} else {
			v.checkType(tp, fmt.Sprintf("%s.At(%d)", where, i))
		}
	}
}
