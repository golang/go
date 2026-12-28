// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package types2

import (
	"cmd/compile/internal/syntax"
	"go/constant"
	. "internal/types/errors"
)

func isLogosLayoutName(name string) bool {
	switch name {
	case "SizeOf", "AlignOf", "HasPointers", "HasUnexported", "Len":
		return true
	}
	return false
}

func (check *Checker) logosLayoutCall(x *operand, call *syntax.CallExpr, fname string) bool {
	if !check.logosComptimePosition() {
		return false
	}
	idx, ok := call.Fun.(*syntax.IndexExpr)
	if !ok || len(call.ArgList) != 0 {
		return false
	}
	if check.conf.Logos {
		syntax.LogosTypeArguments(idx)
	}
	targs := syntax.UnpackListExpr(idx.Index)
	if len(targs) != 1 {
		return false
	}
	targ := check.varType(targs[0])
	x.expr = call
	if !isValid(targ) {
		x.invalidate()
		return true
	}
	if fname == "Len" && !logosComptimeUnknown(targ) {
		return check.logosLenCall(x, targs[0], targ)
	}
	if !check.hasVarSize(targ) && !logosComptimeStoresPending(targ) {
		if fname == "SizeOf" {
			if size := check.conf.sizeof(targ); size < 0 {
				check.errorf(x, TypeTooLarge, "%s is too large", targs[0])
				return true
			}
		}
		x.mode_ = constant_
		x.typ_ = logosLayoutConstantType(fname)
		x.val = check.logosLayoutFolded(targ, fname)
		return true
	}
	if check.logosPred.depth > 0 {
		if check.logosPred.calls == nil {
			check.logosPred.calls = make(map[*syntax.CallExpr]bool)
		}
		check.logosPred.calls[call] = true
		x.mode_ = value
		x.typ_ = logosLayoutDeclaredType(fname)
		return true
	}
	x.mode_ = constant_
	x.typ_ = logosLayoutConstantType(fname)
	x.val = logosLayoutPlaceholder(fname)
	return true
}

func (check *Checker) logosComptimePosition() bool {
	if check.logosPred.depth > 0 || check.logosFieldBind != nil || check.logosCtSubst != nil {
		return true
	}
	return check.logosComptimeInGeneric()
}

func logosLayoutPlaceholder(fname string) constant.Value {
	return constant.MakeUnknown()
}

func (check *Checker) logosLayoutFolded(targ Type, fname string) constant.Value {
	switch fname {
	case "HasPointers":
		return constant.MakeBool(LogosHasPointers(targ))
	case "HasUnexported":
		return constant.MakeBool(LogosHasUnexported(targ))
	case "SizeOf":
		return constant.MakeInt64(check.conf.sizeof(targ))
	}
	return constant.MakeInt64(check.conf.alignof(targ))
}

func logosLayoutDeclaredType(fname string) Type {
	if fname == "HasPointers" || fname == "HasUnexported" {
		return Typ[Bool]
	}
	return Typ[Int]
}

func logosLayoutConstantType(fname string) Type {
	if fname == "HasPointers" || fname == "HasUnexported" {
		return Typ[UntypedBool]
	}
	return Typ[UntypedInt]
}

func LogosHasPointers(t Type) bool {
	switch u := Unalias(t).Underlying().(type) {
	case *Basic:
		return u.kind == UnsafePointer || u.Info()&IsString != 0
	case *Pointer, *Slice, *Map, *Chan, *Signature, *Interface:
		return true
	case *ConstView:
		return LogosHasPointers(u.Elem)
	case *ReadonlyDescendants:
		return LogosHasPointers(u.Elem)
	case *Option:
		return LogosHasPointers(u.Elem)
	case *LogosTuple:
		return LogosHasPointers(u.under)
	case *Array:
		return u.Len() > 0 && LogosHasPointers(u.Elem())
	case *Struct:
		for i := range u.NumFields() {
			if LogosHasPointers(u.Field(i).Type()) {
				return true
			}
		}
	}
	return false
}

// LogosHasUnexported reports whether the layout of t holds a field that
// comptime field iteration cannot project: any unexported field,
// including a blank field, in a struct or array element at any depth.
// Slice, map, pointer, and interface elements are separate values with
// their own instantiations, so they do not count toward the container.
func LogosHasUnexported(t Type) bool {
	switch u := Unalias(t).Underlying().(type) {
	case *ConstView:
		return LogosHasUnexported(u.Elem)
	case *ReadonlyDescendants:
		return LogosHasUnexported(u.Elem)
	case *Option:
		return LogosHasUnexported(u.Elem)
	case *LogosTuple:
		return LogosHasUnexported(u.under)
	case *Array:
		return u.Len() > 0 && LogosHasUnexported(u.Elem())
	case *Struct:
		for i := range u.NumFields() {
			if f := u.Field(i); !f.Exported() || LogosHasUnexported(f.Type()) {
				return true
			}
		}
	}
	return false
}
