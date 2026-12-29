// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package types2

import (
	"cmd/compile/internal/syntax"
	"go/constant"
	. "internal/types/errors"
	"slices"
	"strconv"
	"strings"
)

func isLogosTypeKindPred(name string) bool {
	switch name {
	case "IsStruct", "IsArray", "IsInterface", "IsPointer", "IsSlice", "IsMap",
		"IsChan", "IsFunc", "IsBasic":
		return true
	}
	return false
}

func isLogosMetaName(name string) bool {
	switch name {
	case "TypeName", "TypeString", "PkgPath", "KindString",
		"Comparable", "NumField", "Bits",
		"Implements", "AssignableTo", "ConvertibleTo":
		return true
	}
	return false
}

func isLogosMeta2Name(name string) bool {
	switch name {
	case "Implements", "AssignableTo", "ConvertibleTo":
		return true
	}
	return false
}

// logosKeepComptimeIntVal preserves the original pre-conversion constant.Int
// recorded on an integer-valued comptime intrinsic call (NumField, Bits, Len,
// SizeOf, AlignOf) when contextual assignment converts the operand to float or
// complex, so comptime instance and const-for reducers emit the exact integer literal.
func (check *Checker) logosKeepComptimeIntVal(e syntax.Expr, newVal constant.Value) bool {
	if !check.conf.Logos || e == nil || newVal == nil || newVal.Kind() == constant.Int || newVal.Kind() == constant.Unknown {
		return false
	}
	if check.Info == nil || check.Info.Uses == nil {
		return false
	}
	call, ok := syntax.Unparen(e).(*syntax.CallExpr)
	if !ok {
		return false
	}
	fun := syntax.Unparen(call.Fun)
	if idx, ok := fun.(*syntax.IndexExpr); ok {
		fun = syntax.Unparen(idx.X)
	}
	sel, ok := fun.(*syntax.SelectorExpr)
	if !ok || sel.Sel == nil {
		return false
	}
	switch sel.Sel.Value {
	case "NumField", "Bits", "Len", "SizeOf", "AlignOf":
	default:
		return false
	}
	qn, ok := sel.X.(*syntax.Name)
	if !ok {
		return false
	}
	pn, ok := check.Info.Uses[qn].(*PkgName)
	return ok && pn.Imported() != nil && pn.Imported().Path() == "comptime"
}

func logosPeelComptimeView(t Type) Type {
	for {
		switch u := Unalias(t).(type) {
		case *ConstView:
			t = u.Elem
		case *ReadonlyDescendants:
			t = u.Elem
		default:
			return u
		}
	}
}

func logosPeelComptimeUnder(t Type) Type {
	for {
		switch u := Unalias(t).Underlying().(type) {
		case *ConstView:
			t = u.Elem
		case *ReadonlyDescendants:
			t = u.Elem
		default:
			return u
		}
	}
}

func logosComptimePointer(t Type) bool {
	_, ok := logosPeelComptimeUnder(t).(*Pointer)
	return ok
}

func logosComptimeSlice(t Type) bool {
	_, ok := logosPeelComptimeUnder(t).(*Slice)
	return ok
}

func logosComptimeMap(t Type) bool {
	_, ok := logosPeelComptimeUnder(t).(*Map)
	return ok
}

func logosComptimeChan(t Type) bool {
	_, ok := logosPeelComptimeUnder(t).(*Chan)
	return ok
}

func logosComptimeFuncType(t Type) bool {
	_, ok := logosPeelComptimeUnder(t).(*Signature)
	return ok
}

func logosComptimeBasic(t Type) bool {
	b, ok := logosPeelComptimeUnder(t).(*Basic)
	return ok && b.kind != Invalid && b.Info()&IsUntyped == 0
}

func (check *Checker) logosDeferMetaUnknown(x *operand, call *syntax.CallExpr, fname string) bool {
	if !check.logosComptimePosition() && !check.logosCtDeclCheck {
		return false
	}
	if check.logosPred.depth > 0 {
		if check.logosPred.calls == nil {
			check.logosPred.calls = make(map[*syntax.CallExpr]bool)
		}
		check.logosPred.calls[call] = true
		x.mode_ = value
		x.typ_ = logosMetaDeclaredType(fname)
		return true
	}
	x.mode_ = constant_
	x.typ_ = logosMetaConstantType(fname)
	x.val = logosMetaPlaceholder(fname)
	return true
}

func (check *Checker) logosMetaCall(x *operand, call *syntax.CallExpr, fname string) bool {
	idx, ok := call.Fun.(*syntax.IndexExpr)
	if !ok || len(call.ArgList) != 0 {
		return false
	}
	if check.conf.Logos {
		syntax.LogosTypeArguments(idx)
	}
	targs := syntax.UnpackListExpr(idx.Index)
	if isLogosMeta2Name(fname) {
		if len(targs) != 2 {
			return false
		}
		t1 := check.varType(targs[0])
		t2 := check.varType(targs[1])
		x.expr = call
		if !isValid(t1) || !isValid(t2) {
			x.invalidate()
			return true
		}
		if fname == "Implements" && !check.logosHasUnknownType(t2) {
			iface, isIface := logosRuntimeUnderlying(t2).(*Interface)
			if !isIface || !iface.IsMethodSet() {
				check.errorf(targs[1], InvalidTypeArg, "[comptime::not_interface] comptime.Implements needs an interface type, have %s", t2)
				x.invalidate()
				return true
			}
		}
		if check.logosHasUnknownType(t1) || check.logosHasUnknownType(t2) {
			return check.logosDeferMetaUnknown(x, call, fname)
		}
		val, ok := check.logosMeta2Folded(targs[0], t1, targs[1], t2, fname)
		if !ok {
			x.invalidate()
			return true
		}
		x.mode_ = constant_
		x.typ_ = logosMetaConstantType(fname)
		x.val = val
		return true
	}
	if len(targs) != 1 {
		return false
	}
	targ := check.varType(targs[0])
	x.expr = call
	if !isValid(targ) {
		x.invalidate()
		return true
	}
	if check.logosHasUnknownType(targ) {
		return check.logosDeferMetaUnknown(x, call, fname)
	}
	val, ok := check.logosMetaFolded(targs[0], targ, fname)
	if !ok {
		x.invalidate()
		return true
	}
	x.mode_ = constant_
	x.typ_ = logosMetaConstantType(fname)
	x.val = val
	return true
}

func logosMetaDeclaredType(fname string) Type {
	switch fname {
	case "Comparable", "Implements", "AssignableTo", "ConvertibleTo":
		return Typ[Bool]
	case "NumField", "Bits":
		return Typ[Int]
	default:
		return Typ[String]
	}
}

func logosMetaConstantType(fname string) Type {
	switch fname {
	case "Comparable", "Implements", "AssignableTo", "ConvertibleTo":
		return Typ[UntypedBool]
	case "NumField", "Bits":
		return Typ[UntypedInt]
	default:
		return Typ[UntypedString]
	}
}

func logosMetaPlaceholder(_ string) constant.Value {
	return constant.MakeUnknown()
}

func (check *Checker) logosUnknownConst(v constant.Value) bool {
	return check.conf.Logos && v != nil && v.Kind() == constant.Unknown
}

func (check *Checker) logosMergeUnknownCompare(x, y *operand) bool {
	if !check.conf.Logos || x == nil || y == nil || x.val == nil || y.val == nil {
		return false
	}
	if x.val.Kind() != constant.Unknown && y.val.Kind() != constant.Unknown {
		return false
	}
	x.val = constant.MakeUnknown()
	return true
}

func (check *Checker) logosMergeUnknownMinMax(x, a *operand) bool {
	if !check.conf.Logos || x == nil || a == nil || x.val == nil || a.val == nil {
		return false
	}
	if x.val.Kind() != constant.Unknown && a.val.Kind() != constant.Unknown {
		return false
	}
	x.val = constant.MakeUnknown()
	return true
}

func (check *Checker) logosUnknownArrayLen(x *operand) (int64, bool) {
	if !check.conf.Logos || x == nil || x.mode() != constant_ || x.val == nil || x.val.Kind() != constant.Unknown {
		return 0, false
	}
	if !check.logosComptimePosition() && !check.logosCtDeclCheck {
		return 0, false
	}
	if !isInteger(x.typ()) && x.typ() != Typ[UntypedFloat] {
		return 0, false
	}
	return logosPendingArrayLen, true
}

func (check *Checker) logosBuiltinUnknownLen(dst *constant.Value, v constant.Value) bool {
	if !check.logosUnknownConst(v) {
		return false
	}
	*dst = constant.MakeUnknown()
	return true
}

// LogosComptimeBitsIsFixedWidth reports whether every type permitted by targ
// is a fixed-width numeric type whose reflect.Type.Bits() is architecture-independent.
func LogosComptimeBitsIsFixedWidth(targ Type) bool {
	if targ == nil || !isValid(targ) {
		return false
	}
	return underIs(logosPeelComptimeView(targ), func(u Type) bool {
		if u == nil {
			return false
		}
		b, ok := logosPeelComptimeUnder(u).(*Basic)
		if !ok || b.Info()&IsUntyped != 0 {
			return false
		}
		switch b.kind {
		case Int8, Uint8, Int16, Uint16, Int32, Uint32, Float32, Int64, Uint64, Float64, Complex64, Complex128:
			return true
		}
		return false
	})
}

// LogosComptimeMetaValid reports whether a 1-type-argument metadata rewrite is safe.
// NumField requires a struct or tuple for every permitted type, and Bits requires
// a numeric basic type for every permitted type. Other methods may defer unknown types.
func LogosComptimeMetaValid(fname string, targ Type, caches ...map[Type]bool) bool {
	if targ == nil || !isValid(targ) {
		return false
	}
	switch fname {
	case "NumField":
		return underIs(logosPeelComptimeView(targ), func(u Type) bool {
			if u == nil {
				return false
			}
			switch logosPeelComptimeUnder(u).(type) {
			case *Struct, *LogosTuple:
				return true
			}
			return false
		})
	case "Bits":
		return underIs(logosPeelComptimeView(targ), func(u Type) bool {
			if u == nil {
				return false
			}
			b, ok := logosPeelComptimeUnder(u).(*Basic)
			return ok && b.Info()&(IsInteger|IsFloat|IsComplex) != 0 && b.Info()&IsUntyped == 0
		})
	}
	var cache map[Type]bool
	if len(caches) != 0 {
		cache = caches[0]
	}
	if logosHasUnknownTypeCached(targ, cache) {
		return true
	}
	switch fname {
	case "Comparable", "PkgPath":
		return true
	case "KindString":
		_, ok := logosStaticKindString(targ)
		return ok
	case "TypeString":
		_, ok := logosStaticTypeString(targ)
		return ok
	case "TypeName":
		_, ok := logosStaticTypeName(targ)
		return ok
	}
	return false
}

// LogosComptimeMetaValid2 reports whether a 2-type-argument relational metadata
// rewrite (Implements, AssignableTo, ConvertibleTo) is safe.
func LogosComptimeMetaValid2(fname string, t1, t2 Type, caches ...map[Type]bool) bool {
	if t1 == nil || t2 == nil || !isValid(t1) || !isValid(t2) {
		return false
	}
	if !isLogosMeta2Name(fname) {
		return false
	}
	if logosHasNonMethodSetIface(t1, nil) || logosHasNonMethodSetIface(t2, nil) {
		return false
	}
	if fname == "Implements" {
		okIface := underIs(logosPeelComptimeView(t2), func(u Type) bool {
			if u == nil {
				return false
			}
			iface, ok := logosRuntimeUnderlying(u).(*Interface)
			return ok && iface.IsMethodSet()
		})
		if !okIface {
			return false
		}
	}
	var cache map[Type]bool
	if len(caches) != 0 {
		cache = caches[0]
	}
	if logosHasUnknownTypeCached(t1, cache) || logosHasUnknownTypeCached(t2, cache) {
		return true
	}
	return true
}

// LogosComptimeNumField returns the untyped integer field count of targ
// before any contextual numeric conversion when targ is a concrete struct
// or tuple type.
func LogosComptimeNumField(targ Type) (int64, bool) {
	if targ == nil || !isValid(targ) || logosHasUnknownType(targ) {
		return 0, false
	}
	u := logosPeelComptimeUnder(targ)
	if st, ok := u.(*Struct); ok {
		return int64(st.NumFields()), true
	}
	if tup, ok := u.(*LogosTuple); ok {
		return int64(tup.Len()), true
	}
	return 0, false
}

// LogosComptimeFixedBits returns the architecture-independent bit width of targ
// when targ is a concrete fixed-width numeric type.
func LogosComptimeFixedBits(targ Type) (int64, bool) {
	if targ == nil || !isValid(targ) || logosHasUnknownType(targ) {
		return 0, false
	}
	b, ok := logosPeelComptimeUnder(targ).(*Basic)
	if !ok || b.Info()&IsUntyped != 0 {
		return 0, false
	}
	switch b.kind {
	case Int8, Uint8:
		return 8, true
	case Int16, Uint16:
		return 16, true
	case Int32, Uint32, Float32:
		return 32, true
	case Int64, Uint64, Float64, Complex64:
		return 64, true
	case Complex128:
		return 128, true
	}
	return 0, false
}

func (check *Checker) logosTypeBits(targ Type) (int64, bool) {
	if bits, ok := LogosComptimeFixedBits(targ); ok {
		return bits, true
	}
	b, ok := logosPeelComptimeUnder(targ).(*Basic)
	if !ok || b.Info()&IsUntyped != 0 {
		return 0, false
	}
	switch b.kind {
	case Int, Uint, Uintptr:
		return check.conf.sizeof(Typ[b.kind]) * 8, true
	}
	return 0, false
}

func (check *Checker) logosMetaFolded(targExpr syntax.Expr, targ Type, fname string) (constant.Value, bool) {
	switch fname {
	case "NumField":
		u := logosPeelComptimeUnder(targ)
		if st, ok := u.(*Struct); ok {
			return constant.MakeInt64(int64(st.NumFields())), true
		}
		if tup, ok := u.(*LogosTuple); ok {
			return constant.MakeInt64(int64(tup.Len())), true
		}
		check.errorf(targExpr, InvalidTypeArg, "[comptime::not_struct] comptime.NumField needs a struct type, have %s", targ)
		return nil, false
	case "Bits":
		bits, ok := check.logosTypeBits(targ)
		if !ok {
			check.errorf(targExpr, InvalidTypeArg, "[comptime::not_numeric] comptime.Bits needs a numeric type, have %s", targ)
			return nil, false
		}
		return constant.MakeInt64(bits), true
	case "KindString":
		s, ok := logosStaticKindString(targ)
		if !ok {
			check.errorf(targExpr, InvalidTypeArg, "[comptime::unspellable_type] comptime.KindString cannot determine static runtime kind of %s", targ)
			return nil, false
		}
		return constant.MakeString(s), true
	case "Comparable":
		return constant.MakeBool(logosComparable(targ, nil)), true
	case "PkgPath":
		return constant.MakeString(logosTypePkgPath(targ)), true
	case "TypeString":
		s, ok := logosStaticTypeString(targ)
		if !ok {
			check.errorf(targExpr, InvalidTypeArg, "[comptime::unspellable_type] comptime.TypeString cannot determine static runtime name of %s", targ)
			return nil, false
		}
		return constant.MakeString(s), true
	case "TypeName":
		s, ok := logosStaticTypeName(targ)
		if !ok {
			check.errorf(targExpr, InvalidTypeArg, "[comptime::unspellable_type] comptime.TypeName cannot determine static runtime name of %s", targ)
			return nil, false
		}
		return constant.MakeString(s), true
	}
	return nil, false
}

func (check *Checker) logosMeta2Folded(t1Expr syntax.Expr, t1 Type, t2Expr syntax.Expr, t2 Type, fname string) (constant.Value, bool) {
	if logosHasNonMethodSetIface(t1, nil) {
		check.errorf(t1Expr, InvalidTypeArg, "[comptime::unspellable_type] comptime.%s cannot determine static runtime method set of %s", fname, t1)
		return nil, false
	}
	if logosHasNonMethodSetIface(t2, nil) {
		if fname == "Implements" {
			check.errorf(t2Expr, InvalidTypeArg, "[comptime::not_interface] comptime.Implements needs an interface type, have %s", t2)
		} else {
			check.errorf(t2Expr, InvalidTypeArg, "[comptime::unspellable_type] comptime.%s cannot determine static runtime method set of %s", fname, t2)
		}
		return nil, false
	}
	switch fname {
	case "Implements":
		iface, isIface := logosRuntimeUnderlying(t2).(*Interface)
		if !isIface || !iface.IsMethodSet() {
			check.errorf(t2Expr, InvalidTypeArg, "[comptime::not_interface] comptime.Implements needs an interface type, have %s", t2)
			return nil, false
		}
		return constant.MakeBool(check.logosReflectImplements(t2, t1)), true
	case "AssignableTo":
		return constant.MakeBool(check.logosReflectAssignableTo(t2, t1)), true
	case "ConvertibleTo":
		return constant.MakeBool(check.logosReflectConvertibleTo(t2, t1)), true
	}
	return nil, false
}

func logosRuntimeUnderlying(t Type) Type {
	for {
		u := logosPeelRuntimeType(t)
		if opt, ok := u.(*Option); ok {
			return logosOptionRepr(opt)
		}
		under := logosPeelComptimeUnder(u)
		if opt, ok := under.(*Option); ok {
			if LogosOptionIsBare(opt.Elem) {
				t = opt.Elem
				continue
			}
			return logosOptionRepr(opt)
		}
		if tup, ok := under.(*LogosTuple); ok {
			return tup.under
		}
		return under
	}
}

func logosStaticKindString(t Type) (string, bool) {
	if t == nil {
		return "", false
	}
	switch u := logosRuntimeUnderlying(t).(type) {
	case *Basic:
		if u.Info()&IsUntyped != 0 || u.kind == Invalid {
			return "", false
		}
		switch u.kind {
		case Bool:
			return "bool", true
		case Int:
			return "int", true
		case Int8:
			return "int8", true
		case Int16:
			return "int16", true
		case Int32:
			return "int32", true
		case Int64:
			return "int64", true
		case Uint:
			return "uint", true
		case Uint8:
			return "uint8", true
		case Uint16:
			return "uint16", true
		case Uint32:
			return "uint32", true
		case Uint64:
			return "uint64", true
		case Uintptr:
			return "uintptr", true
		case Float32:
			return "float32", true
		case Float64:
			return "float64", true
		case Complex64:
			return "complex64", true
		case Complex128:
			return "complex128", true
		case String:
			return "string", true
		case UnsafePointer:
			return "unsafe.Pointer", true
		}
		return "", false
	case *Array:
		return "array", true
	case *Chan:
		return "chan", true
	case *Signature:
		return "func", true
	case *Interface:
		if !u.IsMethodSet() {
			return "", false
		}
		return "interface", true
	case *Map:
		return "map", true
	case *Pointer:
		return "ptr", true
	case *Slice:
		return "slice", true
	case *Struct:
		return "struct", true
	}
	return "", false
}

func logosHasNonMethodSetIface(t Type, seen map[Type]bool) bool {
	if t == nil {
		return false
	}
	t = logosPeelRuntimeType(t)
	if _, isTP := t.(*TypeParam); isTP {
		return false
	}
	if seen[t] {
		return false
	}
	if seen == nil {
		seen = make(map[Type]bool)
	}
	seen[t] = true
	switch u := t.(type) {
	case *Option:
		return logosHasNonMethodSetIface(u.Elem, seen)
	case *LogosTuple:
		for i := range u.Len() {
			if logosHasNonMethodSetIface(u.Elem(i), seen) {
				return true
			}
		}
		return false
	case *Named:
		if logosComptimePending(u) {
			return false
		}
		if targs := u.TypeArgs(); targs != nil {
			for i := range targs.Len() {
				if logosHasNonMethodSetIface(targs.At(i), seen) {
					return true
				}
			}
		}
		return logosHasNonMethodSetIface(u.Underlying(), seen)
	case *Pointer:
		return logosHasNonMethodSetIface(u.Elem(), seen)
	case *Slice:
		return logosHasNonMethodSetIface(u.Elem(), seen)
	case *Array:
		return logosHasNonMethodSetIface(u.Elem(), seen)
	case *Chan:
		return logosHasNonMethodSetIface(u.Elem(), seen)
	case *Map:
		return logosHasNonMethodSetIface(u.Key(), seen) || logosHasNonMethodSetIface(u.Elem(), seen)
	case *Struct:
		for i := range u.NumFields() {
			if logosHasNonMethodSetIface(u.Field(i).Type(), seen) {
				return true
			}
		}
		return false
	case *Tuple:
		for i := range u.Len() {
			if logosHasNonMethodSetIface(u.At(i).Type(), seen) {
				return true
			}
		}
		return false
	case *Signature:
		return logosHasNonMethodSetIface(u.Params(), seen) || logosHasNonMethodSetIface(u.Results(), seen)
	case *Interface:
		if !u.IsMethodSet() {
			return true
		}
		for i := range u.NumMethods() {
			if logosHasNonMethodSetIface(u.Method(i).Type(), seen) {
				return true
			}
		}
		return false
	}
	return false
}

func logosRuntimeHasName(t Type) bool {
	switch u := logosPeelRuntimeType(t).(type) {
	case *Basic:
		return u.kind != Invalid && u.Info()&IsUntyped == 0
	case *Named, *Option:
		return true
	}
	return false
}

func logosFirstUnexportedFieldPkgPath(st *Struct) string {
	for i := range st.NumFields() {
		f := st.Field(i)
		if !f.Exported() {
			if p := f.Pkg(); p != nil {
				return p.Path()
			}
			return ""
		}
	}
	return ""
}

func logosReflectSigIdentical(a, b *Signature, cmpTags bool) bool {
	if a.TypeParams().Len() != 0 || b.TypeParams().Len() != 0 {
		return false
	}
	if a.Variadic() != b.Variadic() || a.Params().Len() != b.Params().Len() || a.Results().Len() != b.Results().Len() {
		return false
	}
	for i := range a.Params().Len() {
		if !logosReflectIdentical(a.Params().At(i).Type(), b.Params().At(i).Type(), cmpTags) {
			return false
		}
	}
	for i := range a.Results().Len() {
		if !logosReflectIdentical(a.Results().At(i).Type(), b.Results().At(i).Type(), cmpTags) {
			return false
		}
	}
	return true
}

func logosReflectIdentical(T, V Type, cmpTags bool) bool {
	T = logosPeelRuntimeType(T)
	V = logosPeelRuntimeType(V)
	if T == V {
		return true
	}
	tHasName := logosRuntimeHasName(T)
	vHasName := logosRuntimeHasName(V)
	if tHasName != vHasName {
		return false
	}
	if tHasName {
		switch tu := T.(type) {
		case *Basic:
			vu, ok := V.(*Basic)
			return ok && tu.Kind() == vu.Kind()
		case *Option:
			vu, ok := V.(*Option)
			return ok && logosReflectIdentical(tu.Elem, vu.Elem, true)
		case *Named:
			vu, ok := V.(*Named)
			if !ok {
				return false
			}
			if tu.Origin().Obj() != vu.Origin().Obj() || tu.TypeArgs().Len() != vu.TypeArgs().Len() {
				return false
			}
			for i := range tu.TypeArgs().Len() {
				if !logosReflectIdentical(tu.TypeArgs().At(i), vu.TypeArgs().At(i), true) {
					return false
				}
			}
			return true
		}
		return false
	}
	return logosReflectUnderlyingIdentical(T, V, cmpTags)
}

func logosReflectSameDefined(T, V Type) bool {
	T = logosPeelRuntimeType(T)
	V = logosPeelRuntimeType(V)
	if T == V {
		return true
	}
	if !logosRuntimeHasName(T) || !logosRuntimeHasName(V) {
		return false
	}
	return logosReflectIdentical(T, V, true)
}

func logosReflectUnderlyingIdentical(T, V Type, cmpTags bool) bool {
	if logosReflectSameDefined(T, V) {
		return true
	}
	tu := logosRuntimeUnderlying(T)
	vu := logosRuntimeUnderlying(V)
	switch tu := tu.(type) {
	case *Basic:
		vu, ok := vu.(*Basic)
		return ok && tu.Kind() == vu.Kind() && tu.Info()&IsUntyped == 0 && tu.Kind() != Invalid
	case *Array:
		vu, ok := vu.(*Array)
		return ok && tu.Len() == vu.Len() && logosReflectIdentical(tu.Elem(), vu.Elem(), cmpTags)
	case *Chan:
		vu, ok := vu.(*Chan)
		return ok && tu.Dir() == vu.Dir() && logosReflectIdentical(tu.Elem(), vu.Elem(), cmpTags)
	case *Signature:
		vu, ok := vu.(*Signature)
		return ok && logosReflectSigIdentical(tu, vu, cmpTags)
	case *Interface:
		vu, ok := vu.(*Interface)
		if !ok || !tu.IsMethodSet() || !vu.IsMethodSet() {
			return false
		}
		// Mirrors reflect.haveIdenticalUnderlyingType: two distinct interface
		// descriptors have identical underlying representation without itab
		// conversion only when both are the empty interface.
		return tu.NumMethods() == 0 && vu.NumMethods() == 0
	case *Map:
		vu, ok := vu.(*Map)
		return ok && logosReflectIdentical(tu.Key(), vu.Key(), cmpTags) && logosReflectIdentical(tu.Elem(), vu.Elem(), cmpTags)
	case *Pointer:
		vu, ok := vu.(*Pointer)
		return ok && logosReflectIdentical(tu.Elem(), vu.Elem(), cmpTags)
	case *Slice:
		vu, ok := vu.(*Slice)
		return ok && logosReflectIdentical(tu.Elem(), vu.Elem(), cmpTags)
	case *Struct:
		vu, ok := vu.(*Struct)
		if !ok || tu.NumFields() != vu.NumFields() {
			return false
		}
		if logosFirstUnexportedFieldPkgPath(tu) != logosFirstUnexportedFieldPkgPath(vu) {
			return false
		}
		for i := range tu.NumFields() {
			tf := tu.Field(i)
			vf := vu.Field(i)
			if tf.Name() != vf.Name() || tf.Embedded() != vf.Embedded() {
				return false
			}
			if cmpTags && tu.Tag(i) != vu.Tag(i) {
				return false
			}
			if !logosReflectIdentical(tf.Type(), vf.Type(), cmpTags) {
				return false
			}
		}
		return true
	}
	return false
}

// logosReflectImplements mirrors reflect's implements(dstIface, srcType).
func (check *Checker) logosReflectImplements(dst, src Type) bool {
	dstIface, ok := logosRuntimeUnderlying(dst).(*Interface)
	if !ok || !dstIface.IsMethodSet() {
		return false
	}
	if dstIface.NumMethods() == 0 {
		return true
	}
	src = logosPeelRuntimeType(src)
	if _, ok := src.(*Option); ok {
		return false
	}
	if srcIface, ok := logosRuntimeUnderlying(src).(*Interface); ok {
		if !srcIface.IsMethodSet() {
			return false
		}
		tset := srcIface.typeSet()
		for i := range dstIface.NumMethods() {
			tm := dstIface.Method(i)
			_, vm := tset.LookupMethod(tm.Pkg(), tm.Name(), false)
			if vm == nil {
				return false
			}
			tmSig, ok1 := tm.Type().(*Signature)
			vmSig, ok2 := vm.Type().(*Signature)
			if !ok1 || !ok2 || !logosReflectSigIdentical(vmSig, tmSig, true) {
				return false
			}
		}
		return true
	}
	for i := range dstIface.NumMethods() {
		tm := dstIface.Method(i)
		obj, _, _ := lookupFieldOrMethodImpl(src, false, tm.Pkg(), tm.Name(), false)
		vm, _ := obj.(*Func)
		if vm == nil {
			return false
		}
		if check != nil {
			check.objDecl(vm)
		}
		if vm.nointerface {
			return false
		}
		tmSig, ok1 := tm.Type().(*Signature)
		vmSig, ok2 := vm.Type().(*Signature)
		if !ok1 || !ok2 || !logosReflectSigIdentical(vmSig, tmSig, true) {
			return false
		}
	}
	return true
}

func logosReflectSpecialChanAssignable(dst, src Type) bool {
	dstCh, ok1 := logosRuntimeUnderlying(dst).(*Chan)
	srcCh, ok2 := logosRuntimeUnderlying(src).(*Chan)
	if !ok1 || !ok2 {
		return false
	}
	return srcCh.Dir() == SendRecv &&
		(!logosRuntimeHasName(dst) || !logosRuntimeHasName(src)) &&
		logosReflectIdentical(dstCh.Elem(), srcCh.Elem(), true)
}

func logosReflectDirectlyAssignable(dst, src Type) bool {
	if logosReflectIdentical(dst, src, true) {
		return true
	}
	if logosRuntimeHasName(dst) && logosRuntimeHasName(src) {
		return false
	}
	dstKind, ok1 := logosStaticKindString(dst)
	srcKind, ok2 := logosStaticKindString(src)
	if !ok1 || !ok2 || dstKind != srcKind {
		return false
	}
	if dstKind == "chan" && logosReflectSpecialChanAssignable(dst, src) {
		return true
	}
	return logosReflectUnderlyingIdentical(dst, src, true)
}

// logosReflectAssignableTo mirrors reflect: src.AssignableTo(dst).
func (check *Checker) logosReflectAssignableTo(dst, src Type) bool {
	return logosReflectDirectlyAssignable(dst, src) || check.logosReflectImplements(dst, src)
}

// logosReflectConvertibleTo mirrors reflect: src.ConvertibleTo(dst).
func (check *Checker) logosReflectConvertibleTo(dst, src Type) bool {
	srcUnder := logosRuntimeUnderlying(src)
	dstUnder := logosRuntimeUnderlying(dst)
	switch su := srcUnder.(type) {
	case *Basic:
		switch {
		case su.Info()&IsInteger != 0:
			if du, ok := dstUnder.(*Basic); ok {
				if du.Info()&(IsInteger|IsFloat|IsString) != 0 {
					return true
				}
			}
		case su.Info()&IsFloat != 0:
			if du, ok := dstUnder.(*Basic); ok {
				if du.Info()&(IsInteger|IsFloat) != 0 {
					return true
				}
			}
		case su.Info()&IsComplex != 0:
			if du, ok := dstUnder.(*Basic); ok && du.Info()&IsComplex != 0 {
				return true
			}
		case su.Info()&IsString != 0:
			if du, ok := dstUnder.(*Slice); ok {
				if eb, ok := logosRuntimeUnderlying(du.Elem()).(*Basic); ok {
					if eb.Kind() == Uint8 || eb.Kind() == Int32 {
						return true
					}
				}
			}
		}
	case *Slice:
		if du, ok := dstUnder.(*Basic); ok && du.Info()&IsString != 0 {
			if eb, ok := logosRuntimeUnderlying(su.Elem()).(*Basic); ok {
				if eb.Kind() == Uint8 || eb.Kind() == Int32 {
					return true
				}
			}
		}
		if dp, ok := dstUnder.(*Pointer); ok {
			if da, ok := logosRuntimeUnderlying(dp.Elem()).(*Array); ok {
				if logosReflectIdentical(su.Elem(), da.Elem(), true) {
					return true
				}
			}
		}
		if da, ok := dstUnder.(*Array); ok {
			if logosReflectIdentical(su.Elem(), da.Elem(), true) {
				return true
			}
		}
	case *Chan:
		if logosReflectSpecialChanAssignable(dst, src) {
			return true
		}
	}
	if logosReflectUnderlyingIdentical(dst, src, false) {
		return true
	}
	if dp, ok1 := dstUnder.(*Pointer); ok1 && !logosRuntimeHasName(dst) {
		if sp, ok2 := srcUnder.(*Pointer); ok2 && !logosRuntimeHasName(src) {
			if logosReflectUnderlyingIdentical(dp.Elem(), sp.Elem(), false) {
				return true
			}
		}
	}
	return check.logosReflectImplements(dst, src)
}

func (check *Checker) logosHasUnknownType(t Type) bool {
	if check.logosUnknownCache == nil {
		check.logosUnknownCache = make(map[Type]bool)
	}
	return logosHasUnknownTypeCached(t, check.logosUnknownCache)
}

func logosHasUnknownType(t Type) bool {
	return logosHasUnknownTypeCached(t, nil)
}

func logosHasUnknownTypeCached(t Type, cache map[Type]bool) bool {
	if t != nil {
		t = Unalias(t)
	}
	if cache == nil {
		return logosWalkUnknown(t, make(map[Type]bool), nil, new(bool))
	}
	if unknown, ok := cache[t]; ok {
		return unknown
	}
	incomplete := false
	seen := make(map[Type]bool)
	unknown := logosWalkUnknown(t, seen, cache, &incomplete)
	if !incomplete {
		cache[t] = unknown
	}
	return unknown
}

func logosWalkUnknown(t Type, seen map[Type]bool, cache map[Type]bool, incomplete *bool) bool {
	if t == nil {
		return false
	}
	t = Unalias(t)
	if cache != nil {
		if unknown, ok := cache[t]; ok {
			return unknown
		}
	}
	if seen[t] {
		return false
	}
	seen[t] = true
	switch u := t.(type) {
	case *TypeParam:
		return true
	case *ConstView:
		return logosWalkUnknown(u.Elem, seen, cache, incomplete)
	case *ReadonlyDescendants:
		return logosWalkUnknown(u.Elem, seen, cache, incomplete)
	case *Option:
		return logosWalkUnknown(u.Elem, seen, cache, incomplete)
	case *LogosTuple:
		for i := range u.Len() {
			if logosWalkUnknown(u.Elem(i), seen, cache, incomplete) {
				return true
			}
		}
		return false
	case *Named:
		var fwdOrigins map[*Named]bool
		for cur := u; cur != nil; {
			if logosComptimePending(cur) {
				return true
			}
			if targs := cur.TypeArgs(); targs != nil {
				for i := range targs.Len() {
					if logosWalkUnknown(targs.At(i), seen, cache, incomplete) {
						return true
					}
				}
			}
			orig := cur.Origin()
			if fwdOrigins[orig] {
				return false
			}
			if fwdOrigins == nil {
				fwdOrigins = make(map[*Named]bool)
			}
			fwdOrigins[orig] = true
			rhs := cur.unpack().rhs()
			if rhs == nil {
				*incomplete = true
				return false
			}
			rhs = Unalias(rhs)
			next, ok := rhs.(*Named)
			if !ok {
				return logosWalkUnknown(rhs, seen, cache, incomplete)
			}
			if seen[next] {
				return false
			}
			seen[next] = true
			cur = next
		}
		return false
	case *Pointer:
		return logosWalkUnknown(u.Elem(), seen, cache, incomplete)
	case *Slice:
		return logosWalkUnknown(u.Elem(), seen, cache, incomplete)
	case *Array:
		if u.len < 0 {
			*incomplete = true
			return true
		}
		return logosWalkUnknown(u.Elem(), seen, cache, incomplete)
	case *Chan:
		return logosWalkUnknown(u.Elem(), seen, cache, incomplete)
	case *Map:
		return logosWalkUnknown(u.Key(), seen, cache, incomplete) || logosWalkUnknown(u.Elem(), seen, cache, incomplete)
	case *Struct:
		for i := range u.NumFields() {
			if logosWalkUnknown(u.Field(i).Type(), seen, cache, incomplete) {
				return true
			}
		}
		return false
	case *Tuple:
		for i := range u.Len() {
			if logosWalkUnknown(u.At(i).Type(), seen, cache, incomplete) {
				return true
			}
		}
		return false
	case *Signature:
		return logosWalkUnknown(u.Params(), seen, cache, incomplete) || logosWalkUnknown(u.Results(), seen, cache, incomplete)
	case *Interface:
		for i := range u.NumExplicitMethods() {
			if logosWalkUnknown(u.ExplicitMethod(i).Type(), seen, cache, incomplete) {
				return true
			}
		}
		for i := range u.NumEmbeddeds() {
			if logosWalkUnknown(u.EmbeddedType(i), seen, cache, incomplete) {
				return true
			}
		}
		return false
	case *Union:
		for i := range u.Len() {
			if logosWalkUnknown(u.Term(i).Type(), seen, cache, incomplete) {
				return true
			}
		}
		return false
	}
	return false
}

func logosComparable(t Type, seen map[Type]bool) bool {
	if t == nil {
		return false
	}
	u := logosPeelComptimeView(t)
	if opt, ok := u.(*Option); ok {
		return logosComparable(opt.Elem, seen)
	}
	if seen[u] {
		return true
	}
	if seen == nil {
		seen = make(map[Type]bool)
	}
	seen[u] = true
	switch under := u.Underlying().(type) {
	case *ConstView:
		return logosComparable(under.Elem, seen)
	case *ReadonlyDescendants:
		return logosComparable(under.Elem, seen)
	case *Option:
		return logosComparable(under.Elem, seen)
	case *Basic:
		return under.kind != UntypedNil && under.kind != Invalid
	case *Pointer, *Chan:
		return true
	case *Interface:
		return !isTypeParam(u)
	case *Array:
		return logosComparable(under.elem, seen)
	case *Struct:
		for _, f := range under.fields {
			if !logosComparable(f.typ, seen) {
				return false
			}
		}
		return true
	case *LogosTuple:
		for i := range under.Len() {
			if !logosComparable(under.Elem(i), seen) {
				return false
			}
		}
		return true
	}
	return false
}

func logosPeelRuntimeType(t Type) Type {
	for {
		u := logosPeelComptimeView(t)
		if opt, ok := u.(*Option); ok && LogosOptionIsBare(opt.Elem) {
			t = opt.Elem
			continue
		}
		return u
	}
}

func logosTypePkgPath(t Type) string {
	switch u := logosPeelRuntimeType(t).(type) {
	case *Basic:
		if u.kind == UnsafePointer {
			return "unsafe"
		}
		return ""
	case *Option:
		return "logos/rt"
	case *Named:
		if obj := u.Obj(); obj != nil && obj.Pkg() != nil {
			return obj.Pkg().Path()
		}
		return ""
	}
	return ""
}

func logosStaticTypeName(t Type) (string, bool) {
	u := logosPeelRuntimeType(t)
	switch u := u.(type) {
	case *Basic:
		if u.Info()&IsUntyped != 0 || u.kind == Invalid {
			return "", false
		}
		if u.kind == UnsafePointer {
			return "Pointer", true
		}
		return Typ[u.kind].Name(), true
	case *Option:
		s, ok := logosStaticTypeString(u)
		if !ok {
			return "", false
		}
		return logosReflectNameFromString(s), true
	case *Named:
		obj := u.Obj()
		if obj == nil {
			return "", true
		}
		if u.TypeArgs().Len() == 0 {
			if obj.Pkg() != nil && logosDeclaredInGeneric(obj) {
				return "", false
			}
			return obj.Name(), true
		}
		s, ok := logosStaticTypeString(u)
		if !ok {
			return "", false
		}
		return logosReflectNameFromString(s), true
	case *LogosTuple:
		return "", false
	default:
		return "", true
	}
}

func logosReflectNameFromString(s string) string {
	i := len(s) - 1
	sqBrackets := 0
	for i >= 0 && (s[i] != '.' || sqBrackets != 0) {
		switch s[i] {
		case ']':
			sqBrackets++
		case '[':
			sqBrackets--
		}
		i--
	}
	return s[i+1:]
}

func logosStaticTypeString(t Type) (string, bool) {
	var w logosTypeNameWriter
	w.typ(t)
	return w.b.String(), !w.dynamic
}

type logosTypeNameWriter struct {
	b       strings.Builder
	link    bool
	dynamic bool
}

func (w *logosTypeNameWriter) typ(t Type) {
	if t == nil {
		w.dynamic = true
		return
	}
	switch u := logosPeelRuntimeType(t).(type) {
	case *Basic:
		switch {
		case u.Info()&IsUntyped != 0 || u.kind == Invalid:
			w.dynamic = true
		case u.kind == UnsafePointer:
			w.b.WriteString("unsafe.Pointer")
		default:
			w.b.WriteString(Typ[u.kind].Name())
		}
	case *Option:
		if w.link {
			w.b.WriteString("logos/rt.Option[")
		} else {
			w.b.WriteString("rt.Option[")
		}
		outer := w.link
		w.link = true
		w.typ(u.Elem)
		w.b.WriteByte(']')
		w.link = outer
	case *Named:
		obj := u.Obj()
		if obj == nil {
			w.dynamic = true
			return
		}
		pkg := obj.Pkg()
		if pkg == nil {
			w.b.WriteString(obj.Name())
			return
		}
		if obj.Parent() != pkg.Scope() && (w.link || logosDeclaredInGeneric(obj)) {
			w.dynamic = true
			return
		}
		if w.link {
			w.b.WriteString(logosPathToPrefix(pkg.Path()))
		} else {
			w.b.WriteString(pkg.Name())
		}
		w.b.WriteByte('.')
		w.b.WriteString(obj.Name())
		if args := u.TypeArgs(); args.Len() > 0 {
			outer := w.link
			w.link = true
			w.b.WriteByte('[')
			for i := range args.Len() {
				if i > 0 {
					w.b.WriteByte(',')
				}
				w.typ(args.At(i))
			}
			w.b.WriteByte(']')
			w.link = outer
		}
	case *Pointer:
		w.b.WriteByte('*')
		w.typ(u.Elem())
	case *Slice:
		w.b.WriteString("[]")
		w.typ(u.Elem())
	case *Array:
		w.b.WriteByte('[')
		w.b.WriteString(strconv.FormatInt(u.Len(), 10))
		w.b.WriteByte(']')
		w.typ(u.Elem())
	case *Map:
		w.b.WriteString("map[")
		w.typ(u.Key())
		w.b.WriteByte(']')
		w.typ(u.Elem())
	case *Chan:
		switch u.Dir() {
		case RecvOnly:
			w.b.WriteString("<-chan ")
		case SendOnly:
			w.b.WriteString("chan<- ")
		default:
			w.b.WriteString("chan ")
			if ch, ok := logosPeelRuntimeType(u.Elem()).(*Chan); ok && ch.Dir() == RecvOnly {
				w.b.WriteByte('(')
				w.typ(u.Elem())
				w.b.WriteByte(')')
				return
			}
		}
		w.typ(u.Elem())
	case *Signature:
		w.b.WriteString("func")
		w.signature(u)
	case *Struct:
		w.b.WriteString("struct {")
		for i := range u.NumFields() {
			if i > 0 {
				w.b.WriteByte(';')
			}
			w.b.WriteByte(' ')
			f := u.Field(i)
			if w.link && (f.Embedded() || !f.Exported()) {
				w.dynamic = true
				return
			}
			if !f.Embedded() {
				w.b.WriteString(f.Name())
				w.b.WriteByte(' ')
			}
			w.typ(f.Type())
			if tag := u.Tag(i); tag != "" {
				w.b.WriteByte(' ')
				w.b.WriteString(strconv.Quote(tag))
			}
		}
		if u.NumFields() > 0 {
			w.b.WriteByte(' ')
		}
		w.b.WriteByte('}')
	case *Interface:
		if !u.IsMethodSet() || (w.link && u.NumMethods() > 0) {
			w.dynamic = true
			return
		}
		if u.NumMethods() == 0 {
			w.b.WriteString("interface {}")
			return
		}
		methods := make([]*Func, u.NumMethods())
		for i := range methods {
			methods[i] = u.Method(i)
			if !methods[i].Exported() {
				w.dynamic = true
				return
			}
		}
		slices.SortFunc(methods, func(a, b *Func) int {
			return strings.Compare(a.Name(), b.Name())
		})
		w.b.WriteString("interface {")
		for i, m := range methods {
			if i > 0 {
				w.b.WriteByte(';')
			}
			w.b.WriteByte(' ')
			w.b.WriteString(m.Name())
			w.signature(m.Type().(*Signature))
		}
		w.b.WriteString(" }")
	default:
		w.dynamic = true
	}
}

func (w *logosTypeNameWriter) signature(s *Signature) {
	variadic := -1
	if s.Variadic() {
		variadic = s.Params().Len() - 1
	}
	w.params(s.Params(), variadic)
	results := s.Results()
	switch results.Len() {
	case 0:
	case 1:
		w.b.WriteByte(' ')
		w.typ(results.At(0).Type())
	default:
		w.b.WriteByte(' ')
		w.params(results, -1)
	}
}

func (w *logosTypeNameWriter) params(tuple *Tuple, ellipsis int) {
	w.b.WriteByte('(')
	for i := range tuple.Len() {
		if i > 0 {
			w.b.WriteString(", ")
		}
		t := tuple.At(i).Type()
		if i == ellipsis {
			w.b.WriteString("...")
			if sl, ok := logosPeelRuntimeType(t).(*Slice); ok {
				t = sl.Elem()
			}
		}
		w.typ(t)
	}
	w.b.WriteByte(')')
}

func logosDeclaredInGeneric(obj *TypeName) bool {
	pkgScope := obj.Pkg().Scope()
	for s := obj.Parent(); s != nil && s != pkgScope; s = s.Parent() {
		for _, name := range s.Names() {
			tn, ok := s.Lookup(name).(*TypeName)
			if !ok {
				continue
			}
			if _, ok := tn.Type().(*TypeParam); ok {
				return true
			}
		}
	}
	return false
}

func logosPathToPrefix(s string) string {
	slash := strings.LastIndex(s, "/")
	n := 0
	for r := 0; r < len(s); r++ {
		if c := s[r]; c <= ' ' || (c == '.' && r > slash) || c == '%' || c == '"' || c >= 0x7F {
			n++
		}
	}
	if n == 0 {
		return s
	}
	const hex = "0123456789abcdef"
	p := make([]byte, 0, len(s)+2*n)
	for r := 0; r < len(s); r++ {
		if c := s[r]; c <= ' ' || (c == '.' && r > slash) || c == '%' || c == '"' || c >= 0x7F {
			p = append(p, '%', hex[c>>4], hex[c&0xF])
		} else {
			p = append(p, c)
		}
	}
	return string(p)
}
