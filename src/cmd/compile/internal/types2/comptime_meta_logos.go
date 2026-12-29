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
	case "IsStruct", "IsArray", "IsInterface", "IsPointer", "IsSlice", "IsMap":
		return true
	}
	return false
}

func isLogosMetaName(name string) bool {
	switch name {
	case "TypeName", "TypeString", "PkgPath", "Comparable", "NumField":
		return true
	}
	return false
}

// logosKeepComptimeIntVal preserves the original pre-conversion constant.Int
// recorded on an integer-valued comptime intrinsic call (NumField, Len, SizeOf,
// AlignOf) when contextual assignment converts the operand to float or complex,
// so comptime instance and const-for reducers emit the exact integer literal.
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
	case "NumField", "Len", "SizeOf", "AlignOf":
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

func (check *Checker) logosMetaCall(x *operand, call *syntax.CallExpr, fname string) bool {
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
	if check.logosHasUnknownType(targ) {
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
	case "Comparable":
		return Typ[Bool]
	case "NumField":
		return Typ[Int]
	default:
		return Typ[String]
	}
}

func logosMetaConstantType(fname string) Type {
	switch fname {
	case "Comparable":
		return Typ[UntypedBool]
	case "NumField":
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

// LogosComptimeMetaValid reports whether a metadata rewrite is safe.
// NumField requires a struct or tuple for every permitted type.
// Other methods may defer unknown types.
func LogosComptimeMetaValid(fname string, targ Type, caches ...map[Type]bool) bool {
	if targ == nil || !isValid(targ) {
		return false
	}
	if fname == "NumField" {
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
	case "TypeString":
		_, ok := logosStaticTypeString(targ)
		return ok
	case "TypeName":
		_, ok := logosStaticTypeName(targ)
		return ok
	}
	return false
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
