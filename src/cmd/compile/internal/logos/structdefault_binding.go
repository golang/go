// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package logos

import (
	"go/token"
	"iter"
	"slices"
	"strconv"
	"strings"

	"cmd/compile/internal/base"
	"cmd/compile/internal/logos/facts"
	"cmd/compile/internal/syntax"
	"cmd/compile/internal/types2"
)

type defaultBinding struct {
	pos   syntax.Pos
	owner *types2.Named
}

// A factory can use the declaration's names. An inline default must bind
// constants and types from the declaration at the literal's position.
func (fl *fileLower) renderDefault(expr syntax.Expr, target types2.Type, bind defaultBinding) string {
	expr = syntax.Unparen(expr)
	info := fl.pkg.info
	typ, value := ctDefaultValue(info, expr)
	if typ == nil {
		return renderExpr(expr)
	}
	if bind.owner != nil {
		typ = types2.LogosCtSubstituteNamed(typ, bind.owner, info.LogosContext)
	}
	if wrap, _ := fl.needsWrap(expr, typ, target); wrap {
		inner := fl.renderDefault(expr, fl.asOption(target).Elem, bind)
		return fl.defaultTypeText(target, bind.pos) + "{Value: " + inner + ", Present: 0 == 0}"
	}
	if value != nil {
		if !bind.pos.IsKnown() {
			return renderExpr(expr)
		}
		text := renderExpr(constExactExpr(bind.pos, value))
		if basic, ok := typ.(*types2.Basic); ok && basic.Info()&types2.IsUntyped != 0 {
			if basic.Kind() == types2.UntypedRune {
				return "('\\x00' + " + text + ")"
			}
			return text
		}
		return "(" + fl.defaultTypeText(typ, bind.pos) + ")(" + text + ")"
	}
	lit, ok := expr.(*syntax.CompositeLit)
	if !ok {
		return renderExpr(expr)
	}
	if info.LogosZeroLit[lit] {
		if !bind.pos.IsKnown() {
			return fl.zeroLitSpell(lit, false)
		}
		return "([1](" + fl.defaultTypeText(typ, bind.pos) + "){})[0]"
	}
	elem, _ := ctLiteralType(lit, typ)
	u := elem.Underlying()
	_, structLiteral := u.(*types2.Struct)
	var keyType types2.Type
	if m, ok := u.(*types2.Map); ok {
		keyType = m.Key()
	}
	var out strings.Builder
	if lit.Type != nil {
		out.WriteString(fl.defaultTypeText(typ, bind.pos))
	}
	out.WriteByte('{')
	for i, e := range lit.ElemList {
		target := compositeValueType(u, e, i)
		if pair, ok := syntax.Unparen(e).(*syntax.KeyValueExpr); ok {
			if structLiteral {
				out.WriteString(renderExpr(pair.Key))
			} else {
				out.WriteString(fl.renderDefault(pair.Key, keyType, bind))
			}
			out.WriteString(": ")
			e = pair.Value
		}
		out.WriteString(fl.renderDefault(e, target, bind))
		out.WriteString(", ")
	}
	out.WriteByte('}')
	return out.String()
}

func (fl *fileLower) defaultTypeText(typ types2.Type, pos syntax.Pos) string {
	scan := inferredOptionScan{seen: make(map[types2.Type]struct{})}
	if !pos.IsKnown() || scan.hasOption(typ) {
		if text, ok := fl.spellTypeAs(typ, typeSpelling{declared: !pos.IsKnown(), pos: pos}); ok {
			return text
		}
	}
	if _, text, ok := fl.unionCaseType(typ, pos); ok {
		return text
	}
	base.Errorf("%s: logos: cannot name the checked type of a field default", pos.String())
	return fl.typeSpell(typ)
}

type defaultSite struct {
	pos         syntax.Pos
	scope       *types2.Scope
	scoped      bool
	private     bool
	elementType string
	elementPtr  string
}

// defaultSymbol spells a generated default function of pkg at pos: the
// reserved copy when a local name shadows a same-package factory, or the
// use-site qualifier of another package.
func (fl *fileLower) defaultSymbol(site *defaultSite, symbol string, pkg *types2.Package) string {
	if !site.scoped {
		site.scope = fl.sortedScopeAt(site.pos)
		site.scoped = true
	}
	scope, pos := site.scope, site.pos
	if pkg == fl.pkg.tpkg || pkg.Path() == fl.pkg.tpkg.Path() {
		if scope != nil && scope.LookupParent(symbol, pos) != nil {
			return "_logos_default_" + symbol
		}
		return symbol
	}
	return fl.caseTypeQualifierAt(pkg, scope, pos) + "." + symbol
}

func (fl *fileLower) defaultFactoryCall(site *defaultSite, symbol string, pkg *types2.Package, args *types2.TypeList) string {
	symbol = fl.defaultSymbol(site, symbol, pkg)
	return symbol + fl.defaultTypeArgs(site, args) + "()"
}

func (fl *fileLower) defaultTypeArgs(site *defaultSite, args *types2.TypeList) string {
	if args.Len() == 0 {
		return ""
	}
	var out strings.Builder
	out.WriteByte('[')
	for i := range args.Len() {
		if i != 0 {
			out.WriteString(", ")
		}
		out.WriteString(fl.defaultTypeText(args.At(i), site.pos))
	}
	out.WriteByte(']')
	return out.String()
}

func factDefaultFactory(target defaultOwner, d facts.DefaultFact) (defaultOwner, *types2.Func) {
	if target == nil {
		return nil, nil
	}
	ownerName, symbol, ok := strings.Cut(d.Text, "/")
	if !ok || !token.IsIdentifier(ownerName) || !token.IsIdentifier(symbol) {
		return nil, nil
	}
	if _, path, element := strings.Cut(d.Type, "."); element {
		if ownerName != target.Obj().Name() || symbol != facts.ElementDefaultName(ownerName, path, d.Field) {
			return nil, nil
		}
		return target, generatedDefaultFunc(target.Obj().Pkg(), symbol)
	}
	named, ok := target.(*types2.Named)
	if !ok {
		return nil, nil
	}
	prefix := facts.DefaultFactoryName(ownerName, d.Field)
	if symbol != prefix {
		suffix, ok := strings.CutPrefix(symbol, prefix+"__")
		n, err := strconv.Atoi(suffix)
		if !ok || err != nil || n < 2 || strconv.Itoa(n) != suffix {
			return nil, nil
		}
	}
	scope := named.Obj().Pkg().Scope()
	owner := named
	if ownerName != named.Obj().Name() {
		obj, ok := scope.Lookup(ownerName).(*types2.TypeName)
		if !ok || obj.IsAlias() {
			return nil, nil
		}
		owner, _ = obj.Type().(*types2.Named)
		if owner == nil || types2.LogosCtNamedRHS(owner) != named.Underlying() {
			return nil, nil
		}
	}
	return owner, generatedDefaultFunc(named.Obj().Pkg(), symbol)
}

func generatedDefaultFunc(pkg *types2.Package, name string) *types2.Func {
	fn, ok := pkg.Scope().Lookup(name).(*types2.Func)
	// Imports with qualifier overlays reuse unaffected functions from the
	// original scope, so the package pointers need not match.
	if !ok || fn.Pkg() == nil || fn.Pkg().Path() != pkg.Path() || !fn.Exported() || !fn.Pos().IsKnown() {
		return nil
	}
	if results := fn.Signature().Results(); results.Len() != 1 || results.At(0).Pos() != fn.Pos() {
		return nil
	}
	return fn
}

type defaultFieldKey struct {
	st      *types2.Struct
	owner   defaultOwner
	name    string
	factory *types2.Func
}

func (key defaultFieldKey) matchesOwner() bool {
	u := key.owner.Underlying()
	if types2.Identical(u, key.st) {
		if _, isAlias := key.owner.(*types2.Alias); isAlias {
			return key.factory.Name() == facts.ElementDefaultName(key.owner.Obj().Name(), facts.AliasDefaultPath, key.name)
		}
		return true
	}
	for path, st := range facts.DefaultElements(u) {
		if types2.Identical(st, key.st) && key.factory.Name() == facts.ElementDefaultName(key.owner.Obj().Name(), path, key.name) {
			return true
		}
	}
	return false
}

func (fl *fileLower) checkedDefaultField(pos syntax.Pos, st *types2.Struct, name string, owner defaultOwner, factory *types2.Func) *types2.Var {
	key := defaultFieldKey{st, owner, name, factory}
	state := &fl.pkg.defaults
	if field := state.fields[key]; field != nil {
		return field
	}
	field := ctDefaultField(st, name)
	if field == nil || owner == nil || factory == nil || !key.matchesOwner() ||
		factory.Pkg() == nil || factory.Pkg().Path() != owner.Obj().Pkg().Path() ||
		factory.Pkg().Scope().Lookup(factory.Name()) != factory || !factory.Exported() {
		base.Errorf("%s: logos: invalid field default factory metadata for %s", pos.String(), name)
		return nil
	}
	args := owner.TypeArgs()
	sig := factory.Signature()
	if sig.Recv() == nil && sig.TypeParams().Len() == args.Len() && sig.Params().Len() == 0 && sig.Results().Len() == 1 {
		sig = fl.instantiateDefaultSig(sig, args)
		if sig != nil && types2.Identical(sig.Results().At(0).Type(), field.Type()) {
			if state.fields == nil {
				state.fields = make(map[defaultFieldKey]*types2.Var)
			}
			state.fields[key] = field
			return field
		}
	}
	base.Errorf("%s: logos: incompatible field default factory signature for %s", pos.String(), name)
	return nil
}

func (fl *fileLower) instantiateDefaultSig(sig *types2.Signature, args *types2.TypeList) *types2.Signature {
	if args.Len() == 0 {
		return sig
	}
	types := make([]types2.Type, args.Len())
	for i := range types {
		types[i] = args.At(i)
	}
	inst, _ := types2.Instantiate(fl.pkg.info.LogosContext, sig, types, true)
	sig, _ = inst.(*types2.Signature)
	return sig
}

func privateDefaultField(d types2.LogosFieldDefault) bool {
	return d.Owner != "" && d.Field != "_" && !token.IsExported(d.Field)
}

func privateDefaultHelperNames(typeName string) iter.Seq[string] {
	return func(yield func(string) bool) {
		base := facts.DefaultFactoryName(typeName, "_")
		name := base
		for n := 2; yield(name); n++ {
			name = base + "__" + strconv.Itoa(n)
		}
	}
}

func (pl *packageLower) privateDefaultHelperCandidates(pkg *types2.Package, typeName string) iter.Seq[string] {
	return func(yield func(string) bool) {
		base := facts.DefaultFactoryName(typeName, "_")
		if !yield(base) {
			return
		}
		state := &pl.defaults
		names, ok := state.scopeNames[pkg]
		if !ok {
			names = pkg.Scope().Names()
			if state.scopeNames == nil {
				state.scopeNames = make(map[*types2.Package][]string)
			}
			state.scopeNames[pkg] = names
		}
		prefix := base + "__"
		start, _ := slices.BinarySearch(names, prefix)
		for _, name := range names[start:] {
			if !strings.HasPrefix(name, prefix) || !yield(name) {
				return
			}
		}
	}
}

func (fl *fileLower) privateDefaultHelper(site *defaultSite, lit *syntax.CompositeLit, elem types2.Type) (helper, producer string) {
	pos := site.pos
	named, _ := elem.(*types2.Named)
	if named == nil {
		if e, ok := fl.pkg.defaults.litElements[lit]; ok && e.owner != nil {
			pkg := e.owner.Obj().Pkg()
			alias := facts.ElementDefaultName(e.owner.Obj().Name(), e.path, "")
			args := e.owner.TypeArgs()
			if sig := fl.privateElementHelperSig(e.owner, e.path, elem); sig != nil {
				symbol := fl.defaultSymbol(site, alias, pkg)
				suffix := fl.defaultTypeArgs(site, args)
				elemType := symbol + suffix
				if lit.Type == nil {
					site.elementType = elemType
				} else {
					ptr := types2.NewPointer(elem)
					if !types2.Identical(sig.Params().At(0).Type(), ptr) || !types2.Identical(sig.Results().At(0).Type(), ptr) {
						producer = elemType
					}
				}
				site.elementPtr = fl.defaultSymbol(site, elementResultAlias(e.owner.Obj().Name(), e.path, ""), pkg) + suffix
				return symbol + "_" + suffix, producer
			}
		}
		base.Errorf("%s: logos: missing private default helper for %s", pos.String(), elem)
		return "", ""
	}
	owner := structDefaultRecords(fl.pkg.info, named).named
	if owner == nil {
		owner = named
	}
	if types2.Identical(owner.Underlying(), named.Underlying()) {
		helper = fl.checkedPrivateDefaultHelper(site, owner)
	}
	if helper != "" {
		if types2.Identical(owner, named) {
			return helper, ""
		}
		if _, text, ok := fl.unionCaseType(owner, pos); ok {
			return helper, text
		}
		if named.Obj().Pkg() == owner.Obj().Pkg() {
			if direct := fl.checkedPrivateDefaultHelper(site, named); direct != "" {
				return direct, ""
			}
		}
	}
	base.Errorf("%s: logos: missing or incompatible private default helper for %s.%s (literal type %s)", pos.String(), owner.Obj().Pkg().Path(), owner.Obj().Name(), named.Obj().Name())
	return "", ""
}

// checkedPrivateDefaultHelper spells the helper of named's package after
// checking that it is func[P...](*N[P...]) *N[P...] over named itself, so
// the call can neither change the literal's type nor reach a field through
// any other declaration; "" when the package declares no such helper.
func (fl *fileLower) checkedPrivateDefaultHelper(site *defaultSite, named *types2.Named) string {
	pkg := named.Obj().Pkg()
	state := &fl.pkg.defaults
	if name := state.helpers[named]; name != "" {
		return fl.defaultSymbol(site, name, pkg)
	}
	args := named.TypeArgs()
	for name := range fl.pkg.privateDefaultHelperCandidates(pkg, named.Obj().Name()) {
		if fl.validPrivateDefaultHelper(generatedDefaultFunc(pkg, name), named, args) {
			if state.helpers == nil {
				state.helpers = make(map[*types2.Named]string)
			}
			state.helpers[named] = name
			return fl.defaultSymbol(site, name, pkg)
		}
	}
	return ""
}

func (fl *fileLower) privateDefaultSig(helper *types2.Func, args *types2.TypeList) *types2.Signature {
	if helper == nil {
		return nil
	}
	sig := helper.Signature()
	if sig.Recv() != nil || sig.Variadic() || sig.TypeParams().Len() != args.Len() || sig.Params().Len() != 1 {
		return nil
	}
	return fl.instantiateDefaultSig(sig, args)
}

func (fl *fileLower) validPrivateDefaultHelper(helper *types2.Func, elem types2.Type, args *types2.TypeList) bool {
	sig := fl.privateDefaultSig(helper, args)
	ptr := types2.NewPointer(elem)
	return sig != nil && types2.Identical(sig.Params().At(0).Type(), ptr) && types2.Identical(sig.Results().At(0).Type(), ptr)
}

func matchesElementType(typ types2.Type, owner defaultOwner, symbol string) bool {
	obj, ok := owner.Obj().Pkg().Scope().Lookup(symbol).(*types2.TypeName)
	if !ok {
		return false
	}
	args := owner.TypeArgs()
	if args.Len() == 0 {
		return types2.Identical(typ, obj.Type())
	}
	n, ok := types2.Unalias(typ).(*types2.Named)
	if !ok || n.Origin().Obj() != obj || n.TypeArgs().Len() != args.Len() {
		return false
	}
	for i := range args.Len() {
		if !types2.Identical(n.TypeArgs().At(i), args.At(i)) {
			return false
		}
	}
	return true
}

func (fl *fileLower) privateElementHelperSig(owner defaultOwner, path string, elem types2.Type) *types2.Signature {
	name := facts.ElementDefaultName(owner.Obj().Name(), path, "")
	fn := generatedDefaultFunc(owner.Obj().Pkg(), name+"_")
	sig := fl.privateDefaultSig(fn, owner.TypeArgs())
	if sig == nil {
		return nil
	}
	in, ok := types2.Unalias(sig.Params().At(0).Type()).(*types2.Pointer)
	out := sig.Results().At(0).Type()
	if !ok || !matchesElementType(in.Elem(), owner, name) || !types2.Identical(in.Elem().Underlying(), elem) ||
		!matchesElementType(out, owner, elementResultAlias(owner.Obj().Name(), path, "")) || !types2.Identical(out.Underlying(), types2.NewPointer(elem)) {
		return nil
	}
	return sig
}

func (fl *fileLower) validPrivateElementHelper(owner defaultOwner, path string, elem types2.Type) bool {
	return fl.privateElementHelperSig(owner, path, elem) != nil
}

// wrapPrivateDefaults passes a literal of another package's type through
// that package's generated helper, which sets the omitted unexported
// defaulted fields the literal cannot key. The literal's elements evaluate
// first, in source order, and the helper writes only unexported fields that
// a literal of another package can neither key nor receive from a spread,
// so no explicit value is overwritten. The value form *H(&T{...}) is a
// pointer indirection, so a surrounding & stays valid. A derived literal
// type D converts to the producer's pointer type and back:
// *(*D)(H((*P)(&D{...}))).
func (fl *fileLower) wrapPrivateDefaults(lit *syntax.CompositeLit, wraps map[syntax.Expr]syntax.Expr, site *defaultSite) {
	pos := lit.Pos()
	rawType := fl.pkg.info.TypeOf(lit)
	elem, ptr := ctLiteralType(lit, rawType)
	helper, producer := fl.privateDefaultHelper(site, lit, elem)
	if helper == "" {
		return
	}
	spellElem := elem
	for a, ok := unwrapLitRawType(lit, rawType).(*types2.Alias); ok && a != nil; a, ok = a.Rhs().(*types2.Alias) {
		if typeObjectsAllow(a, func(obj types2.Object) bool { return spellableObject(obj, fl.pkg.tpkg) }) {
			spellElem = a
			break
		}
	}
	typeText := site.elementType
	if lit.Type == nil && typeText == "" {
		typeText = fl.defaultTypeText(spellElem, pos)
	}
	prefix, suffix := helper+"(&"+typeText, ")"
	back := typeText
	if producer != "" {
		if back == "" {
			back = fl.defaultTypeText(spellElem, pos)
		}
		prefix, suffix = "(*"+back+")("+helper+"((*"+producer+")(&"+typeText, ")))"
	}
	if !ptr {
		prefix, suffix = "(*"+prefix, suffix+")"
	}
	if fl.pkg.inDefault[lit] {
		fl.chargeDefaultFill(lit, len(prefix)+len(suffix))
	} else {
		r := span{start: fl.off(syntax.StartPos(lit)), end: fl.off(lit.Rbrace) + 1}
		fl.addT(r.start, r.end, cat(gen(prefix), fl.lazyText(r), gen(suffix)))
	}
	if lit.Type == nil {
		lit.Type = mustTypeExprAt(typeText, pos)
	}
	var arg syntax.Expr = at(&syntax.Operation{Op: syntax.And, X: lit}, pos)
	if producer != "" {
		arg = callOf(pos, fl.reparseDefault("(*"+producer+")", pos), []syntax.Expr{arg})
	}
	var native syntax.Expr = callOf(pos, fl.reparseDefault(helper, pos), []syntax.Expr{arg})
	if producer != "" {
		native = callOf(pos, fl.reparseDefault("(*"+back+")", pos), []syntax.Expr{native})
	}
	if !ptr {
		native = at(&syntax.ParenExpr{X: at(&syntax.Operation{Op: syntax.Mul, X: native}, pos)}, pos)
	}
	fl.carryType(native, lit)
	wraps[lit] = native
}

// emitPrivateDefaultHelpers generates, for each package-level type of this
// file whose checked defaults set unexported fields, the exported helper a
// literal in another package calls to apply them. Derived and generic types
// get their own helper over their own type parameters, so consumers infer
// the instantiation from the literal and never spell a private type.
func (fl *fileLower) emitPrivateDefaultHelpers() {
	info := fl.pkg.info
	if len(info.LogosFieldDefaults) == 0 && len(fl.pkg.tpkg.Imports()) == 0 {
		return
	}
	plan := fl.pkg.defaultFactoryPlan()
	for _, decl := range fl.file.DeclList {
		td, ok := decl.(*syntax.TypeDecl)
		if !ok || td.Name == nil || td.Name.Value == "_" {
			continue
		}
		if td.Alias {
			if token.IsExported(td.Name.Value) {
				if obj, ok := info.Defs[td.Name].(*types2.TypeName); ok {
					if alias, ok := obj.Type().(*types2.Alias); ok {
						fl.emitDerivedAliasDefaults(td, alias)
					}
				}
			}
			continue
		}
		if obj, ok := info.Defs[td.Name].(*types2.TypeName); ok {
			fl.emitDerivedElementDefaults(td, obj.Type().(*types2.Named))
		}
		name := plan[td.Name.Value]
		if name == "" {
			continue
		}
		self := privateDefaultSelf(info, td)
		if self == nil {
			continue
		}
		source := structDefaultRecords(info, self)
		const arg = "_logos_value"
		body := fl.privateDefaultHelperBody(source, plan, arg)
		if body == "" {
			continue
		}
		tparams := fl.defaultHelperParams(self.TypeParams())
		recv := "*" + td.Name.Value + fl.helperTypeArgs(self.TypeArgs())
		fl.addGeneratedDecls(td.Pos(), "func "+name+tparams+"("+arg+" "+recv+") "+recv+" {\n"+body+"\treturn "+arg+"\n}\n")
	}
}

func (fl *fileLower) defaultHelperParams(list *types2.TypeParamList) string {
	if list.Len() == 0 {
		return ""
	}
	params := make([]string, list.Len())
	for i := range params {
		params[i] = blankTypeParam(i) + " " + fl.privateDefaultType(list.At(i).Constraint())
	}
	return "[" + strings.Join(params, ", ") + "]"
}

func (fl *fileLower) defaultForwarderInstance(named *types2.Named) *types2.Named {
	list := named.TypeParams()
	if list.Len() == 0 {
		return named
	}
	targs := make([]types2.Type, list.Len())
	for i := range targs {
		tp := list.At(i)
		obj := types2.NewTypeName(tp.Obj().Pos(), fl.pkg.tpkg, blankTypeParam(i), nil)
		targs[i] = types2.NewTypeParam(obj, tp.Constraint())
	}
	instance, err := types2.Instantiate(fl.pkg.info.LogosContext, named, targs, false)
	if err != nil {
		base.Fatalf("logos: cannot instantiate derived collection %s: %v", named, err)
	}
	return instance.(*types2.Named)
}

func (fl *fileLower) defaultAliasForwarderInstance(alias *types2.Alias) *types2.Alias {
	list := alias.TypeParams()
	if list.Len() == 0 {
		return alias
	}
	targs := make([]types2.Type, list.Len())
	for i := range targs {
		tp := list.At(i)
		obj := types2.NewTypeName(tp.Obj().Pos(), fl.pkg.tpkg, blankTypeParam(i), nil)
		targs[i] = types2.NewTypeParam(obj, tp.Constraint())
	}
	instance, err := types2.Instantiate(fl.pkg.info.LogosContext, alias, targs, false)
	if err != nil {
		base.Fatalf("logos: cannot instantiate derived alias %s: %v", alias, err)
	}
	return instance.(*types2.Alias)
}

func typeMentionsTypeParam(typ types2.Type) bool {
	return !typeObjectsAllow(typ, func(obj types2.Object) bool {
		_, ok := obj.Type().(*types2.TypeParam)
		return !ok
	})
}

func elementTypeDecl(name, params, typ string) string {
	if params == "" {
		return "type " + name + " = " + typ + "\n"
	}
	return "type " + name + params + " " + typ + "\n"
}

func elementResultAlias(owner, path, field string) string {
	return facts.ElementDefaultName(owner, "R"+path, field)
}

func (fl *fileLower) elementResultParams(expr syntax.Expr, params string) string {
	if params == "" {
		return ""
	}
	var used string
	syntax.Inspect(expr, func(n syntax.Node) bool {
		if id, ok := n.(*syntax.Name); ok {
			if _, ok := fl.pkg.info.TypeOf(id).(*types2.TypeParam); ok {
				used = params
			}
		}
		return used == ""
	})
	return used
}

func (fl *fileLower) exportElementResult(typ types2.Type, alias, params, result string) string {
	if typeObjectsAllow(typ, func(obj types2.Object) bool {
		return obj.Pkg() == nil || obj.Pkg() == fl.pkg.tpkg && obj.Exported()
	}) {
		return ""
	}
	return "type " + alias + params + " = " + result + "\n"
}

func (fl *fileLower) emitDerivedElementDefaults(td *syntax.TypeDecl, named *types2.Named) {
	if _, ok := types2.Unalias(types2.LogosCtNamedRHS(named)).(*types2.Named); !ok {
		return
	}
	for elem := range facts.CollectionDefaults(fl.pkg.info, named) {
		if !elem.HasDefaults() {
			continue
		}
		pkg := elem.Owner.Obj().Pkg()
		qual := fl.typeQualifier()(pkg)
		if qual != "" {
			qual += "."
		}
		renamed := fl.defaultForwarderInstance(named)
		ctxt := fl.pkg.info.LogosContext
		owner := types2.LogosCtSubstituteNamed(elem.Owner, renamed, ctxt).(*types2.Named)
		params := fl.defaultHelperParams(named.TypeParams())
		self := fl.defaultTypeArgs(&defaultSite{}, renamed.TypeArgs())
		args := fl.defaultTypeArgs(&defaultSite{}, owner.TypeArgs())
		target := facts.ElementDefaultName(td.Name.Value, elem.Path, "")
		source := facts.ElementDefaultName(elem.Owner.Obj().Name(), elem.Path, "")
		private := false
		for field, fact := range elem.Fields {
			if fact != nil {
				owner, factory := factDefaultFactory(elem.Owner, *fact)
				if fl.checkedDefaultField(td.Pos(), elem.Type, field, owner, factory) == nil {
					continue
				}
			}
			private = private || !token.IsExported(field)
			original := ctDefaultField(elem.Type, field).Type()
			typ := types2.LogosCtSubstituteNamed(original, renamed, ctxt)
			alias := elementResultAlias(td.Name.Value, elem.Path, field)
			var baseAlias types2.Object
			if fact != nil {
				baseAlias = pkg.Scope().Lookup(elementResultAlias(elem.Owner.Obj().Name(), elem.Path, field))
			}
			var result, aliasParams string
			if baseAlias != nil {
				result = qual + baseAlias.Name()
				if a, ok := baseAlias.Type().(*types2.Alias); ok && a.TypeParams().Len() != 0 {
					result += args
					if owner != elem.Owner {
						aliasParams = params
					}
				}
			} else {
				result = fl.defaultTypeText(typ, syntax.Pos{})
				if typ != original {
					aliasParams = params
				}
			}
			fl.addGeneratedDecls(td.Pos(), fl.exportElementResult(typ, alias, aliasParams, result)+
				"func "+target+field+params+"() "+result+" { return "+qual+source+field+args+"() }\n")
		}
		if !private {
			continue
		}
		if pkg != fl.pkg.tpkg && !fl.validPrivateElementHelper(elem.Owner, elem.Path, elem.Type) {
			base.Errorf("%s: logos: missing or incompatible private default helper for %s", td.Pos().String(), elem.Owner)
			continue
		}
		result := elementResultAlias(td.Name.Value, elem.Path, "")
		baseResult := elementResultAlias(elem.Owner.Obj().Name(), elem.Path, "")
		fl.addGeneratedDecls(td.Pos(), elementTypeDecl(target, params, qual+source+args)+
			elementTypeDecl(result, params, qual+baseResult+args)+
			"func "+target+"_"+params+"(_logos_value *"+target+self+") "+result+self+" {\n"+
			"\treturn "+result+self+"("+qual+source+"_"+args+"((*"+qual+source+args+")(_logos_value)))\n}\n")
	}
}

func (fl *fileLower) emitDerivedAliasDefaults(td *syntax.TypeDecl, alias *types2.Alias) {
	alias = alias.Origin()
	if facts.AliasBase(alias) == alias {
		return
	}
	if _, isNamed := types2.Unalias(alias).(*types2.Named); isNamed {
		return
	}
	renamed := fl.defaultAliasForwarderInstance(alias)
	renamedOwner := facts.AliasBase(renamed)
	var renamedElems map[string]*types2.Struct
	if st, isStruct := types2.Unalias(renamedOwner).(*types2.Struct); isStruct {
		renamedElems = map[string]*types2.Struct{facts.AliasDefaultPath: st}
	} else {
		renamedElems = make(map[string]*types2.Struct)
		for path, st := range facts.DefaultElements(types2.Unalias(renamedOwner)) {
			renamedElems[path] = st
		}
	}
	params := fl.defaultHelperParams(alias.TypeParams())
	self := fl.defaultTypeArgs(&defaultSite{}, renamed.TypeArgs())
	args := fl.defaultTypeArgs(&defaultSite{}, renamedOwner.TypeArgs())
	ownerHasTP := typeMentionsTypeParam(renamedOwner)
	for elem := range facts.AliasDefaults(fl.pkg.info, alias) {
		if !elem.HasDefaults() {
			continue
		}
		renamedSt := renamedElems[elem.Path]
		if renamedSt == nil {
			continue
		}
		pkg := elem.Owner.Obj().Pkg()
		qual := fl.typeQualifier()(pkg)
		if qual != "" {
			qual += "."
		}
		target := facts.ElementDefaultName(td.Name.Value, elem.Path, "")
		source := facts.ElementDefaultName(elem.Owner.Obj().Name(), elem.Path, "")
		private := false
		for field, fact := range elem.Fields {
			if fact != nil {
				factOwner, factory := factDefaultFactory(elem.Owner, *fact)
				if fl.checkedDefaultField(td.Pos(), elem.Type, field, factOwner, factory) == nil {
					continue
				}
			}
			private = private || !token.IsExported(field)
			typ := ctDefaultField(renamedSt, field).Type()
			aliasName := elementResultAlias(td.Name.Value, elem.Path, field)
			var baseAlias types2.Object
			if fact != nil {
				baseAlias = pkg.Scope().Lookup(elementResultAlias(elem.Owner.Obj().Name(), elem.Path, field))
			}
			var result, aliasParams string
			if baseAlias != nil {
				result = qual + baseAlias.Name()
				if a, ok := baseAlias.Type().(*types2.Alias); ok && a.TypeParams().Len() != 0 {
					result += args
					if ownerHasTP {
						aliasParams = params
					}
				}
			} else {
				result = fl.defaultTypeText(typ, syntax.Pos{})
				if typeMentionsTypeParam(typ) {
					aliasParams = params
				}
			}
			fl.addGeneratedDecls(td.Pos(), fl.exportElementResult(typ, aliasName, aliasParams, result)+
				"func "+target+field+params+"() "+result+" { return "+qual+source+field+args+"() }\n")
		}
		if !private {
			continue
		}
		if pkg != fl.pkg.tpkg && !fl.validPrivateElementHelper(elem.Owner, elem.Path, elem.Type) {
			base.Errorf("%s: logos: missing or incompatible private default helper for %s", td.Pos().String(), elem.Owner)
			continue
		}
		result := elementResultAlias(td.Name.Value, elem.Path, "")
		baseResult := elementResultAlias(elem.Owner.Obj().Name(), elem.Path, "")
		fl.addGeneratedDecls(td.Pos(), elementTypeDecl(target, params, qual+source+args)+
			elementTypeDecl(result, params, qual+baseResult+args)+
			"func "+target+"_"+params+"(_logos_value *"+target+self+") "+result+self+" {\n"+
			"\treturn "+result+self+"("+qual+source+"_"+args+"((*"+qual+source+args+")(_logos_value)))\n}\n")
	}
}

func privateDefaultSelf(info *types2.Info, td *syntax.TypeDecl) *types2.Named {
	obj, _ := info.Defs[td.Name].(*types2.TypeName)
	if obj == nil {
		return nil
	}
	self, _ := obj.Type().(*types2.Named)
	if self == nil {
		return nil
	}
	tparams := self.TypeParams()
	if tparams.Len() == 0 {
		return self
	}
	targs := make([]types2.Type, tparams.Len())
	for i := range targs {
		targs[i] = tparams.At(i)
	}
	inst, _ := types2.Instantiate(info.LogosContext, self, targs, false)
	self, _ = inst.(*types2.Named)
	return self
}

func (fl *fileLower) privateDefaultHelperBody(source structDefaultSource, plan map[string]string, arg string) string {
	if source.named == nil {
		return ""
	}
	var body strings.Builder
	var typeArgs string
	for _, d := range source.checked {
		factory := plan[d.Owner+"."+d.Field]
		if !privateDefaultField(d) || factory == "" {
			continue
		}
		if body.Len() == 0 {
			typeArgs = fl.helperTypeArgs(source.named.TypeArgs())
		}
		body.WriteByte('\t')
		body.WriteString(arg)
		body.WriteByte('.')
		body.WriteString(d.Field)
		body.WriteString(" = ")
		body.WriteString(factory)
		body.WriteString(typeArgs)
		body.WriteString("()\n")
	}
	return body.String()
}

func (fl *fileLower) privateDefaultType(typ types2.Type) string {
	return types2.LogosTypeStringWithNames(typ, fl.typeQualifier(), func(obj *types2.TypeName) string {
		if tp, ok := obj.Type().(*types2.TypeParam); ok {
			return blankTypeParam(tp.Index())
		}
		return ""
	})
}

func (fl *fileLower) helperTypeArgs(args *types2.TypeList) string {
	if args.Len() == 0 {
		return ""
	}
	spelled := make([]string, args.Len())
	for i := range spelled {
		spelled[i] = fl.privateDefaultType(args.At(i))
	}
	return "[" + strings.Join(spelled, ", ") + "]"
}

func declTypeParams(td *syntax.TypeDecl) string {
	params := make([]string, len(td.TParamList))
	for i, p := range td.TParamList {
		name := declTypeParamName(i, p.Name)
		params[i] = name + " " + renderExpr(p.Type)
	}
	return "[" + strings.Join(params, ", ") + "]"
}

func declTypeParamName(i int, name *syntax.Name) string {
	if name != nil && name.Value != "_" {
		return name.Value
	}
	return blankTypeParam(i)
}

func declTypeArgs(td *syntax.TypeDecl) string {
	if len(td.TParamList) == 0 {
		return ""
	}
	args := make([]string, len(td.TParamList))
	for i, p := range td.TParamList {
		args[i] = declTypeParamName(i, p.Name)
	}
	return "[" + strings.Join(args, ", ") + "]"
}

func blankTypeParam(i int) string {
	return "_logos_tp" + strconv.Itoa(i)
}

func blankInterfaceTypeParams(n int) string {
	if n == 0 {
		return ""
	}
	params := make([]string, n)
	for i := range params {
		params[i] = blankTypeParam(i) + " interface{}"
	}
	return "[" + strings.Join(params, ", ") + "]"
}

func blankTypeArgs(n int) string {
	if n == 0 {
		return ""
	}
	args := make([]string, n)
	for i := range args {
		args[i] = blankTypeParam(i)
	}
	return "[" + strings.Join(args, ", ") + "]"
}
