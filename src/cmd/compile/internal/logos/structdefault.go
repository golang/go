// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package logos

import (
	"go/constant"
	"go/token"
	"slices"
	"strings"

	"cmd/compile/internal/base"
	"cmd/compile/internal/logos/facts"
	"cmd/compile/internal/syntax"
	"cmd/compile/internal/types2"
)

type defaultOwner interface {
	types2.Type
	Obj() *types2.TypeName
	TypeParams() *types2.TypeParamList
	TypeArgs() *types2.TypeList
}

type defaultElementKey struct {
	owner defaultOwner
	path  string
}

type defaultElement struct {
	defaultElementKey
	decl   *syntax.TypeDecl
	origin *types2.Struct
}

type structDefaultState struct {
	fields        map[defaultFieldKey]*types2.Var
	helpers       map[*types2.Named]string
	scopeNames    map[*types2.Package][]string
	defCount      int
	shadowNames   map[string][]*syntax.Name
	structCount   int
	localDefaults map[syntax.Node]bool
	litElements   map[*syntax.CompositeLit]defaultElement
	declElements  map[types2.Type][]defaultElement
	origins       map[defaultElementKey]*types2.Struct
}

func (pl *packageLower) defaultShadowed(name string) bool {
	state := &pl.defaults
	if state.defCount != len(pl.info.Defs) {
		state.defCount = len(pl.info.Defs)
		clear(state.shadowNames)
		for id := range pl.info.Defs {
			if id.Value != "new" && !strings.HasPrefix(id.Value, "LogosDefault_") {
				continue
			}
			if state.shadowNames == nil {
				state.shadowNames = make(map[string][]*syntax.Name)
			}
			state.shadowNames[id.Value] = append(state.shadowNames[id.Value], id)
		}
	}
	for _, id := range state.shadowNames[name] {
		if id.Value == name {
			return true
		}
	}
	return false
}

func (pl *packageLower) localDefaultNodes() map[syntax.Node]bool {
	state := &pl.defaults
	if state.structCount == len(pl.info.LogosFieldDefaults) {
		return state.localDefaults
	}
	state.structCount = len(pl.info.LogosFieldDefaults)
	clear(state.localDefaults)
	for _, defs := range pl.info.LogosFieldDefaults {
		for _, d := range defs {
			if d.Owner != "" || d.Default == nil {
				continue
			}
			if state.localDefaults == nil {
				state.localDefaults = make(map[syntax.Node]bool)
			}
			state.localDefaults[d.Default] = true
		}
	}
	return state.localDefaults
}

func (fl *fileLower) lowerStructDefaults() {
	// Respell marked zero literals first: the walk reaches literals inside
	// field defaults before stripFieldDefaults orphans them, and fill/
	// factory text then renders the respelled form on its own.
	fl.lowerTypeParamLits()
	fl.defaultDepScan()
	typeNames := fl.defaultTypeNames(fl.file)
	// Fill before strip: a composite literal inside a field default gets
	// its own missing fields here, so the factory body rendered from the
	// default subtree carries the inner defaults. The fill splice inside
	// the erased default span is dropped by stripFieldDefaults while the
	// appended elements stay in the subtree that renderDefault prints.
	wraps := make(map[syntax.Expr]syntax.Expr)
	syntax.Inspect(fl.file, func(n syntax.Node) bool {
		if lit, ok := n.(*syntax.CompositeLit); ok {
			fl.fillStructDefaults(lit, wraps)
		}
		return true
	})
	if len(wraps) != 0 {
		replaceInnerFirst(fl.file, wraps)
	}
	stripped := make(map[*syntax.FieldDefault]bool)
	syntax.Inspect(fl.file, func(n syntax.Node) bool {
		if st, ok := n.(*syntax.StructType); ok {
			fl.stripFieldDefaults(st, stripped, typeNames)
		}
		return true
	})
	fl.emitPrivateDefaultHelpers()
}

// lowerTypeParamLits respells an empty composite literal the checker admitted
// as a zero value — T{} for a type parameter, int{}, or an elided {} element —
// as *new(T): a concrete substitution in a comptime instance carries the real
// literal, while a plain generic emits the equivalent allocation.
func (fl *fileLower) lowerTypeParamLits() {
	if len(fl.pkg.info.LogosZeroLit) == 0 {
		return
	}
	// Field defaults never emit their source: stripFieldDefaults erases
	// the ` = default` span and renderDefault respells marked literals
	// for the generated text. Respelling one in place would only corrupt
	// the default node's end position for that erasure.
	defaults := map[syntax.Node]bool{}
	// A marked literal under a unary & needs the pointer form: indexing an
	// array literal by value is not addressable.
	underAddr := map[*syntax.CompositeLit]bool{}
	syntax.Inspect(fl.file, func(n syntax.Node) bool {
		if fd, ok := n.(*syntax.FieldDefault); ok && fd.Default != nil {
			defaults[fd.Default] = true
		}
		if op, ok := n.(*syntax.Operation); ok && op.Op == syntax.And && op.Y == nil {
			if lit, ok := syntax.Unparen(op.X).(*syntax.CompositeLit); ok {
				underAddr[lit] = true
			}
		}
		return true
	})
	localDefaults := fl.pkg.localDefaultNodes()
	conv := make(map[syntax.Expr]syntax.Expr)
	texts := make(map[syntax.Expr]string)
	syntax.Inspect(fl.file, func(n syntax.Node) bool {
		if localDefaults[n] {
			return false
		}
		if defaults[n] {
			// The default node itself is erased whole; descending still
			// respells a marked literal nested inside it ([]int{int{}}), and
			// its recorded edit inside the erased span is dropped by
			// stripFieldDefaults while the swapped node renders through
			// renderExpr for the generated factory and fill text.
			return true
		}
		lit, ok := n.(*syntax.CompositeLit)
		if !ok || len(lit.ElemList) != 0 || !fl.pkg.info.LogosZeroLit[lit] {
			return true
		}
		text := fl.zeroLitSpell(lit, underAddr[lit])
		node, ok := parseExprAt(text, lit.Pos())
		if !ok {
			base.Fatalf("logos: type parameter literal at %s cannot be respelled", lit.Pos().String())
		}
		fl.carryType(node, lit)
		conv[lit] = node
		texts[lit] = text
		// The respelled node's positions all equal the literal's, so span
		// walks (option wrap, group extents) would miscompute its extent;
		// pin the literal's real span so a later wrap covers the whole
		// respell and drains its splice into the wrap's fused text.
		litSpan := span{fl.off(syntax.StartPos(lit)), fl.off(syntax.EndPos(lit)) + 1}
		fl.wrapSpan[lit] = litSpan
		fl.wrapSpan[node] = litSpan
		return true
	})
	if len(conv) == 0 {
		return
	}
	w := cswWalker{
		info: fl.pkg.info,
		conv: conv,
		wrap: func(x, r syntax.Expr) {
			start := fl.off(leftmostOf(x))
			// EndPos of a composite literal is its `}` position, so +1 to
			// cover it.
			fl.addT(start, fl.off(syntax.EndPos(x))+1, gen(texts[x]))
		},
	}
	w.node(fl.file)
}

// zeroLitSpell renders the source form a marked zero literal rewrites to:
// *new(T), or an array-index form when a declaration in the file shadows
// the builtin new (the index names no identifier). The value form
// ([1](T){})[0] never takes the array's address, so a large element stays
// on the stack; under a surrounding & the addressable array-pointer form
// is required.
func (fl *fileLower) zeroLitSpell(lit *syntax.CompositeLit, addr bool) string {
	var spell string
	if lit.Type != nil {
		start := fl.off(syntax.StartPos(lit.Type))
		// The type ends at the last token before the literal's brace;
		// EndPos of an index type drops its `]`.
		spell = fl.textOf(span{start, lastTokenEnd(fl.src, start, fl.literalBrace(lit))}).s
	} else {
		spell = fl.defaultTypeText(fl.pkg.info.TypeOf(lit), lit.Pos())
	}
	if fl.pkg.defaultShadowed("new") {
		if addr {
			// Indexing an array pointer yields an addressable element, so
			// this form still works under a surrounding & (a plain array
			// literal's element does not).
			return "(&[1](" + spell + "){})[0]"
		}
		return "([1](" + spell + "){})[0]"
	}
	return "*new(" + spell + ")"
}

// typeSpell renders a checked type with the file's import qualification, for
// emitted code that must name it.
func (fl *fileLower) typeSpell(typ types2.Type) string {
	return types2.TypeString(typ, fl.typeQualifier())
}

// defaultTypeNames maps each package-level named struct type declaration in
// this file to its TypeDecl so defaults can bind to declaration-scope
// factories. Collection declarations also own their anonymous elements.
func (fl *fileLower) defaultTypeNames(file *syntax.File) map[*syntax.StructType]*syntax.TypeDecl {
	m := map[*syntax.StructType]*syntax.TypeDecl{}
	for _, d := range file.DeclList {
		td, ok := d.(*syntax.TypeDecl)
		if !ok || td.Name == nil {
			continue
		}
		if td.Alias {
			if len(fl.pkg.info.LogosFieldDefaults) != 0 && td.Name.Value != "_" {
				if obj, ok := fl.pkg.info.Defs[td.Name].(*types2.TypeName); ok {
					if alias, ok := obj.Type().(*types2.Alias); ok {
						fl.pkg.recordAliasDefaultElements(alias, td)
					}
				}
			}
			continue
		}
		var st *syntax.StructType
		switch t := td.Type.(type) {
		case *syntax.StructType:
			st = t
		case *syntax.AssertedStruct:
			st = t.Struct
		}
		if st != nil {
			m[st] = td
			continue
		}
		if len(fl.pkg.info.LogosFieldDefaults) == 0 || td.Name.Value == "_" {
			continue
		}
		if obj, ok := fl.pkg.info.Defs[td.Name].(*types2.TypeName); ok {
			fl.pkg.recordDefaultElements(obj.Type().(*types2.Named), td)
		}
	}
	return m
}

func (pl *packageLower) recordDeclDefaultElement(owner defaultOwner, path string, st *types2.Struct, decl *syntax.TypeDecl) {
	if len(pl.info.LogosFieldDefaults[st]) == 0 {
		return
	}
	key := defaultElementKey{owner: owner, path: path}
	elem := defaultElement{defaultElementKey: key, decl: decl}
	if pl.defaults.declElements == nil {
		pl.defaults.declElements = make(map[types2.Type][]defaultElement)
	}
	if !slices.ContainsFunc(pl.defaults.declElements[st], func(e defaultElement) bool {
		return e.defaultElementKey == key
	}) {
		pl.defaults.declElements[st] = append(pl.defaults.declElements[st], elem)
	}
	if owner.TypeParams().Len() != 0 {
		if pl.defaults.origins == nil {
			pl.defaults.origins = make(map[defaultElementKey]*types2.Struct)
		}
		pl.defaults.origins[key] = st
	}
}

func (pl *packageLower) recordAliasDefaultElements(alias *types2.Alias, decl *syntax.TypeDecl) {
	orig := alias.Origin()
	if facts.AliasBase(orig) != orig {
		return
	}
	unaliased := types2.Unalias(orig)
	if _, isNamed := unaliased.(*types2.Named); isNamed {
		return
	}
	if st, isStruct := unaliased.(*types2.Struct); isStruct {
		pl.recordDeclDefaultElement(orig, facts.AliasDefaultPath, st, decl)
		return
	}
	for path, st := range facts.DefaultElements(unaliased) {
		pl.recordDeclDefaultElement(orig, path, st, decl)
	}
}

// Use the checked element itself, never structural equality. Distinct
// declarations (including a map's key and value) may have the same shape.
func (pl *packageLower) recordDefaultElements(owner *types2.Named, decl *syntax.TypeDecl) {
	if decl == nil {
		return
	}
	rhs := types2.LogosCtNamedRHS(owner)
	for path, st := range facts.DefaultElements(rhs) {
		pl.recordDeclDefaultElement(owner, path, st, decl)
	}
}

func (pl *packageLower) setLitDefaultElement(lit *syntax.CompositeLit, elem defaultElement) {
	if pl.defaults.litElements == nil {
		pl.defaults.litElements = make(map[*syntax.CompositeLit]defaultElement)
	}
	pl.defaults.litElements[lit] = elem
}

func (pl *packageLower) resolveLitDefaultElement(owner, generic defaultOwner, path string, st *types2.Struct) (defaultElement, bool) {
	key := defaultElementKey{owner: owner, path: path}
	elem := defaultElement{defaultElementKey: key}
	if pkgLocal(owner, pl.tpkg) {
		if generic == nil {
			var matched bool
			for _, de := range pl.defaults.declElements[st] {
				if de.defaultElementKey == key {
					elem = de
					matched = true
					break
				}
			}
			if !matched {
				return defaultElement{}, false
			}
		}
	} else if !pl.importedOwnerHasDefaults(owner, path) {
		return defaultElement{}, false
	}
	if generic != nil {
		// Substitution can rebuild an anonymous struct. Pair the actual
		// checked element with its declaration by owner and path.
		elem.origin = pl.defaults.origins[defaultElementKey{owner: generic, path: path}]
		if elem.origin == nil {
			return defaultElement{}, false
		}
	}
	return elem, true
}

func (pl *packageLower) bindCompositeLitElements(outer *syntax.CompositeLit, owner defaultOwner) {
	var rhs types2.Type
	var generic defaultOwner
	switch o := owner.(type) {
	case *types2.Named:
		rhs = o.Underlying()
		if o.Obj().Pkg() == pl.tpkg {
			o = facts.CollectionBase(o)
			owner = o
		}
		if o.Obj().Pkg() == pl.tpkg && o.TypeArgs().Len() != 0 && len(pl.defaults.origins) != 0 {
			generic = o.Origin()
		}
	case *types2.Alias:
		if _, isNamed := types2.Unalias(o).(*types2.Named); isNamed {
			return
		}
		rhs = types2.Unalias(o)
		if o.Obj().Pkg() == pl.tpkg && o.TypeArgs().Len() != 0 && len(pl.defaults.origins) != 0 {
			generic = o.Origin()
		}
	default:
		return
	}
	pkg := owner.Obj().Pkg()
	if pkg == nil {
		return
	}
	if pkg == pl.tpkg {
		if generic == nil && len(pl.defaults.declElements) == 0 {
			return
		}
	} else if f, _ := facts.Lookup(pkg.Path()); f == nil || len(f.Defaults) == 0 {
		return
	}
	var walk func(expr syntax.Expr, typ types2.Type, path string)
	walk = func(expr syntax.Expr, typ types2.Type, path string) {
		if expr == nil || typ == nil {
			return
		}
		expr = syntax.Unparen(expr)
		if op, ok := expr.(*syntax.Operation); ok && op.Op == syntax.And && op.Y == nil {
			if ptr, ok := types2.Unalias(typ).(*types2.Pointer); ok {
				walk(op.X, ptr.Elem(), path+"D")
			}
			return
		}
		cl, ok := expr.(*syntax.CompositeLit)
		if !ok || (path != "" && cl.Type != nil) {
			return
		}
		switch t := types2.Unalias(typ).(type) {
		case *types2.Array:
			for _, el := range cl.ElemList {
				if kv, ok := syntax.Unparen(el).(*syntax.KeyValueExpr); ok {
					el = kv.Value
				}
				walk(el, t.Elem(), path+"E")
			}
		case *types2.Slice:
			for _, el := range cl.ElemList {
				if kv, ok := syntax.Unparen(el).(*syntax.KeyValueExpr); ok {
					el = kv.Value
				}
				walk(el, t.Elem(), path+"E")
			}
		case *types2.Map:
			for _, el := range cl.ElemList {
				if kv, ok := syntax.Unparen(el).(*syntax.KeyValueExpr); ok {
					walk(kv.Key, t.Key(), path+"K")
					walk(kv.Value, t.Elem(), path+"E")
				}
			}
		case *types2.Pointer:
			walk(cl, t.Elem(), path+"D")
		case *types2.Struct:
			if path == "" || cl.Type != nil {
				return
			}
			if elem, ok := pl.resolveLitDefaultElement(owner, generic, path, t); ok {
				pl.setLitDefaultElement(cl, elem)
			}
		}
	}
	walk(outer, rhs, "")
}

// defaultFactoryPlan resolves each owner.field default pair in this package
// to the emitted factory symbol, and each type with private defaults to its
// helper symbol. A name that another generated name, a package-scope
// declaration, or an import in any file already binds gets the next
// deterministic suffix, so every factory and helper exists under the name
// that fact rows export and importers find.
func (pl *packageLower) defaultFactoryPlan() map[string]string {
	if pl.factoryPlan != nil {
		return pl.factoryPlan
	}
	plan := facts.FactoryNamePlan(pl.info, pl.tpkg)
	pl.factoryPlan = plan
	if len(plan) == 0 {
		return plan
	}
	used := make(map[string]bool, len(plan))
	for _, symbol := range plan {
		used[symbol] = true
	}
	scope := pl.tpkg.Scope()
	for _, name := range scope.Names() {
		obj, ok := scope.Lookup(name).(*types2.TypeName)
		if !ok || obj.IsAlias() {
			continue
		}
		if _, ok := obj.Type().Underlying().(*types2.Struct); !ok {
			continue
		}
		source := structDefaultRecords(pl.info, obj.Type())
		if !slices.ContainsFunc(source.checked, privateDefaultField) {
			continue
		}
		for symbol := range privateDefaultHelperNames(name) {
			if used[symbol] || scope.Lookup(symbol) != nil || facts.ImportBinds(pl.tpkg, symbol) {
				continue
			}
			plan[name] = symbol
			used[symbol] = true
			break
		}
	}
	return plan
}

// typeQualifier uses this file's import spellings for generated types.
func (fl *fileLower) typeQualifier() types2.Qualifier {
	return func(p *types2.Package) string {
		if p == nil || p == fl.pkg.tpkg {
			return ""
		}
		q := fl.synthQualifier(p)
		if q == "." {
			return ""
		}
		return q
	}
}

func pkgLocal(owner defaultOwner, tpkg *types2.Package) bool {
	return owner != nil && owner.Obj().Pkg() == tpkg
}

func syntaxContains(root, target syntax.Node) bool {
	if root == nil || target == nil {
		return false
	}
	found := false
	syntax.Inspect(root, func(n syntax.Node) bool {
		if found || n == nil {
			return false
		}
		if n == target {
			found = true
			return false
		}
		return true
	})
	return found
}

type strippedFieldDefault struct {
	name string
	fd   *syntax.FieldDefault
}

func (fl *fileLower) stripFieldDefaults(st *syntax.StructType, stripped map[*syntax.FieldDefault]bool, typeNames map[*syntax.StructType]*syntax.TypeDecl) {
	plan := fl.pkg.defaultFactoryPlan()
	td := typeNames[st]
	stTyp := fl.pkg.info.TypeOf(st)
	declElems := fl.pkg.defaults.declElements[stTyp]
	var fields []strippedFieldDefault
	for i, f := range st.FieldList {
		fd, ok := f.Type.(*syntax.FieldDefault)
		if !ok {
			continue
		}
		f.Type = fd.Type
		if !stripped[fd] {
			stripped[fd] = true
			typeEnd := fl.off(fd.Pos())
			end := fl.fieldDefaultEnd(st, i, fd, typeEnd)
			// The default's source span is gone: an edit recorded inside
			// it — the respell of a marked zero literal like `= int{}` —
			// would overlap the erasure. The respelled form still reaches
			// generated factory text through renderDefault.
			fl.dropInner(span{typeEnd, end})
			fl.add(typeEnd, end, "")
		}
		if f.Name != nil && f.Name.Value != "_" {
			fields = append(fields, strippedFieldDefault{name: f.Name.Value, fd: fd})
		}
	}
	if len(fields) == 0 {
		return
	}
	emitFor := func(ownerDecl *syntax.TypeDecl, elem defaultElement) {
		if ownerDecl == nil || ownerDecl.Name == nil {
			return
		}
		var tparams, targs string
		// A struct declared outside its generic container cannot spell the
		// container's type parameters or rely on its declaration file's
		// imports, and predeclared "any" may be shadowed by a package decl.
		useFreshOwnerParams := elem.owner != nil && elem.owner.TypeParams().Len() != 0 && !syntaxContains(ownerDecl, st)
		if useFreshOwnerParams {
			tparams = blankInterfaceTypeParams(elem.owner.TypeParams().Len())
			targs = blankTypeArgs(elem.owner.TypeParams().Len())
		} else if len(ownerDecl.TParamList) != 0 {
			tparams = declTypeParams(ownerDecl)
			targs = declTypeArgs(ownerDecl)
		}
		var private strings.Builder
		for _, item := range fields {
			fd := item.fd
			// Grouped fields (A, B int = v) share one FieldDefault: each name
			// still needs its own factory.
			fname := plan[ownerDecl.Name.Value+"."+item.name]
			if elem.decl != nil {
				fname = facts.ElementDefaultName(ownerDecl.Name.Value, elem.path, item.name)
			}
			if fname == "" {
				continue
			}
			if elem.decl != nil && !token.IsExported(item.name) {
				private.WriteString("\t_logos_value.")
				private.WriteString(item.name)
				private.WriteString(" = ")
				private.WriteString(fname)
				private.WriteString(targs)
				private.WriteString("()\n")
			}
			target := fl.pkg.info.TypeOf(fd.Type)
			result := fl.defaultTypeText(target, syntax.Pos{})
			value := fl.renderDefault(fd.Default, target, defaultBinding{})
			body := tparams + "() " + result + " {\n\treturn " + value + "\n}\n"
			factory := "func " + fname + body
			if elem.decl != nil {
				alias := elementResultAlias(ownerDecl.Name.Value, elem.path, item.name)
				params := fl.elementResultParams(fd.Type, tparams)
				factory = fl.exportElementResult(target, alias, params, result) + factory
			}
			fl.addGeneratedDecls(fd.Pos(), factory)
			if fl.pkg.defaultShadowed(fname) {
				fl.addGeneratedDecls(fd.Pos(), "func _logos_default_"+fname+body)
			}
		}
		if private.Len() == 0 {
			return
		}
		literal := facts.ElementDefaultName(ownerDecl.Name.Value, elem.path, "")
		pointer := elementResultAlias(ownerDecl.Name.Value, elem.path, "")
		shape := fl.defaultTypeText(stTyp, syntax.Pos{})
		pointee := shape
		if tparams == "" {
			pointee = literal
		}
		fl.addGeneratedDecls(st.Pos(), elementTypeDecl(literal, tparams, shape)+
			elementTypeDecl(pointer, tparams, "*"+pointee)+
			"func "+literal+"_"+tparams+"(_logos_value *"+literal+targs+") "+pointer+targs+" {\n"+
			private.String()+"\treturn (*"+pointee+")(_logos_value)\n}\n")
	}
	if td != nil {
		emitFor(td, defaultElement{})
		return
	}
	for _, elem := range declElems {
		emitFor(elem.decl, elem)
	}
}

func (fl *fileLower) fieldDefaultEnd(st *syntax.StructType, i int, fd *syntax.FieldDefault, from int) int {
	if i < len(st.TagList) && st.TagList[i] != nil {
		return lastTokenEnd(fl.src, from, fl.off(st.TagList[i].Pos()))
	}
	return fl.exprEndOf(fd.Default)
}

type structDefault struct {
	field string
	text  string
	// key is "owner.field" when text is a package factory call, so a fill
	// inside a default subtree can tell whether the call re-enters an
	// enclosing default; "" when the text is the rendered default itself.
	key string
}

// defFillBudget caps the text fills append inside field-default subtrees.
// Chained local defaults render the already-expanded earlier level again,
// so without a bound a short chain multiplies into unbounded output.
const defFillBudget = 1 << 20

// defaultDepScan records, for every composite literal sitting inside a
// field default's subtree, which enclosing defaulted fields of named
// package types contain it, and the factory keys each such field's subtree
// directly requires. A fill that would emit a factory call reaching one of
// its enclosing keys makes that factory recursive — it never terminates —
// so the literal is reported instead of filled.
func (fl *fileLower) defaultDepScan() {
	if fl.pkg.defScanned {
		return
	}
	fl.pkg.defScanned = true
	typeMaps := make([]map[*syntax.StructType]*syntax.TypeDecl, len(fl.pkg.files))
	for i, file := range fl.pkg.files {
		typeMaps[i] = fl.defaultTypeNames(file)
	}
	for i, file := range fl.pkg.files {
		fl.defaultDepScanFile(file, typeMaps[i])
	}
}

// defaultDepScanFile records the default-subtree literals and factory
// edges of one file; defEdges spans files, so a cycle through defaults
// declared in different files still closes.
func (fl *fileLower) defaultDepScanFile(file *syntax.File, typeNames map[*syntax.StructType]*syntax.TypeDecl) {
	syntax.Inspect(file, func(n syntax.Node) bool {
		st, ok := n.(*syntax.StructType)
		if !ok {
			return true
		}
		td := typeNames[st]
		for _, f := range st.FieldList {
			fd, ok := f.Type.(*syntax.FieldDefault)
			if !ok || fd.Default == nil {
				continue
			}
			var keys []string
			if f.Name != nil && f.Name.Value != "_" {
				if td != nil && td.Name != nil {
					keys = []string{td.Name.Value + "." + f.Name.Value}
				} else {
					for _, elem := range fl.pkg.defaults.declElements[fl.pkg.info.TypeOf(st)] {
						if elem.decl != nil && elem.decl.Name != nil {
							keys = append(keys, elem.decl.Name.Value+"."+elem.path+"."+f.Name.Value)
						}
					}
				}
			}
			syntax.Inspect(fd.Default, func(m syntax.Node) bool {
				if c, ok := m.(*syntax.CallExpr); ok && unsafeLayoutCall(c, fl.pkg.info) {
					// unsafe layout calls do not evaluate operands:
					// their argument literals never evaluate, so they
					// create no factory dependency. They still join
					// inDefault: their text is copied into each emitted
					// default, which the expansion budget must charge.
					syntax.Inspect(c, func(u syntax.Node) bool {
						if l, ok := u.(*syntax.CompositeLit); ok {
							if fl.pkg.inDefault == nil {
								fl.pkg.inDefault = map[*syntax.CompositeLit]bool{}
							}
							fl.pkg.inDefault[l] = true
						}
						return true
					})
					return false
				}
				lit, ok := m.(*syntax.CompositeLit)
				if !ok {
					return true
				}
				if fl.pkg.inDefault == nil {
					fl.pkg.inDefault = map[*syntax.CompositeLit]bool{}
				}
				fl.pkg.inDefault[lit] = true
				if len(keys) == 0 {
					return true
				}
				if fl.pkg.defInside == nil {
					fl.pkg.defInside = map[*syntax.CompositeLit][]string{}
				}
				fl.pkg.defInside[lit] = append(fl.pkg.defInside[lit], keys...)
				missing, _ := fl.missingDefaults(lit, true)
				for _, d := range missing {
					if d.key == "" {
						continue
					}
					if fl.pkg.defEdges == nil {
						fl.pkg.defEdges = map[string]map[string]bool{}
					}
					for _, key := range keys {
						if fl.pkg.defEdges[key] == nil {
							fl.pkg.defEdges[key] = map[string]bool{}
						}
						fl.pkg.defEdges[key][d.key] = true
					}
				}
				return true
			})
		}
		return true
	})
}

func unsafeLayoutCall(c *syntax.CallExpr, info *types2.Info) bool {
	switch f := syntax.Unparen(c.Fun).(type) {
	case *syntax.SelectorExpr:
		switch f.Sel.Value {
		case "Sizeof", "Alignof", "Offsetof":
		default:
			return false
		}
		n, ok := f.X.(*syntax.Name)
		if !ok {
			return false
		}
		pn, ok := info.Uses[n].(*types2.PkgName)
		return ok && pn.Imported().Path() == "unsafe"
	case *syntax.Name:
		switch f.Value {
		case "Sizeof", "Alignof", "Offsetof":
			_, ok := info.Uses[f].(*types2.Builtin)
			return ok
		}
	}
	return false
}

// defReaches reports whether the factory key can reach any of the named
// keys through the default dependency edges — a fill emitting that factory
// inside one of those defaults would make it recursive.
func (fl *fileLower) defReaches(key string, targets []string) bool {
	seen := map[string]bool{}
	var visit func(k string) bool
	visit = func(k string) bool {
		if seen[k] {
			return false
		}
		seen[k] = true
		for _, t := range targets {
			if k == t {
				return true
			}
		}
		for next := range fl.pkg.defEdges[k] {
			if visit(next) {
				return true
			}
		}
		return false
	}
	return visit(key)
}

func (fl *fileLower) fillStructDefaults(lit *syntax.CompositeLit, wraps map[syntax.Expr]syntax.Expr) {
	if fl.pkg.inDefault[lit] && fl.defFillOver {
		// The expansion budget already reported: stop rendering nested
		// defaults instead of doing the remaining exponential work.
		return
	}
	if fl.hasSpread(lit) {
		// Spread lowering emits its initializer and its text together. A
		// generated default has no source span to reuse as a spread operand.
		return
	}
	missing, site := fl.missingDefaults(lit, false)
	if targets := fl.pkg.defInside[lit]; len(targets) != 0 {
		keep := missing[:0]
		for _, d := range missing {
			if d.key != "" && fl.defReaches(d.key, targets) {
				base.Errorf("%s: logos: field default %s of %s is recursive", lit.Pos().String(), d.field, d.key)
				continue
			}
			keep = append(keep, d)
		}
		missing = keep
	}
	if len(missing) != 0 {
		native, text := fl.structDefaultFields(lit.Pos(), missing)
		lit.ElemList = append(native, lit.ElemList...)
		lit.NKeys += len(native)
		brace := fl.literalBrace(lit)
		fl.add(brace+1, brace+1, text)
		fl.chargeDefaultFill(lit, len(text))
	}
	if site.private {
		fl.wrapPrivateDefaults(lit, wraps, &site)
	}
}

func (fl *fileLower) chargeDefaultFill(lit *syntax.CompositeLit, n int) {
	if !fl.pkg.inDefault[lit] {
		return
	}
	fl.defFillBytes += n
	if fl.defFillBytes > defFillBudget && !fl.defFillOver {
		fl.defFillOver = true
		base.Errorf("%s: logos: nested field defaults exceed the %d-byte expansion budget", lit.Pos().String(), defFillBudget)
	}
}

func (fl *fileLower) structDefaultFields(pos syntax.Pos, defaults []structDefault) ([]syntax.Expr, string) {
	var text strings.Builder
	var native []syntax.Expr
	for _, d := range defaults {
		value := fl.reparseDefault(d.text, pos)
		native = append(native, at(&syntax.KeyValueExpr{
			Key:   nameOf(pos, d.field),
			Value: value,
		}, pos))
		text.WriteString(d.field + ": " + d.text + ", ")
	}
	return native, text.String()
}

// missingDefaults returns the field defaults a literal omits. keysOnly
// keeps the factory keys but skips rendering default text: the
// dependency scan calls it on literals of other files, whose positions
// this file's line table cannot resolve.
func (fl *fileLower) missingDefaults(lit *syntax.CompositeLit, keysOnly bool) ([]structDefault, defaultSite) {
	var site defaultSite
	t := fl.pkg.info.TypeOf(lit)
	if t == nil {
		return nil, site
	}
	u, _ := ctLiteralType(lit, t)
	st, _ := structUnderlying(u).(*types2.Struct)
	if st == nil {
		if named, ok := u.(*types2.Named); ok {
			fl.pkg.bindCompositeLitElements(lit, named)
		} else if alias := fl.pkg.resolveContainerAliasOwner(lit, t); alias != nil {
			fl.pkg.bindCompositeLitElements(lit, alias)
		}
		return nil, site
	}
	source := structDefaultRecords(fl.pkg.info, u)
	var owner defaultOwner
	if n, ok := u.(*types2.Named); ok {
		owner = n
	}
	var elem defaultElement
	if owner == nil {
		if bound, ok := fl.pkg.defaults.litElements[lit]; ok && lit.Type == nil {
			elem = bound
			owner = elem.owner
		} else if resolved, ok := fl.pkg.resolveStructAliasElement(lit, t, st); ok {
			elem = resolved
			owner = elem.owner
			if owner.Obj().Pkg() != fl.pkg.tpkg {
				fl.pkg.setLitDefaultElement(lit, elem)
			}
		}
		if elem.origin != nil {
			source.checked = fl.pkg.info.LogosFieldDefaults[elem.origin]
		}
	}
	var imported []facts.DefaultFact
	if len(source.checked) == 0 && len(source.archived) == 0 && owner != nil && !keysOnly {
		pkg := owner.Obj().Pkg()
		if pkg != nil && pkg != fl.pkg.tpkg {
			if f, ok := facts.Lookup(pkg.Path()); ok && f != nil {
				imported = f.Defaults
			}
		}
	}
	if len(source.checked) == 0 && len(source.archived) == 0 && len(imported) == 0 {
		return nil, site
	}
	present := make(map[string]bool)
	for _, spread := range fl.pkg.info.LogosSpreads[lit] {
		for _, name := range spread.Fields {
			present[name] = true
		}
	}
	for _, e := range lit.ElemList {
		if _, ok := e.(*syntax.SpreadExpr); ok {
			continue
		}
		kv, ok := syntax.Unparen(e).(*syntax.KeyValueExpr)
		if !ok {
			return nil, site
		}
		if key, ok := syntax.Unparen(kv.Key).(*syntax.Name); ok {
			present[key.Value] = true
		}
	}
	site.pos = lit.Pos()
	var out []structDefault
	for _, d := range source.checked {
		if present[d.Field] {
			continue
		}
		sd := structDefault{field: d.Field}
		if d.Owner != "" {
			sd.key = d.Owner + "." + d.Field
		} else if pkgLocal(elem.owner, fl.pkg.tpkg) {
			sd.key = elem.owner.Obj().Name() + "." + elem.path + "." + d.Field
		}
		if !keysOnly {
			if elem.origin != nil {
				name := facts.ElementDefaultName(owner.Obj().Name(), elem.path, d.Field)
				sd.text = fl.defaultFactoryCall(&site, name, fl.pkg.tpkg, owner.TypeArgs())
			} else if name := fl.pkg.defaultFactoryPlan()[sd.key]; name != "" && source.named != nil {
				sd.text = fl.defaultFactoryCall(&site, name, fl.pkg.tpkg, source.named.TypeArgs())
			} else {
				field := ctDefaultField(st, d.Field)
				sd.text = fl.renderDefault(d.Default, field.Type(), defaultBinding{pos: lit.Pos(), owner: source.named})
			}
		}
		out = append(out, sd)
	}
	if keysOnly {
		return out, site
	}
	addImported := func(name string, factory *types2.Func, fact *facts.DefaultFact) {
		if present[name] || name == "_" {
			return
		}
		var factOwner defaultOwner
		if source.named != nil {
			factOwner = source.named
		}
		if fact != nil {
			factOwner, factory = factDefaultFactory(owner, *fact)
		}
		field := fl.checkedDefaultField(lit.Pos(), st, name, factOwner, factory)
		if field == nil {
			return
		}
		if !field.Exported() && field.Pkg() != fl.pkg.tpkg {
			site.private = true
			return
		}
		text := fl.defaultFactoryCall(&site, factory.Name(), factory.Pkg(), factOwner.TypeArgs())
		out = append(out, structDefault{field: name, text: text})
	}
	for _, d := range source.archived {
		addImported(d.Field, d.Factory, nil)
	}
	if len(imported) != 0 {
		object := owner.Obj().Name()
		if elem.owner == owner {
			object += "." + elem.path
		}
		for i := range imported {
			d := &imported[i]
			if d.Type == object {
				addImported(d.Field, nil, d)
			}
		}
	}
	return out, site
}

func (fl *fileLower) literalBrace(lit *syntax.CompositeLit) int {
	if lit.Type == nil {
		return fl.off(lit.Pos())
	}
	brace := -1
	depth := 0
	typeBrace := false
	scanSegment(fl.src, fl.off(syntax.StartPos(lit.Type)), len(fl.src), func(t tok) bool {
		if t.comment || t.auto {
			return true
		}
		switch t.kind {
		case token.STRUCT, token.INTERFACE:
			typeBrace = true
			return true
		case token.LBRACE:
			if !typeBrace && depth == 0 {
				brace = t.start
				return false
			}
			depth++
		case token.RBRACE:
			depth--
		}
		typeBrace = false
		return true
	})
	if brace < 0 {
		base.Fatalf("logos: composite literal at %s has no {", lit.Pos().String())
	}
	return brace
}

func (fl *fileLower) reparseDefault(text string, pos syntax.Pos) syntax.Expr {
	file, err := syntax.Parse(syntax.NewFileBase("logos-default"), strings.NewReader("package logosdefault\nvar _ = "+text), nil, nil, 0)
	if err != nil || file == nil || len(file.DeclList) != 1 {
		base.Fatalf("logos: cannot reparse default %q", text)
	}
	decl, ok := file.DeclList[0].(*syntax.VarDecl)
	if !ok || decl.Values == nil {
		base.Fatalf("logos: cannot reparse default %q", text)
	}
	value := decl.Values
	syntax.Inspect(value, func(n syntax.Node) bool {
		if n != nil {
			n.SetPos(pos)
		}
		return true
	})
	return value
}

func (r *ctReducer) copyCtStructDefaultFacts(st, _ *syntax.StructType, f *ctFrame) {
	typ, _ := f.info.TypeOf(st).(*types2.Struct)
	var defs []types2.LogosFieldDefault
	for _, d := range f.info.LogosFieldDefaults[typ] {
		if d.Owner != "" {
			continue
		}
		value, ok := f.nodes[d.Default].(syntax.Expr)
		if !ok {
			r.invalid(d.Default, "missing reduced field default")
			continue
		}
		d.Default = value
		defs = append(defs, d)
	}
	if len(defs) != 0 {
		if r.info.LogosFieldDefaults == nil {
			r.info.LogosFieldDefaults = make(map[*types2.Struct][]types2.LogosFieldDefault)
		}
		r.info.LogosFieldDefaults[typ] = defs
	}
}

func (w ctWalker) ctStructDefaultType(st *syntax.StructType) {
	for _, field := range st.FieldList {
		if d, ok := field.Type.(*syntax.FieldDefault); ok {
			field.Type = d.Type
		}
	}
}

func (w ctWalker) ctStructDefault(lit *syntax.CompositeLit) (syntax.Expr, []syntax.Stmt, bool) {
	info := w.fl.pkg.info
	typ := info.TypeOf(lit)
	if info.LogosZeroLit[lit] {
		return w.ctZeroLiteral(lit, typ), nil, true
	}
	if typ == nil {
		return nil, nil, false
	}
	elem, addr := ctLiteralType(lit, typ)
	defaults := w.ctStructDefaultFields(lit, elem, elem, nil)
	if w.fl.hasSpread(lit) {
		e, pre := w.ctStructSpread(lit, elem, defaults, addr)
		return e, pre, true
	}
	fields := defaults.fields
	if len(fields) == 0 {
		return nil, nil, false
	}
	pre := w.literalValues(lit)
	if len(pre) != 0 {
		st := structUnderlying(elem).(*types2.Struct)
		var defaults []syntax.Stmt
		for _, el := range fields {
			pair := el.(*syntax.KeyValueExpr)
			name := w.nextArg()
			pos := pair.Pos()
			d := at(&syntax.VarDecl{
				NameList: []*syntax.Name{nameOf(pos, name)},
				Type:     w.fl.ctTypeExpr(pos, ctDefaultField(st, pair.Key.(*syntax.Name).Value).Type()),
				Values:   pair.Value,
			}, pos)
			defaults = append(defaults, at(&syntax.DeclStmt{DeclList: []syntax.Decl{d}}, pos))
			pair.Value = nameOf(pos, name)
		}
		pre = append(defaults, pre...)
	}
	lit.Type = w.fl.ctTypeExpr(lit.Pos(), elem)
	out := lit
	if defaults.private {
		amended := *lit
		out = &amended
		w.fl.ct.bindOwnedLiteral(out)
	}
	out.ElemList = append(fields, lit.ElemList...)
	out.NKeys += len(fields)
	if addr {
		return at(&syntax.Operation{Op: syntax.And, X: out}, lit.Pos()), pre, true
	}
	return out, pre, true
}

func (w ctWalker) ctZeroLiteral(lit *syntax.CompositeLit, typ types2.Type) syntax.Expr {
	if typ == nil {
		w.reject(lit, "missing checked type of zero literal")
		return lit
	}
	pos := lit.Pos()
	zero := callOf(pos, w.fl.ctBuiltin(pos, "new"), []syntax.Expr{w.fl.ctTypeExpr(pos, typ)})
	return at(&syntax.Operation{Op: syntax.Mul, X: zero}, pos)
}

func ctDefaultBase(typ types2.Type) types2.Type {
	for {
		switch t := types2.Unalias(typ).(type) {
		case *types2.ConstView:
			typ = t.Elem
		case *types2.ReadonlyDescendants:
			typ = t.Elem
		default:
			return t
		}
	}
}

func ctLiteralType(lit *syntax.CompositeLit, typ types2.Type) (types2.Type, bool) {
	typ = ctDefaultBase(typ)
	if lit.Type == nil {
		if ptr, ok := typ.Underlying().(*types2.Pointer); ok {
			return ctDefaultBase(ptr.Elem()), true
		}
	}
	return typ, false
}

func unwrapLitRawType(lit *syntax.CompositeLit, typ types2.Type) types2.Type {
	for {
		switch t := typ.(type) {
		case *types2.ConstView:
			typ = t.Elem
		case *types2.ReadonlyDescendants:
			typ = t.Elem
		case *types2.Pointer:
			if lit.Type != nil {
				return typ
			}
			typ = t.Elem()
		case *types2.Alias:
			switch u := types2.Unalias(t).(type) {
			case *types2.ConstView:
				typ = u.Elem
			case *types2.ReadonlyDescendants:
				typ = u.Elem
			case *types2.Pointer:
				if lit.Type != nil {
					return typ
				}
				if _, bareStruct := u.Elem().(*types2.Struct); bareStruct {
					return typ
				}
				typ = u.Elem()
			default:
				return typ
			}
		default:
			return typ
		}
	}
}

func structAliasOwner(lit *syntax.CompositeLit, typ types2.Type) *types2.Alias {
	if alias, ok := unwrapLitRawType(lit, typ).(*types2.Alias); ok {
		if _, isStruct := types2.Unalias(alias).(*types2.Struct); isStruct {
			return alias
		}
	}
	return nil
}

func containerAliasOwner(lit *syntax.CompositeLit, typ types2.Type) *types2.Alias {
	if alias, ok := unwrapLitRawType(lit, typ).(*types2.Alias); ok {
		switch types2.Unalias(alias).(type) {
		case *types2.Array, *types2.Slice, *types2.Map, *types2.Pointer:
			return alias
		}
	}
	return nil
}

func (pl *packageLower) importedOwnerHasDefaults(owner defaultOwner, exactPath string) bool {
	if owner == nil {
		return false
	}
	if _, isAlias := owner.(*types2.Alias); isAlias && !owner.Obj().Exported() {
		return false
	}
	pkg := owner.Obj().Pkg()
	if pkg == nil || pkg == pl.tpkg {
		return false
	}
	f, ok := facts.Lookup(pkg.Path())
	if !ok || f == nil || len(f.Defaults) == 0 {
		return false
	}
	if exactPath != "" {
		want := owner.Obj().Name() + "." + exactPath
		for i := range f.Defaults {
			if f.Defaults[i].Type == want {
				return true
			}
		}
		return false
	}
	prefix := owner.Obj().Name() + "."
	for i := range f.Defaults {
		if strings.HasPrefix(f.Defaults[i].Type, prefix) {
			return true
		}
	}
	return false
}

func (pl *packageLower) resolveStructAliasElement(lit *syntax.CompositeLit, typ types2.Type, st *types2.Struct) (defaultElement, bool) {
	for alias, step := structAliasOwner(lit, typ), 0; alias != nil && step < 256; step++ {
		if alias.Obj().Pkg() == pl.tpkg {
			if alias.TypeArgs().Len() != 0 {
				orig := pl.defaults.origins[defaultElementKey{owner: alias.Origin(), path: facts.AliasDefaultPath}]
				if orig != nil {
					return defaultElement{
						defaultElementKey: defaultElementKey{owner: alias, path: facts.AliasDefaultPath},
						origin:            orig,
					}, true
				}
			}
		} else if pl.importedOwnerHasDefaults(alias, facts.AliasDefaultPath) {
			return defaultElement{
				defaultElementKey: defaultElementKey{owner: alias, path: facts.AliasDefaultPath},
			}, true
		}
		alias, _ = alias.Rhs().(*types2.Alias)
	}
	return defaultElement{}, false
}

func (pl *packageLower) resolveContainerAliasOwner(lit *syntax.CompositeLit, typ types2.Type) *types2.Alias {
	for alias, step := containerAliasOwner(lit, typ), 0; alias != nil && step < 256; step++ {
		if alias.Obj().Pkg() == pl.tpkg {
			if alias.TypeArgs().Len() != 0 {
				orig := alias.Origin()
				for key := range pl.defaults.origins {
					if key.owner == orig && key.path != facts.AliasDefaultPath {
						return alias
					}
				}
			} else {
				for _, list := range pl.defaults.declElements {
					for _, elem := range list {
						if elem.owner == alias && elem.path != facts.AliasDefaultPath {
							return alias
						}
					}
				}
			}
		} else if pl.importedOwnerHasDefaults(alias, "") {
			return alias
		}
		alias, _ = alias.Rhs().(*types2.Alias)
	}
	return nil
}

func ctDefaultField(st *types2.Struct, name string) *types2.Var {
	for i := range st.NumFields() {
		if f := st.Field(i); f.Name() == name {
			return f
		}
	}
	return nil
}

type ctDefaultUse struct {
	expr   syntax.Expr
	typ    types2.Type
	owner  *types2.Named
	thunk  string
	parent *ctDefaultUse
}

type ctDefaultFields struct {
	fields  []syntax.Expr
	private bool
}

func (w ctWalker) ctStructDefaultFields(lit *syntax.CompositeLit, concrete, semantic types2.Type, active *ctDefaultUse) ctDefaultFields {
	st, _ := structUnderlying(concrete).(*types2.Struct)
	if st == nil || (len(lit.ElemList) != 0 && lit.NKeys == 0 && !w.fl.hasSpread(lit)) {
		return ctDefaultFields{}
	}
	source := structDefaultRecords(w.fl.pkg.info, semantic)
	if source.named == nil && len(source.checked) == 0 {
		return ctDefaultFields{}
	}
	present := make(map[string]bool, lit.NKeys)
	for _, spread := range w.fl.pkg.info.LogosSpreads[lit] {
		for _, name := range spread.Fields {
			present[name] = true
		}
	}
	for _, e := range lit.ElemList {
		if pair, ok := e.(*syntax.KeyValueExpr); ok {
			present[pair.Key.(*syntax.Name).Value] = true
		}
	}
	pos := lit.Pos()
	var out ctDefaultFields
	add := func(field *types2.Var, value syntax.Expr) {
		if value == nil {
			return
		}
		out.private = out.private || w.ctDefaultForeignField(field)
		out.fields = append(out.fields, at(&syntax.KeyValueExpr{Key: nameOf(pos, field.Name()), Value: value}, pos))
	}
	missing := func(name string) *types2.Var {
		if present[name] {
			return nil
		}
		field := ctDefaultField(st, name)
		if field == nil {
			w.reject(lit, "default metadata does not name a field of the literal type: "+name)
		}
		return field
	}
	for _, d := range source.checked {
		field := missing(d.Field)
		if field == nil {
			continue
		}
		if d.Owner != "" {
			add(field, w.ctDefaultFactory(lit, source.named, d))
			continue
		}
		add(field, w.ctDefaultLocal(lit, d.Default, field.Type(), source.named, active))
	}
	for _, row := range source.archived {
		if row.Field == "_" {
			continue
		}
		field := missing(row.Field)
		if field == nil {
			continue
		}
		factory := row.Factory
		if factory == nil || factory.Pkg() == nil {
			w.reject(lit, "missing checked default factory for "+row.Field)
			continue
		}
		add(field, w.ctDefaultFactoryCall(lit.Pos(), factory.Pkg().Path(), factory.Name(), source.named.TypeArgs()))
	}
	return out
}

func (w ctWalker) ctDefaultForeignField(field *types2.Var) bool {
	pkg := field.Pkg()
	return !field.Exported() && pkg != nil && pkg.Path() != w.fl.ct.owner.Path()
}

func (w ctWalker) ctDefaultLocal(lit *syntax.CompositeLit, expr syntax.Expr, typ types2.Type, owner *types2.Named, active *ctDefaultUse) syntax.Expr {
	pos := lit.Pos()
	for use := active; use != nil; use = use.parent {
		if expr != use.expr {
			continue
		}
		sameOwner := use.owner == owner || (use.owner != nil && owner != nil && types2.Identical(use.owner, owner))
		if !sameOwner || !types2.Identical(use.typ, typ) {
			w.reject(lit, "recursive local struct field default changes its instantiation")
			return nil
		}
		if use.thunk == "" {
			use.thunk = w.nextArg()
		}
		return callOf(pos, nameOf(pos, use.thunk), nil)
	}
	use := ctDefaultUse{expr: expr, typ: typ, owner: owner, parent: active}
	render := ctDefaultRender{info: w.fl.pkg.info, owner: owner, active: &use}
	value := w.ctDefaultExpression(expr, typ, render)
	if use.thunk == "" {
		return value
	}
	return w.ctDefaultThunk(pos, typ, use.thunk, value)
}

func (w ctWalker) ctDefaultThunk(pos syntax.Pos, typ types2.Type, name string, value syntax.Expr) syntax.Expr {
	sig := func() *syntax.FuncType {
		result := at(&syntax.Field{Type: w.fl.ctTypeExpr(pos, typ)}, pos)
		return at(&syntax.FuncType{ResultList: []*syntax.Field{result}}, pos)
	}
	decl := at(&syntax.VarDecl{NameList: []*syntax.Name{nameOf(pos, name)}, Type: sig()}, pos)
	thunk := at(&syntax.FuncLit{Type: sig(), Body: blockOf(pos, []syntax.Stmt{returnOf(pos, []syntax.Expr{value})})}, pos)
	body := []syntax.Stmt{
		at(&syntax.DeclStmt{DeclList: []syntax.Decl{decl}}, pos),
		assignOf(pos, []syntax.Expr{nameOf(pos, name)}, []syntax.Expr{thunk}),
		returnOf(pos, []syntax.Expr{callOf(pos, nameOf(pos, name), nil)}),
	}
	wrap := at(&syntax.FuncLit{Type: sig(), Body: blockOf(pos, body)}, pos)
	return callOf(pos, wrap, nil)
}

type structDefaultSource struct {
	named    *types2.Named
	checked  []types2.LogosFieldDefault
	archived []types2.LogosCtNamedDefault
}

func structDefaultRecords(info *types2.Info, t types2.Type) structDefaultSource {
	st, _ := structUnderlying(t).(*types2.Struct)
	n, _ := ctDefaultBase(t).(*types2.Named)
	if n == nil {
		return structDefaultSource{checked: info.LogosFieldDefaults[st]}
	}
	for n != nil {
		if defs := info.LogosCtImportedNamedDefaults(n); len(defs) != 0 {
			return structDefaultSource{named: n, archived: defs}
		}
		rhs, _ := types2.Unalias(info.LogosCtNamedRHS(n)).(*types2.Named)
		if rhs == nil {
			origin, _ := structUnderlying(n.Origin()).(*types2.Struct)
			if defs := info.LogosFieldDefaults[origin]; len(defs) != 0 {
				return structDefaultSource{named: n, checked: defs}
			}
			concrete, _ := structUnderlying(n).(*types2.Struct)
			if defs := info.LogosFieldDefaults[concrete]; len(defs) != 0 {
				return structDefaultSource{named: n, checked: defs}
			}
		}
		n = rhs
	}
	return structDefaultSource{}
}

func (w ctWalker) ctDefaultFactory(lit *syntax.CompositeLit, typ *types2.Named, d types2.LogosFieldDefault) syntax.Expr {
	if typ == nil || typ.Obj().Pkg() == nil || typ.Obj().Name() != d.Owner {
		w.reject(lit, "missing checked declaring type of default factory for "+d.Owner+"."+d.Field)
		return nil
	}
	pkg := typ.Obj().Pkg()
	symbol := w.ctDefaultFactorySymbol(pkg, d)
	if symbol == "" || typ.TypeArgs().Len() != typ.TypeParams().Len() {
		w.reject(lit, "missing checked default factory or type arguments for "+d.Owner+"."+d.Field)
		return nil
	}
	return w.ctDefaultFactoryCall(lit.Pos(), pkg.Path(), symbol, typ.TypeArgs())
}

func (w ctWalker) ctDefaultFactoryCall(pos syntax.Pos, path, symbol string, args *types2.TypeList) syntax.Expr {
	var fun syntax.Expr = w.fl.ctPkgSelector(pos, path, symbol)
	if args.Len() != 0 {
		indices := make([]syntax.Expr, args.Len())
		for i := range indices {
			indices[i] = w.fl.ctTypeExpr(pos, args.At(i))
		}
		fun = at(&syntax.IndexExpr{X: fun, Index: listOf(pos, indices)}, pos)
	}
	return callOf(pos, fun, nil)
}

func (w ctWalker) ctDefaultFactorySymbol(pkg *types2.Package, field types2.LogosFieldDefault) string {
	ct := w.fl.ct
	if ct.consumer != nil {
		// The instance is emitted into the instantiating package, so a
		// struct owned there resolves its default factory from the
		// consumer's own plan; structs owned by the defining package
		// keep their existing owner-based resolution.
		if pkg.Path() != ct.consumer.Path() && pkg.Path() != ct.owner.Path() {
			return ""
		}
	} else if pkg.Path() != ct.owner.Path() {
		return ""
	}
	if f := facts.Current(); f != nil {
		for _, d := range f.Defaults {
			owner, symbol, ok := strings.Cut(d.Text, "/")
			if ok && owner == field.Owner && d.Field == field.Field {
				return symbol
			}
		}
	}
	key := field.Owner + "." + field.Field
	if pkg == w.fl.pkg.tpkg {
		return w.fl.pkg.defaultFactoryPlan()[key]
	}
	info := w.fl.pkg.info
	for info.LogosCtDefaultOrigin != nil {
		info = info.LogosCtDefaultOrigin
	}
	return facts.FactoryNamePlan(info, pkg)[key]
}

type ctDefaultRender struct {
	info   *types2.Info
	owner  *types2.Named
	active *ctDefaultUse
}

func ctDefaultValue(info *types2.Info, e syntax.Expr) (types2.Type, constant.Value) {
	if tv, ok := info.Types[e]; ok {
		return tv.Type, tv.Value
	}
	if info.StoreTypesInSyntax {
		tv := e.GetTypeInfo()
		typ, _ := tv.Type.(types2.Type)
		return typ, tv.Value
	}
	return nil, nil
}

func (w ctWalker) ctDefaultExpression(e syntax.Expr, target types2.Type, render ctDefaultRender) syntax.Expr {
	e = syntax.Unparen(e)
	var typ types2.Type
	var val constant.Value
	for render.info != nil {
		typ, val = ctDefaultValue(render.info, e)
		if typ != nil {
			break
		}
		render.info = render.info.LogosCtDefaultOrigin
	}
	if typ == nil {
		w.reject(e, "missing checked declaration expression for field default")
		return e
	}
	semantic := typ
	if render.owner != nil {
		typ = types2.LogosCtSubstituteNamed(typ, render.owner, w.fl.pkg.info.LogosContext)
	}
	var out syntax.Expr
	switch {
	case val != nil:
		out = w.ctDefaultConstant(e, typ, val)
	default:
		lit, ok := e.(*syntax.CompositeLit)
		if !ok {
			w.reject(e, "missing checked constant for field default")
			return e
		}
		if render.info.LogosZeroLit[lit] {
			out = w.ctZeroLiteral(lit, typ)
		} else {
			out = w.ctDefaultComposite(lit, typ, semantic, render)
		}
	}
	if target != nil {
		out = w.ctOptionValueFrom(out, typ, target)
	}
	return out
}

func (w ctWalker) ctDefaultConstant(e syntax.Expr, typ types2.Type, val constant.Value) syntax.Expr {
	pos := e.Pos()
	base := ctDefaultBase(typ)
	basic, ok := base.Underlying().(*types2.Basic)
	if !ok {
		w.reject(e, "missing concrete type for field default constant")
		return e
	}
	name := nameOf(pos, "_logos_ct_default")
	w.fl.ct.bindUse(name, types2.NewConst(pos, nil, name.Value, basic, val))
	if base != basic {
		return callOf(pos, w.fl.ctTypeExpr(pos, typ), []syntax.Expr{name})
	}
	return name
}

func (w ctWalker) ctDefaultComposite(lit *syntax.CompositeLit, typ, semantic types2.Type, render ctDefaultRender) syntax.Expr {
	elem, addr := ctLiteralType(lit, typ)
	source, _ := ctLiteralType(lit, semantic)
	defaults := w.ctStructDefaultFields(lit, elem, source, render.active)
	fields := defaults.fields
	pos := lit.Pos()
	n := at(&syntax.CompositeLit{
		Type:     w.fl.ctTypeExpr(pos, elem),
		ElemList: slices.Grow(fields, len(lit.ElemList)),
		NKeys:    lit.NKeys + len(fields),
		Rbrace:   lit.Rbrace,
	}, pos)
	private := defaults.private
	u := elem.Underlying()
	for i, e := range lit.ElemList {
		pair, _ := e.(*syntax.KeyValueExpr)
		var key syntax.Expr
		if pair != nil {
			key, e = pair.Key, pair.Value
		}
		var target types2.Type
		switch u := u.(type) {
		case *types2.Struct:
			if id, ok := key.(*syntax.Name); ok {
				if fld, ok := render.info.Uses[id].(*types2.Var); ok {
					obj, _, _ := types2.LookupFieldOrMethod(u, false, fld.Pkg(), id.Value)
					if field, ok := obj.(*types2.Var); ok {
						private = private || w.ctDefaultForeignField(field)
						target = field.Type()
					}
				}
				if target == nil {
					w.reject(id, "missing checked field of default literal")
				}
				key = nameOf(id.Pos(), id.Value)
			} else {
				field := u.Field(i)
				private = private || w.ctDefaultForeignField(field)
				target = field.Type()
			}
		case *types2.Map:
			key = w.ctDefaultExpression(key, u.Key(), render)
			target = u.Elem()
		case *types2.Slice:
			target = u.Elem()
		case *types2.Array:
			target = u.Elem()
		}
		if key != nil {
			switch u.(type) {
			case *types2.Slice, *types2.Array:
				key = w.ctDefaultExpression(key, nil, render)
			}
		}
		e = w.ctDefaultExpression(e, target, render)
		if key != nil {
			e = at(&syntax.KeyValueExpr{Key: key, Value: e}, pair.Pos())
		}
		n.ElemList = append(n.ElemList, e)
	}
	if private {
		w.fl.ct.bindOwnedLiteral(n)
	}
	if addr {
		return at(&syntax.Operation{Op: syntax.And, X: n}, pos)
	}
	return n
}

func (w ctWalker) ctStructSpreadAddr(op *syntax.Operation) (syntax.Expr, []syntax.Stmt, bool) {
	if op.Op != syntax.And || op.Y != nil {
		return nil, nil, false
	}
	lit, ok := syntax.Unparen(op.X).(*syntax.CompositeLit)
	if !ok || !w.fl.hasSpread(lit) {
		return nil, nil, false
	}
	typ := w.fl.pkg.info.TypeOf(lit)
	if typ == nil {
		w.reject(lit, "missing checked type for spread literal")
		return lit, nil, true
	}
	typ = ctDefaultBase(typ)
	e, pre := w.ctStructSpread(lit, typ, w.ctStructDefaultFields(lit, typ, typ, nil), true)
	return e, pre, true
}

func (w ctWalker) ctStructSpread(lit *syntax.CompositeLit, typ types2.Type, defaults ctDefaultFields, addr bool) (syntax.Expr, []syntax.Stmt) {
	pos := lit.Pos()
	name := w.nextArg()
	tmp := func() *syntax.Name { return nameOf(pos, name) }
	fields := defaults.fields
	init := at(&syntax.CompositeLit{Type: w.fl.ctTypeExpr(pos, typ), ElemList: fields, NKeys: len(fields), Rbrace: lit.Rbrace}, pos)
	if defaults.private {
		w.fl.ct.bindOwnedLiteral(init)
	}
	body := []syntax.Stmt{defineOf(pos, []syntax.Expr{tmp()}, []syntax.Expr{init})}
	spreads := w.fl.pkg.info.LogosSpreads[lit]
	hoisted := false
	for i, el := range lit.ElemList {
		switch el := el.(type) {
		case *syntax.SpreadExpr:
			src := spreads[0]
			spreads = spreads[1:]
			value, pre := w.expr(src.Src)
			hoisted = hoisted || len(pre) != 0
			body = append(body, pre...)
			if len(src.Fields) == 0 {
				body = append(body, assignOf(pos, []syntax.Expr{nameOf(pos, "_")}, []syntax.Expr{value}))
				continue
			}
			if len(src.Fields) == 1 {
				field := src.Fields[0]
				lhs, rhs := selOf(pos, tmp(), field), selOf(pos, value, field)
				body = append(body, assignOf(pos, []syntax.Expr{lhs}, []syntax.Expr{rhs}))
				continue
			}
			from := w.nextArg()
			body = append(body, defineOf(pos, []syntax.Expr{nameOf(pos, from)}, []syntax.Expr{value}))
			for _, field := range src.Fields {
				lhs := selOf(pos, tmp(), field)
				rhs := selOf(pos, nameOf(pos, from), field)
				body = append(body, assignOf(pos, []syntax.Expr{lhs}, []syntax.Expr{rhs}))
			}
		case *syntax.KeyValueExpr:
			value, pre := w.checkedOperand(el.Value, w.ctOptionTarget(lit, el, i))
			hoisted = hoisted || len(pre) != 0
			lhs := selOf(pos, tmp(), el.Key.(*syntax.Name).Value)
			body = append(body, pre...)
			body = append(body, assignOf(pos, []syntax.Expr{lhs}, []syntax.Expr{value}))
		}
	}
	var result syntax.Expr = tmp()
	if addr {
		result = at(&syntax.Operation{Op: syntax.And, X: result}, pos)
		typ = types2.NewPointer(typ)
	}
	if hoisted {
		return result, body
	}
	body = append(body, returnOf(pos, []syntax.Expr{result}))
	ret := at(&syntax.Field{Type: w.fl.ctTypeExpr(pos, typ)}, pos)
	fn := at(&syntax.FuncLit{
		Type: at(&syntax.FuncType{ResultList: []*syntax.Field{ret}}, pos),
		Body: blockEndingAt(pos, lit.Rbrace, body),
	}, pos)
	return callOf(pos, fn, nil), nil
}

func (w ctWalker) ctStructSpreadSelfUpdate(s *syntax.AssignStmt) ([]syntax.Stmt, bool) {
	if s.Op != 0 {
		return nil, false
	}
	target, ok := s.Lhs.(*syntax.Name)
	if !ok || target.Value == "_" {
		return nil, false
	}
	lit, ok := syntax.Unparen(s.Rhs).(*syntax.CompositeLit)
	if !ok || !w.fl.hasSpread(lit) {
		return nil, false
	}
	info := w.fl.pkg.info
	obj := info.Uses[target]
	if obj == nil {
		return nil, false
	}
	for _, spread := range info.LogosSpreads[lit] {
		src, ok := syntax.Unparen(spread.Src).(*syntax.Name)
		if !ok || info.Uses[src] != obj {
			return nil, false
		}
	}
	var lhs, rhs []syntax.Expr
	var targets []types2.Type
	for i, e := range lit.ElemList {
		if kv, ok := e.(*syntax.KeyValueExpr); ok {
			lhs = append(lhs, selOf(kv.Pos(), nameOf(target.Pos(), target.Value), kv.Key.(*syntax.Name).Value))
			rhs = append(rhs, kv.Value)
			targets = append(targets, w.ctOptionTarget(lit, kv, i))
		}
	}
	pos := s.Pos()
	if len(rhs) == 0 {
		return []syntax.Stmt{assignOf(pos, []syntax.Expr{nameOf(pos, "_")}, []syntax.Expr{target})}, true
	}
	pre := w.watchExprs(len(rhs), func(i int) *syntax.Expr { return &rhs[i] },
		func(i int, old syntax.Expr) (syntax.Expr, []syntax.Stmt) {
			return w.checkedOperand(old, targets[i])
		})
	return append(pre, assignOf(pos, lhs, rhs)), true
}
