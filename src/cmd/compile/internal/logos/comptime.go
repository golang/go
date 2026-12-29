// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package logos

import (
	"bytes"
	"errors"
	"fmt"
	"go/constant"
	"go/token"
	"maps"
	"reflect"
	"slices"
	"strconv"

	"cmd/compile/internal/base"
	"cmd/compile/internal/syntax"
	"cmd/compile/internal/types2"
)

func cfFirstFunc(file *syntax.File) *syntax.FuncDecl {
	if file == nil {
		return nil
	}
	for _, decl := range file.DeclList {
		if fn, ok := decl.(*syntax.FuncDecl); ok {
			return fn
		}
	}
	return nil
}

type cfGenericDef struct {
	decl    *syntax.FuncDecl
	obj     *types2.Func
	file    *syntax.File
	forward bool
}

type cfExpander struct {
	defs           []*cfGenericDef
	byObj          map[*types2.Func]*cfGenericDef
	byDecl         map[*syntax.FuncDecl]*cfGenericDef
	pkgs           map[string]*types2.Package
	switches       map[*syntax.ConstSwitchStmt]ctSwitchSel
	external       map[*types2.Func]bool
	externalWrites map[*types2.Var]ctByteOrigin
}

// ctSwitchSel records one const switch's compile-time selection: the
// selected case and element, or nil with elem -1 when nothing matches.
// The default arm selects with elem -1.
type ctSwitchSel struct {
	sel  *syntax.ConstSwitchCase
	elem int
}

func newCfExpander(shared *packageLower, files []*syntax.File, src map[*syntax.File][]byte) {
	exp := &cfExpander{
		byObj:  make(map[*types2.Func]*cfGenericDef),
		byDecl: make(map[*syntax.FuncDecl]*cfGenericDef),
		pkgs:   make(map[string]*types2.Package),
	}
	shared.ctExp = exp
	for _, file := range files {
		if _, ok := src[file]; !ok {
			continue
		}
		fl := &fileLower{pkg: shared, file: file}
		exp.cfRegisterDefs(fl.cfCollectGenerics())
	}
	if shared.tpkg.Name() != "main" {
		exp.collectExternalViews(shared)
	}
	if base.LogosEjectVerify {
		shared.checkEjectPromotions()
	}
}

func (exp *cfExpander) cfRegisterDefs(defs []*cfGenericDef) {
	for _, def := range defs {
		exp.defs = append(exp.defs, def)
		exp.byDecl[def.decl] = def
		if def.obj != nil {
			exp.byObj[def.obj] = def
		}
	}
}

func (fl *fileLower) cfCollectGenerics() []*cfGenericDef {
	var out []*cfGenericDef
	for _, decl := range fl.file.DeclList {
		fn, ok := decl.(*syntax.FuncDecl)
		if !ok || fn.Body == nil {
			continue
		}
		obj, _ := fl.pkg.info.Defs[fn.Name].(*types2.Func)
		if obj == nil || obj.Signature().TypeParams().Len()+obj.Signature().RecvTypeParams().Len() == 0 {
			continue
		}
		forward := !types2.LogosUsesComptime(fn, fl.pkg.info.Scopes[fl.file])
		if forward && (fn.Recv != nil || fl.pkg.info.LogosCtGenerics[obj].Decl == nil) {
			continue
		}
		out = append(out, &cfGenericDef{decl: fn, obj: obj, file: fl.file, forward: forward})
	}
	return out
}

func (fl *fileLower) cfFuncStart(off int) int {
	kw, ok := fl.keywords.Start(fl.src, token.FUNC, off)
	if !ok {
		base.Fatalf("logos: no func keyword before offset %d", off)
	}
	return kw
}

// expandComptime retires the comptime generics of the file. Each instance
// compiles natively in the defining package; eject renames each call site
// to its printed instance in the ejected text only.
func (fl *fileLower) expandComptime() {
	for _, def := range fl.pkg.ctExp.defs {
		if def.file == fl.file {
			fl.cfRetireDef(def)
		}
	}
	if base.LogosEject != "" {
		fl.ejectCtSites()
	}
}

func (fl *fileLower) lowerComptime() {
	fl.expandComptime()
	fl.lowerConstFor()
	fl.snapshotConstSwitchCases()
}

func (fl *fileLower) endComptime() {
	fl.dropComptimeImport(nil)
	if fl.changed {
		fl.cfDemoteErasedImports()
	}
}

var ctEjectRetained map[*syntax.ImportDecl]*types2.PkgName

func (fl *fileLower) cfDemoteErasedImports() {
	used := fl.cfNamesInUse(nil)
	witnessUsed := fl.cfWitnessNames()
	var textUsed map[string]bool
	if fl.ejectSites != nil {
		textUsed = fl.cfNamesInUse(fl.ejectSites)
	}
	for _, decl := range fl.file.DeclList {
		imp, ok := decl.(*syntax.ImportDecl)
		if !ok || imp.Path == nil {
			continue
		}
		if pn := fl.pkg.info.PkgNameOf(imp); pn != nil && pn.Name() == "." {
			live := fl.cfDotImportUsed(pn.Imported(), nil)
			if !live || fl.ejectSites != nil && !fl.cfDotImportUsed(pn.Imported(), fl.ejectSites) {
				fl.cfBlankImportText(imp)
			}
			if !live {
				imp.LocalPkgName = nameOf(imp.Path.Pos(), "_")
			}
			continue
		}
		local, ok := fl.cfImportLocalName(imp)
		if !ok {
			continue
		}
		if used[local] || witnessUsed[local] {
			if textUsed != nil && !textUsed[local] || !used[local] && base.LogosEject != "" {
				fl.ejectBlankImport(imp)
			}
			continue
		}
		path, _ := strconv.Unquote(imp.Path.Value)
		if fl.genImps != nil {
			if _, ok := fl.genImps.qual[path]; ok {
				fl.importsPendingGeneratedUse = append(fl.importsPendingGeneratedUse, imp)
				continue
			}
		}
		fl.cfDemoteImport(imp)
	}
}

func (fl *fileLower) cfDemoteImport(imp *syntax.ImportDecl) {
	fl.ejectBlankImport(imp)
	imp.LocalPkgName = nameOf(imp.Path.Pos(), "_")
	fl.changed = true
}

func (fl *fileLower) cfDemoteImportsUnusedByGenerated() map[string]bool {
	used := fl.cfNamesInUse(nil)
	witnessUsed := fl.cfWitnessNames()
	for _, imp := range fl.importsPendingGeneratedUse {
		local, ok := fl.cfImportLocalName(imp)
		if !ok || used[local] || witnessUsed[local] {
			continue
		}
		fl.cfDemoteImport(imp)
	}
	fl.importsPendingGeneratedUse = nil
	ejectOnly := make(map[syntax.Decl]bool)
	for _, imp := range fl.genImportsPendingNativeUse {
		if !used[imp.LocalPkgName.Value] && !witnessUsed[imp.LocalPkgName.Value] {
			ejectOnly[imp] = true
		}
	}
	if len(ejectOnly) > 0 {
		fl.file.DeclList = slices.DeleteFunc(fl.file.DeclList, func(d syntax.Decl) bool { return ejectOnly[d] })
	}
	fl.genImportsPendingNativeUse = nil
	return used
}

func (fl *fileLower) cfNamesInUse(skip map[syntax.Node]bool) map[string]bool {
	return cfFileNamesInUse(fl.file, fl.pkg.info.Uses, skip)
}

func cfFileNamesInUse(file *syntax.File, bindings map[*syntax.Name]types2.Object, skip map[syntax.Node]bool) map[string]bool {
	used := make(map[string]bool)
	var visit func(syntax.Node) bool
	visit = func(n syntax.Node) bool {
		if skip[n] {
			return false
		}
		switch n := n.(type) {
		case *syntax.ImportDecl:
			return false
		case *syntax.SelectorExpr:
			// A qualifier counts only when it resolves to a package
			// name: a local declaration that shadows an import alias
			// turns the selector into a field access and must not keep
			// the import alive. An unresolvable name (generated code)
			// keeps the import.
			if x, ok := n.X.(*syntax.Name); ok {
				obj, found := bindings[x]
				if _, pkg := obj.(*types2.PkgName); !found || pkg {
					used[x.Value] = true
				}
			}
			syntax.Inspect(n.X, visit)
			return false
		}
		return true
	}
	syntax.Inspect(file, visit)
	return used
}

func (fl *fileLower) cfDotImportUsed(pkg *types2.Package, skip map[syntax.Node]bool) bool {
	info := fl.pkg.info
	used := false
	var visit func(syntax.Node) bool
	visit = func(n syntax.Node) bool {
		if used || skip[n] {
			return false
		}
		switch n := n.(type) {
		case *syntax.ImportDecl:
			return false
		case *syntax.SelectorExpr:
			syntax.Inspect(n.X, visit)
			return false
		case *syntax.Name:
			obj := info.Uses[n]
			if obj == nil && info.Defs[n] == nil && pkg.Scope().Lookup(n.Value) != nil {
				if scope := fl.sortedScopeAt(n.Pos()); scope != nil {
					obj = scope.LookupParent(n.Value, n.Pos())
				}
			}
			used = obj != nil && obj.Pkg() == pkg && obj.Parent() == pkg.Scope()
		}
		return true
	}
	syntax.Inspect(fl.file, visit)
	if !used && skip == nil {
		fl.eachCfElem(func(_ *syntax.Name, b *cfElemBridge) {
			if b.desc.Witness != nil {
				syntax.Inspect(b.desc.Witness, visit)
			}
		})
	}
	return used
}

func (fl *fileLower) cfImportLocalName(imp *syntax.ImportDecl) (string, bool) {
	pn := fl.pkg.info.PkgNameOf(imp)
	if pn != nil && pn.Name() != "_" && pn.Name() != "." && pn.Imported().Path() != "comptime" {
		return pn.Name(), true
	}
	if imp.LocalPkgName != nil && imp.LocalPkgName.Value != "" && imp.LocalPkgName.Value != "_" && imp.LocalPkgName.Value != "." {
		return imp.LocalPkgName.Value, true
	}
	return "", false
}

func (fl *fileLower) cfBlankImportText(imp *syntax.ImportDecl) {
	if imp.LocalPkgName != nil {
		start := fl.off(imp.LocalPkgName.Pos())
		fl.add(start, start+len(imp.LocalPkgName.Value), "_")
	} else {
		start := fl.off(imp.Path.Pos())
		fl.add(start, start, "_ ")
	}
}

func (fl *fileLower) ensureReflect(pos syntax.Pos) bool {
	if fl.pkg.ctExp == nil {
		fl.pkg.ctExp = &cfExpander{pkgs: make(map[string]*types2.Package)}
	}
	if fl.pkg.ctExp.pkgs == nil {
		fl.pkg.ctExp.pkgs = make(map[string]*types2.Package)
	}
	if fl.pkg.ctExp.pkgs["reflect"] == nil {
		pkg, err := fl.cfLoadPackage("reflect")
		if err != nil {
			fl.cfError(pos, "[comptime::reflect] cannot import reflect: %v", err)
			return false
		}
		fl.pkg.ctExp.pkgs["reflect"] = pkg
	}
	fl.needReflect = true
	return true
}

func (fl *fileLower) cfRuntimeBindings() types2.LogosTypeBindings {
	bind := types2.LogosTypeBindings{Types: fl.cfElemTypes()}
	if fl.pkg.ctExp != nil {
		if pkg := fl.pkg.ctExp.pkgs["reflect"]; pkg != nil {
			bind.Pkgs = map[string]*types2.Package{reflectAlias: pkg}
		}
	}
	return bind
}

func (fl *fileLower) cfImportQualifier(path string, pos syntax.Pos) (string, bool) {
	if reg := fl.getGenImports(); reg != nil {
		if q, ok := reg.qual[path]; ok && q != "" {
			return q, true
		}
	}
	var own []string
	for pkg, spelling := range fl.importNames() {
		if pkg.Path() == path && spelling != "" {
			own = append(own, spelling)
		}
	}
	if len(own) > 0 {
		slices.Sort(own)
		return own[0], true
	}
	exp := fl.pkg.ctExp
	pkg := exp.pkgs[path]
	if pkg == nil {
		var err error
		if pkg, err = fl.cfLoadPackage(path); err != nil {
			fl.cfError(pos, "[comptime::generic_import] cannot import %s for the copy: %v", path, err)
			return "", false
		}
		exp.pkgs[path] = pkg
	}
	return fl.synthQualifier(pkg), true
}

func (fl *fileLower) cfLoadPackage(path string) (*types2.Package, error) {
	if pkg := fl.cfKnownPackage(path); pkg != nil && pkg.Complete() {
		return pkg, nil
	}
	imp := fl.pkg.info.LogosImporter
	if imp == nil {
		return nil, errors.New("the check recorded no importer")
	}
	return imp.Import(path)
}

func (fl *fileLower) cfKnownPackage(path string) *types2.Package {
	root := fl.pkg.tpkg
	if root.Path() == path {
		return root
	}
	for _, imp := range root.Imports() {
		if imp.Path() == path {
			return imp
		}
	}
	return nil
}

func (fl *fileLower) cfRetireDef(def *cfGenericDef) {
	fn := def.decl
	call := "panic(" + strconv.Quote("logos: comptime generic "+fn.Name.Value+" runs only through LoGOs instantiation") + ")"
	runtime := base.LogosEject != "" && !def.forward && def.obj != nil && def.obj.Exported() && fn.Recv == nil && fl.cfRuntimeBody(fn)
	if runtime && base.LogosEjectVerify {
		s := ctReceiverSurvey{pkg: fl.pkg}
		s.inspect(fl.pkg.info, fn.Body)
		s.report()
	}
	if !def.forward {
		fn.Body.List = fl.reparseStmts(call, fn.Pos())
	}
	switch {
	case base.LogosEject != "" && (fn.Recv != nil || def.obj == nil || !def.obj.Exported()):
		fl.cfEraseDecl(fn)
		fl.markEjectSite(fn)
	case runtime:
	case base.LogosEject != "" || !def.forward:
		body := span{fl.off(syntax.StartPos(fn.Body)), fl.off(syntax.EndPos(fn.Body)) + 1}
		fl.addT(body.start, body.end, cat(gen("{\n"), leftoverComments(fl, body, nil), gen("\t"+call+"\n}")))
		if base.LogosEject != "" && def.forward {
			fl.markEjectSite(fn.Body)
		}
	default:
		return
	}
	fl.changed = true
}

func (fl *fileLower) cfEraseDecl(fn *syntax.FuncDecl) {
	start := fl.cfFuncStart(fl.off(syntax.StartPos(fn)))
	end := fl.off(syntax.EndPos(fn)) + 1
	fl.add(start, end, keepComments(fl.src, start, end, ""))
	for i := end; i < len(fl.src); {
		switch fl.src[i] {
		case ' ', '\t', '\r':
			i++
		case '/':
			next := commentEnd(fl.src, i)
			if bytes.IndexByte(fl.src[i:next], '\n') >= 0 {
				return
			}
			i = next
		case ';':
			fl.add(i, i+1, " ")
			return
		default:
			return
		}
	}
}

// cfLayout is one comptime.SizeOf or comptime.AlignOf call of a comptime
// generic body, with the integer type its context gives it.
type cfLayout struct {
	call *syntax.CallExpr
	targ syntax.Expr
	op   string
	typ  string
}

// cfRuntimeBody keeps, in the ejected text only, the body of an exported
// comptime generic whose only compile-time forms are comptime.SizeOf and
// comptime.AlignOf calls whose context fixes a predeclared integer type.
// Each call becomes the unsafe operation on a zero value of its type
// argument, converted to that type. Ordinary generic code that reaches
// the generic with a type argument holding its own type parameter, such
// as a local type that captures one, then runs in ejected code as it does
// natively through an instance. The declaration check leaves the body to
// each instance, so the test is syntactic and admits only plain Go with
// no composite literal and no selector other than a package-qualified
// name. Any other body keeps the panicking stub.
func (fl *fileLower) cfRuntimeBody(fn *syntax.FuncDecl) bool {
	imported := make(map[string]*syntax.ImportDecl)
	for _, decl := range fl.file.DeclList {
		if imp, ok := decl.(*syntax.ImportDecl); ok {
			if pn := fl.pkg.info.PkgNameOf(imp); pn != nil && pn.Name() != "_" && pn.Name() != "." {
				imported[pn.Name()] = imp
			}
		}
	}
	parents := cfParents(fn)
	var calls []cfLayout
	var retained []*syntax.ImportDecl
	ok := true
	syntax.Inspect(fn.Body, func(n syntax.Node) bool {
		if !ok {
			return false
		}
		switch n := n.(type) {
		case *syntax.TryExpr, *syntax.ErrdeferStmt, *syntax.SwitchExpr, *syntax.ArmClause, *syntax.AssertedStruct,
			*syntax.OptionType, *syntax.CoalesceExpr, *syntax.OptSelectExpr, *syntax.ConstType, *syntax.ConstFuncDecl,
			*syntax.YieldStmt, *syntax.ScopeDeferStmt, *syntax.FieldDefault, *syntax.SpreadExpr, *syntax.InterpExpr,
			*syntax.TupleType, *syntax.TupleLit, *syntax.LambdaExpr, *syntax.ConstIfStmt, *syntax.ConstSwitchStmt,
			*syntax.ConstForStmt, *syntax.FieldProjExpr, *syntax.GroupStmt, *syntax.GroupChild, *syntax.CompositeLit,
			*syntax.FuncLit:
			ok = false
		case *syntax.Name:
			if obj, isFunc := fl.pkg.tpkg.Scope().Lookup(n.Value).(*types2.Func); isFunc && fl.pkg.ctExp.byObj[obj] != nil {
				ok = false
			}
		case *syntax.SelectorExpr:
			x, isName := n.X.(*syntax.Name)
			if !isName || imported[x.Value] == nil {
				ok = false
				return false
			}
			imp := imported[x.Value]
			pn := fl.pkg.info.PkgNameOf(imp)
			pkg := pn.Imported()
			switch {
			case fl.pkg.info.Uses[x] != nil && fl.pkg.info.Uses[x] != pn:
				ok = false
			case pkg != types2.LogosComptimePackage():
				retained = append(retained, imp)
				if callee, isFunc := pkg.Scope().Lookup(n.Sel.Value).(*types2.Func); isFunc && fl.pkg.info.LogosCtImport != nil {
					if _, comptime := fl.pkg.info.LogosCtImport(callee); comptime {
						ok = false
					}
				}
			default:
				layout, isLayout := fl.cfLayoutCall(n, fn, parents)
				calls = append(calls, layout)
				ok = isLayout
			}
			return false
		}
		return ok
	})
	if !ok || len(calls) == 0 {
		return false
	}
	const unsafeName = "_logos_ctunsafe"
	if !fl.ctRuntimeUnsafe {
		fl.ctRuntimeUnsafe = true
		end := fl.off(fl.file.PkgName.Pos()) + len(fl.file.PkgName.Value)
		fl.add(end, end, "\n\nimport "+unsafeName+` "unsafe"`)
	}
	if len(retained) != 0 && ctEjectRetained == nil {
		ctEjectRetained = make(map[*syntax.ImportDecl]*types2.PkgName)
	}
	for _, imp := range retained {
		ctEjectRetained[imp] = fl.pkg.info.PkgNameOf(imp)
	}
	ctx := cfCtx{buf: fl.srcMap, starts: fl.start}
	for _, l := range calls {
		targ := string(fl.src[fl.off(syntax.StartPos(l.targ)):cfExactEnd(ctx, l.targ)])
		text := fmt.Sprintf("%s(%s.%s(*new(%s)))", l.typ, unsafeName, l.op, targ)
		end, want := cfExactEnd(ctx, l.call), token.LPAREN
		scanSegment(fl.src, end, len(fl.src), func(t tok) bool {
			switch {
			case t.comment:
				return true
			case t.kind != want:
				return false
			case want == token.RPAREN:
				end = t.end
				return false
			}
			want = token.RPAREN
			return true
		})
		fl.add(fl.off(syntax.StartPos(l.call)), end, text)
	}
	return true
}

// cfLayoutCall reports the layout call that sel selects from the comptime
// package when its context fixes a predeclared integer type: a return value
// of an integer result, a short variable declaration, or a variable
// declaration of an integer type or of none.
func (fl *fileLower) cfLayoutCall(sel *syntax.SelectorExpr, fn *syntax.FuncDecl, parents map[syntax.Node]syntax.Node) (cfLayout, bool) {
	op := map[string]string{"SizeOf": "Sizeof", "AlignOf": "Alignof"}[sel.Sel.Value]
	index, ok := parents[sel].(*syntax.IndexExpr)
	if op == "" || !ok || index.X != sel {
		return cfLayout{}, false
	}
	call, ok := parents[index].(*syntax.CallExpr)
	targs := syntax.UnpackListExpr(index.Index)
	if !ok || call.Fun != index || len(call.ArgList) != 0 || len(targs) != 1 {
		return cfLayout{}, false
	}
	var typ syntax.Expr
	switch p := parents[call].(type) {
	case *syntax.ReturnStmt:
		if len(fn.Type.ResultList) == 1 {
			typ = fn.Type.ResultList[0].Type
		}
	case *syntax.ListExpr:
		ret, isReturn := parents[p].(*syntax.ReturnStmt)
		if i := slices.Index(p.ElemList, syntax.Expr(call)); isReturn && ret.Results == p && len(p.ElemList) == len(fn.Type.ResultList) {
			typ = fn.Type.ResultList[i].Type
		}
	case *syntax.AssignStmt:
		if _, isName := p.Lhs.(*syntax.Name); isName && p.Op == syntax.Def && p.Rhs == call {
			typ = syntax.NewName(call.Pos(), "int")
		}
	case *syntax.VarDecl:
		if len(p.NameList) == 1 && p.Values == call {
			typ = p.Type
			if typ == nil {
				typ = syntax.NewName(call.Pos(), "int")
			}
		}
	}
	name, ok := typ.(*syntax.Name)
	if !ok || fl.pkg.tpkg.Scope().Lookup(name.Value) != nil {
		return cfLayout{}, false
	}
	obj, ok := types2.Universe.Lookup(name.Value).(*types2.TypeName)
	if !ok {
		return cfLayout{}, false
	}
	if basic, isBasic := obj.Type().(*types2.Basic); !isBasic || basic.Info()&types2.IsInteger == 0 {
		return cfLayout{}, false
	}
	return cfLayout{call: call, targ: targs[0], op: op, typ: name.Value}, true
}

// reduceComptimeInstance removes the compile-time forms from a detached
// declaration. Its Info still describes LoGOs types; it is not the final
// plain-Go check of the lowered instance.
func (fl *fileLower) reduceComptimeInstance(rec *types2.LogosCtInst) (*syntax.FuncDecl, *types2.Info, error) {
	old := rec.Info
	info := &types2.Info{
		Types:                      make(map[syntax.Expr]types2.TypeAndValue),
		Defs:                       make(map[*syntax.Name]types2.Object),
		Uses:                       make(map[*syntax.Name]types2.Object),
		Instances:                  make(map[*syntax.Name]types2.Instance),
		Selections:                 make(map[*syntax.SelectorExpr]*types2.Selection),
		Implicits:                  make(map[syntax.Node]types2.Object),
		Scopes:                     make(map[syntax.Node]*types2.Scope),
		LogosImporter:              old.LogosImporter,
		LogosContext:               old.LogosContext,
		LogosCTFEMaxSteps:          old.LogosCTFEMaxSteps,
		LogosCTFE:                  maps.Clone(old.LogosCTFE),
		LogosConstFuncs:            maps.Clone(old.LogosConstFuncs),
		LogosFieldDefaults:         maps.Clone(old.LogosFieldDefaults),
		LogosCtImportNamedDefaults: old.LogosCtImportNamedDefaults,
		LogosCtImportConstMap:      old.LogosCtImportConstMap,
		LogosCtDefaultOrigin:       old.LogosCtDefaultOrigin,
	}
	name := nameOf(rec.Decl.Name.Pos(), rec.Sym)
	fn := types2.NewFunc(name.Pos(), rec.Pkg, rec.Sym, rec.Sig)
	info.Defs[name] = fn
	r := ctReducer{fl: fl, owner: rec.Pkg, info: info, binders: make(map[types2.Object]types2.Type, len(rec.Decl.TParamList)), decl: rec.Decl}
	for i, param := range rec.Decl.TParamList {
		if binder := fn.Scope().Lookup(param.Name.Value); binder != nil && i < len(rec.Targs) {
			r.binders[binder] = rec.Targs[i]
		}
	}
	frame := newCtFrame(old, nil)
	body := r.clone(rec.Decl.Body, frame).(*syntax.BlockStmt)
	orig := rec.Decl.Type
	typ := at(&syntax.FuncType{
		ParamList:  r.signatureFields(orig.ParamList, rec.Sig.Params(), rec.Sig.Variadic()),
		ResultList: r.signatureFields(orig.ResultList, rec.Sig.Results(), false),
	}, orig.Pos())
	typ.SetTypeInfo(syntax.TypeAndValue{Type: rec.Sig})
	info.Scopes[typ] = fn.Scope()
	info.Scopes[body] = old.Scopes[rec.Decl]
	decl := at(&syntax.FuncDecl{Name: name, Type: typ, Body: body}, rec.Decl.Pos())
	if r.err != nil {
		return nil, nil, r.err
	}
	return decl, info, nil
}

type ctReducer struct {
	fl        *fileLower
	owner     *types2.Package
	info      *types2.Info
	binders   map[types2.Object]types2.Type
	nextLabel int
	err       error
	decl      *syntax.FuncDecl
}

type ctFrame struct {
	info      *types2.Info
	outer     *ctFrame
	nodes     map[syntax.Node]syntax.Node
	groups    map[*syntax.Group]*syntax.Group
	active    cfChain
	labels    map[string]string
	keepCalls map[*syntax.CallExpr]bool
}

func newCtFrame(info *types2.Info, outer *ctFrame) *ctFrame {
	return &ctFrame{info: info, outer: outer, nodes: make(map[syntax.Node]syntax.Node)}
}

func (r *ctReducer) signatureFields(fields []*syntax.Field, tuple *types2.Tuple, variadic bool) []*syntax.Field {
	if len(fields) == 0 {
		return nil
	}
	out := make([]*syntax.Field, len(fields))
	for i, src := range fields {
		obj := tuple.At(i)
		typ := obj.Type()
		if variadic && i == len(fields)-1 {
			typ = typ.(*types2.Slice).Elem()
		}
		e := r.fl.ctTypeExpr(src.Type.Pos(), typ)
		if variadic && i == len(fields)-1 {
			e = at(&syntax.DotsType{Elem: e}, src.Type.Pos())
		}
		dst := at(&syntax.Field{Type: e}, src.Pos())
		if src.Name != nil {
			dst.Name = nameOf(src.Name.Pos(), src.Name.Value)
			r.info.Defs[dst.Name] = obj
		}
		out[i] = dst
	}
	return out
}

func (r *ctReducer) invalid(n syntax.Node, why string) {
	if r.err == nil {
		r.err = fmt.Errorf("%s: %s", n.Pos(), why)
	}
}

func (r *ctReducer) clone(n syntax.Node, f *ctFrame) syntax.Node {
	if n == nil {
		return nil
	}
	if known, ok := f.nodes[n]; ok {
		return known
	}
	if stmt, ok := n.(syntax.Stmt); ok {
		if checked := f.info.LogosYieldForms[stmt]; checked != nil {
			out := r.clone(checked, f)
			f.nodes[n] = out
			r.copyFacts(n, out, f)
			return out
		}
	}
	var out syntax.Node
	switch n := n.(type) {
	case *syntax.ConstIfStmt:
		then, ok := f.info.LogosConstIf[n]
		if !ok {
			r.invalid(n, "missing concrete const if decision")
		}
		if then {
			out = r.clone(n.Then, f)
		} else {
			out = r.clone(n.Else, f)
		}
		if out == nil {
			out = blockOf(n.Pos(), nil)
		}
	case *syntax.ConstSwitchStmt:
		sel, static := types2.LogosConstSelectedCase(f.info, n)
		if !static {
			r.invalid(n, "missing concrete const switch decision")
		}
		body := blockOf(n.Lbrace, nil)
		body.Rbrace = n.Rbrace
		if sel != nil {
			body.List = r.stmts(sel.Body, f)
		}
		out = body
	case *syntax.ConstForStmt:
		out = r.constFor(n, f)
	case *syntax.FieldProjExpr:
		out = r.projectField(n, f)
	case syntax.Expr:
		out = r.reduceExpr(n, f)
	case *syntax.AssignStmt:
		if r.blankFieldAssign(n, f) {
			out = at(&syntax.EmptyStmt{}, n.Pos())
		}
		if n.Op != syntax.Def {
			r.checkIndexStore(n.Lhs, f)
		}
	case *syntax.RangeClause:
		if !n.Def {
			r.checkIndexStore(n.Lhs, f)
		}
	case *syntax.CallStmt:
		if call, ok := syntax.Unparen(n.Call).(*syntax.CallExpr); ok && f.info.LogosTagGet[call].Value != nil {
			if f.keepCalls == nil {
				f.keepCalls = make(map[*syntax.CallExpr]bool)
			}
			f.keepCalls[call] = true
		} else if call, ok := syntax.Unparen(n.Call).(*syntax.CallExpr); ok && cfComptimeCall(call, f.info) == "Error" && f.info.LogosCtSilentError[call] {
			// A deferred silenced Error never runs: the selected case
			// terminates, so the defer never registers. Replace it like
			// a plain silenced Error, keeping message uses alive.
			out = r.silentErrorStmt(n.Pos(), call, f)
		}
	case *syntax.ExprStmt:
		if call, ok := syntax.Unparen(n.X).(*syntax.CallExpr); ok && f.info.LogosTagGet[call].Value != nil {
			out = assignOf(n.Pos(), []syntax.Expr{nameOf(n.Pos(), "_")}, []syntax.Expr{r.clone(call, f).(syntax.Expr)})
		} else if call, ok := syntax.Unparen(n.X).(*syntax.CallExpr); ok && cfComptimeCall(call, f.info) == "Error" && f.info.LogosCtSilentError[call] {
			out = r.silentErrorStmt(n.Pos(), call, f)
		}
	}
	if out == nil {
		out = r.cloneNode(n, f)
	}
	f.nodes[n] = out
	r.copyFacts(n, out, f)
	return out
}

func (r *ctReducer) stmts(in []syntax.Stmt, f *ctFrame) []syntax.Stmt {
	if len(in) == 0 {
		return nil
	}
	out := make([]syntax.Stmt, 0, len(in))
	for _, s := range in {
		if !f.info.LogosConstIfDead[s] {
			out = append(out, r.clone(s, f).(syntax.Stmt))
		}
	}
	return out
}

var ctStmtListType = reflect.TypeFor[[]syntax.Stmt]()

func (r *ctReducer) cloneNode(n syntax.Node, f *ctFrame) syntax.Node {
	old := reflect.ValueOf(n).Elem()
	cloned := reflect.New(old.Type())
	dst := cloned.Elem()
	dst.Set(old)
	for i := range old.NumField() {
		field := old.Type().Field(i)
		if !field.IsExported() {
			continue
		}
		if _, branch := n.(*syntax.BranchStmt); branch && field.Name == "Target" {
			dst.Field(i).SetZero()
			continue
		}
		r.cloneField(old.Field(i), dst.Field(i), f)
	}
	out := cloned.Interface().(syntax.Node)
	if e, ok := out.(syntax.Expr); ok {
		e.SetTypeInfo(syntax.TypeAndValue{})
	}
	switch n := out.(type) {
	case *syntax.LabeledStmt:
		r.renameLabel(n.Label, f)
	case *syntax.BranchStmt:
		r.renameLabel(n.Label, f)
	}
	return out
}

func (r *ctReducer) cloneField(src, dst reflect.Value, f *ctFrame) {
	if src.Type() == ctStmtListType {
		dst.Set(reflect.ValueOf(r.stmts(src.Interface().([]syntax.Stmt), f)))
		return
	}
	switch src.Kind() {
	case reflect.Interface, reflect.Pointer:
		if src.IsNil() {
			return
		}
		switch val := src.Interface().(type) {
		case syntax.Node:
			dst.Set(reflect.ValueOf(r.clone(val, f)))
		case *syntax.Group:
			if f.groups == nil {
				f.groups = make(map[*syntax.Group]*syntax.Group)
			}
			group := f.groups[val]
			if group == nil {
				group = new(syntax.Group)
				f.groups[val] = group
			}
			dst.Set(reflect.ValueOf(group))
		}
	case reflect.Slice:
		if !src.IsNil() {
			dst.Set(reflect.MakeSlice(src.Type(), src.Len(), src.Len()))
			for i := range src.Len() {
				dst.Index(i).Set(src.Index(i))
				r.cloneField(src.Index(i), dst.Index(i), f)
			}
		}
	case reflect.Array:
		for i := range src.Len() {
			r.cloneField(src.Index(i), dst.Index(i), f)
		}
	}
}

func ctCopyFact[K comparable, V any](to *map[K]V, from map[K]V, old, new K) {
	if value, ok := from[old]; ok {
		if *to == nil {
			*to = make(map[K]V)
		}
		(*to)[new] = value
	}
}

func (r *ctReducer) copyFacts(old, new syntax.Node, f *ctFrame) {
	src, dst := f.info, r.info
	ctCopyFact(&dst.Implicits, src.Implicits, old, new)
	ctCopyFact(&dst.Scopes, src.Scopes, old, new)
	switch o := old.(type) {
	case *syntax.Name:
		if n, ok := new.(*syntax.Name); ok {
			ctCopyFact(&dst.Uses, src.Uses, o, n)
			ctCopyFact(&dst.Defs, src.Defs, o, n)
			ctCopyFact(&dst.Instances, src.Instances, o, n)
			ctCopyFact(&dst.LogosCtSiteKeys, src.LogosCtSiteKeys, o, n)
			if obj, ok := dst.Uses[n].(*types2.Const); ok {
				ctCopyFact(&dst.LogosCTFE, src.LogosCTFE, obj, obj)
			}
			if obj, ok := dst.Defs[n].(*types2.Const); ok {
				ctCopyFact(&dst.LogosCTFE, src.LogosCTFE, obj, obj)
			}
		}
	case *syntax.SelectorExpr:
		if n, ok := new.(*syntax.SelectorExpr); ok {
			ctCopyFact(&dst.Selections, src.Selections, o, n)
			ctCopyFact(&dst.LogosCtProperties, src.LogosCtProperties, o, n)
		}
	case *syntax.OptSelectExpr:
		if n, ok := new.(*syntax.OptSelectExpr); ok {
			ctCopyFact(&dst.Selections, src.Selections, (*syntax.SelectorExpr)(o), (*syntax.SelectorExpr)(n))
		}
	case *syntax.CallExpr:
		if n, ok := new.(*syntax.CallExpr); ok {
			ctCopyFact(&dst.LogosPanicCalls, src.LogosPanicCalls, o, n)
		}
	case *syntax.StructType:
		r.copyCtStructDefaultFacts(o, new.(*syntax.StructType), f)
	case *syntax.CompositeLit:
		n := new.(*syntax.CompositeLit)
		if old := src.LogosSpreads[o]; len(old) > 0 {
			if dst.LogosSpreads == nil {
				dst.LogosSpreads = make(map[*syntax.CompositeLit][]types2.LogosSpread)
			}
			spreads := slices.Clone(old)
			for i := range spreads {
				spreads[i].Src = f.nodes[spreads[i].Src].(syntax.Expr)
			}
			dst.LogosSpreads[n] = spreads
		}
	case *syntax.BlockStmt:
		ctCopyFact(&dst.LogosDisqual, src.LogosDisqual, o, new.(*syntax.BlockStmt))
	case *syntax.SwitchStmt:
		ctCopyFact(&dst.LogosUnionTerminating, src.LogosUnionTerminating, o, new.(*syntax.SwitchStmt))
	case *syntax.ReturnStmt:
		ctCopyFact(&dst.LogosPlatformRetSlots, src.LogosPlatformRetSlots, o, new.(*syntax.ReturnStmt))
	}
	if o, ok := old.(syntax.Expr); ok {
		n := new.(syntax.Expr)
		if tv, ok := src.Types[o]; ok {
			dst.Types[n] = tv
			n.SetTypeInfo(types2.LogosCtTypeAndValue(tv))
		}
		ctCopyFact(&dst.LogosChecks, src.LogosChecks, o, n)
		ctCopyFact(&dst.LogosAddrFresh, src.LogosAddrFresh, o, n)
		ctCopyFact(&dst.LogosConstSlices, src.LogosConstSlices, o, n)
		ctCopyFact(&dst.LogosConstCov, src.LogosConstCov, o, n)
		ctCopyFact(&dst.LogosZeroLit, src.LogosZeroLit, o, n)
	}
}

func (r *ctReducer) reduceExpr(e syntax.Expr, f *ctFrame) syntax.Expr {
	switch e := e.(type) {
	case *syntax.Name:
		if obj := f.info.Uses[e]; obj != nil {
			if targ, ok := r.binders[obj]; ok {
				return r.fl.ctTypeExpr(e.Pos(), targ)
			}
		}
		if binding := f.binding(e); binding != nil && binding.index {
			return litOf(e.Pos(), strconv.Itoa(binding.field.index), syntax.IntLit)
		}
	case *syntax.Operation:
		if e.Op == syntax.And && e.Y == nil {
			if name, ok := syntax.Unparen(e.X).(*syntax.Name); ok {
				if binding := f.binding(name); binding != nil && binding.index {
					r.invalid(name, "[comptime::const_for_assign] cannot take the address of const for variable "+name.Value)
				}
			}
		}
	case *syntax.SelectorExpr:
		if logosComptimeViewAs(f.info, e) {
			return r.fl.ctPkgSelector(e.Pos(), rtImportPath, "ViewAs")
		}
		if binding := f.fieldBinding(e.X); binding != nil {
			if e.Sel.Value == "Type" {
				return r.fl.ctTypeExpr(e.Pos(), binding.field.typ)
			}
			if tv := f.info.Types[e]; tv.Value != nil {
				return r.constant(e.Pos(), tv.Value)
			}
		}
		if selected := f.info.LogosConstSel[e]; selected.Case != nil {
			pos := e.Pos()
			typ := f.caseType(selected.Case, selected.Elem)
			if typ == nil {
				r.invalid(e, "missing concrete interface case type")
				return nil
			}
			box := at(&syntax.IndexExpr{X: r.fl.ctPkgSelector(pos, rtImportPath, "Box"), Index: r.fl.ctTypeExpr(pos, typ)}, pos)
			recv := callOf(pos, box, []syntax.Expr{r.clone(e.X, f).(syntax.Expr)})
			return at(&syntax.SelectorExpr{X: recv, Sel: r.clone(e.Sel, f).(*syntax.Name)}, pos)
		}
	case *syntax.IndexExpr:
		if cfComptimeElem(e, f.info) {
			typ := f.info.TypeOf(e)
			if typ == nil {
				r.invalid(e, "missing concrete comptime.Elem type")
				return nil
			}
			return r.fl.ctTypeExpr(e.Pos(), typ)
		}
	case *syntax.CallExpr:
		if fact, ok := f.info.LogosTagGet[e]; ok {
			if fact.Value != nil && !f.keepCalls[e] {
				return r.constant(e.Pos(), fact.Value)
			}
			return r.reduceTagGet(e, fact, f)
		}
		switch cfComptimeCall(e, f.info) {
		case "Error":
			if len(e.ArgList) == 1 {
				if f.info.LogosCtSilentError[e] {
					return nil
				}
				if msg, ok := cfComptimeErrorMsg(f.info, e.ArgList[0]); ok {
					r.invalid(e, "[comptime::error] "+msg)
				} else {
					r.invalid(e, "[comptime::error_not_constant] comptime.Error needs a constant message")
				}
			}
		case "IsStruct", "IsArray", "IsInterface", "IsPointer", "IsSlice", "IsMap",
			"IsChan", "IsFunc", "IsBasic",
			"Len", "SizeOf", "AlignOf", "HasPointers", "HasUnexported",
			"TypeName", "TypeString", "PkgPath", "KindString",
			"Comparable", "NumField", "Bits",
			"Implements", "AssignableTo", "ConvertibleTo":
			if tv := f.info.Types[e]; tv.Value != nil {
				return r.constant(e.Pos(), tv.Value)
			}
		case "TypeOf":
			pos := e.Pos()
			return at(&syntax.CompositeLit{Type: at(&syntax.StructType{}, pos), Rbrace: pos}, pos)
		}
	}
	return nil
}

// silentErrorStmt replaces a comptime.Error call the instance check silenced
// with blank uses of the outer local variables its message mentions. The
// prepared check still needs those uses, but the dead message must not retain
// private package dependencies in an instance ejected into another package.
// Variables declared inside the message belong to the discarded expression.
func (r *ctReducer) silentErrorStmt(pos syntax.Pos, call *syntax.CallExpr, f *ctFrame) syntax.Node {
	if len(call.ArgList) != 1 {
		return at(&syntax.EmptyStmt{}, pos)
	}
	var lhs, rhs []syntax.Expr
	outerLocalUses(f.info, call.ArgList[0], func(name *syntax.Name) {
		lhs = append(lhs, nameOf(name.Pos(), "_"))
		rhs = append(rhs, r.clone(name, f).(syntax.Expr))
	})
	if len(rhs) == 0 {
		return at(&syntax.EmptyStmt{}, pos)
	}
	return assignOf(pos, lhs, rhs)
}

func outerLocalUses(info *types2.Info, root syntax.Node, use func(*syntax.Name)) {
	declared := make(map[types2.Object]bool)
	syntax.Inspect(root, func(n syntax.Node) bool {
		if obj := info.Implicits[n]; n != root && obj != nil {
			declared[obj] = true
		}
		if name, ok := n.(*syntax.Name); ok {
			if obj := info.Defs[name]; obj != nil {
				declared[obj] = true
			}
		}
		return true
	})
	syntax.Inspect(root, func(n syntax.Node) bool {
		name, ok := n.(*syntax.Name)
		if !ok {
			return true
		}
		obj, ok := info.Uses[name].(*types2.Var)
		if !ok || obj.IsField() || declared[obj] {
			return true
		}
		if pkg := obj.Pkg(); pkg != nil && obj.Parent() == pkg.Scope() {
			return true
		}
		declared[obj] = true
		use(name)
		return true
	})
}

func (f *ctFrame) caseType(c *syntax.ConstSwitchCase, elem int) types2.Type {
	if elem < 0 || elem >= len(c.Elems) {
		return nil
	}
	for f != nil {
		if typ := f.info.TypeOf(c.Elems[elem].Type); typ != nil {
			return typ
		}
		f = f.outer
	}
	return nil
}
func (r *ctReducer) constant(pos syntax.Pos, v constant.Value) syntax.Expr {
	out, _ := r.fl.cfConstExprAndSpelling(pos, v)
	return out
}

type ctPreparedUnit struct {
	decl    *syntax.FuncDecl
	helpers []syntax.Decl
	rodata  []rodataVar
	info    *types2.Info
	context *ctLowerContext
}

func stageCtPreparedUnit(rec *types2.LogosCtInst, sites *ctTraceSites, views *ctPackageViews) (ctPreparedUnit, error) {
	consumer, generics := views.pkg.tpkg, views.pkg.info.LogosCtGenerics
	ct := &ctLowerContext{owner: rec.Pkg, consumer: consumer, sites: sites, instanceName: rec.Sym}
	fl := &fileLower{ct: ct, pkg: &packageLower{tpkg: rec.Pkg, info: rec.Info}}
	decl, info, err := fl.reduceComptimeInstance(rec)
	if err != nil {
		return ctPreparedUnit{}, err
	}
	fl.pkg.info = info
	// Name the defining check's generics before lowering the body: a
	// direct comptime-method call inside the body proves its origin half
	// through this registry, both for group lowering below and for the
	// tuple desugar after it (their site keys describe plain calls as
	// usual once the fresh check types the declaration).
	if info.LogosCtGenerics == nil {
		info.LogosCtGenerics = generics
	}
	// An instance lowered in the package that declares the views keeps the
	// package facts. A consumer compile uses the stability proof exported by
	// the defining package; without that proof it falls back to copies.
	if rec.Pkg != consumer {
		if stable := importedStableByteViews(rec.Pkg.Path()); stable != nil {
			imported := *views
			imported.ownerPath = rec.Pkg.Path()
			imported.importedStable = stable
			views = &imported
		} else {
			views = nil
		}
	}
	fl.lowerCtBody(decl, rec.Sig, views)
	if ct.err != nil {
		return ctPreparedUnit{}, ct.err
	}
	// Expand tuple-argument method calls before the fresh check types the
	// declaration, so their site keys describe plain calls as usual. The
	// reduced facts name the generic method through Uses; the defining
	// check's generic registry proves the origin half of detection.
	if info.LogosCtGenerics == nil {
		info.LogosCtGenerics = generics
	}
	roots := []syntax.Node{decl}
	for _, helper := range fl.constDecls {
		roots = append(roots, helper)
	}
	desugarCtTupleBody(fl, info, &ctTupleNamer{}, roots...)
	return ctPreparedUnit{decl: decl, helpers: fl.constDecls, rodata: fl.rodataVars, info: info, context: ct}, nil
}

func (u ctPreparedUnit) readonly(info *types2.Info) ([]*types2.Var, error) {
	if len(u.rodata) == 0 {
		return nil, nil
	}
	vars := make([]*types2.Var, 0, len(u.rodata))
	for _, data := range u.rodata {
		for _, name := range data.vd.NameList {
			obj, ok := info.Defs[name].(*types2.Var)
			if !ok || obj.Pkg() != u.context.owner {
				return nil, fmt.Errorf("%s: missing checked comptime readonly helper %s", name.Pos(), name.Value)
			}
			vars = append(vars, obj)
		}
	}
	return vars, nil
}

func (u ctPreparedUnit) checkInfo(conf *types2.Config) (*types2.Info, error) {
	semantic := u.info
	for _, args := range semantic.LogosCtEjectArgs {
		for i, t := range args {
			abi, err := u.context.abiType(t)
			if err != nil {
				return nil, err
			}
			args[i] = abi
		}
	}
	info := &types2.Info{
		StoreTypesInSyntax: true,
		LogosCtEjectParams: semantic.LogosCtEjectParams,
		LogosCtEjectArgs:   semantic.LogosCtEjectArgs,
		Defs:               make(map[*syntax.Name]types2.Object),
		Uses:               make(map[*syntax.Name]types2.Object),
		Instances:          make(map[*syntax.Name]types2.Instance),
		Selections:         make(map[*syntax.SelectorExpr]*types2.Selection),
		Implicits:          make(map[syntax.Node]types2.Object),
		Scopes:             make(map[syntax.Node]*types2.Scope),
		FileVersions:       make(map[*syntax.PosBase]string),
	}
	var locals map[*types2.TypeName]*syntax.Name
	var err error
	visit := func(n syntax.Node) bool {
		if err != nil {
			return false
		}
		switch n := n.(type) {
		case *syntax.Name:
			ctCopyFact(&info.LogosCtSiteKeys, semantic.LogosCtSiteKeys, n, n)
		case *syntax.TypeDecl:
			obj, ok := semantic.Defs[n.Name].(*types2.TypeName)
			if !ok {
				return true
			}
			if previous := locals[obj]; previous != nil && previous != n.Name {
				err = fmt.Errorf("logos: local type %s has two reduced declarations at %s and %s", obj.Name(), previous.Pos(), n.Name.Pos())
				return false
			}
			if locals == nil {
				locals = make(map[*types2.TypeName]*syntax.Name)
			}
			locals[obj] = n.Name
		}
		return true
	}
	syntax.Inspect(u.decl, visit)
	for _, helper := range u.helpers {
		syntax.Inspect(helper, visit)
	}
	if err != nil {
		return nil, err
	}
	conf.LogosCtLocalTypes = locals
	return info, nil
}

type ctPreparedInstance struct {
	unit   ctPreparedUnit
	record *types2.LogosCtInst
	file   *ctPreparedFile
}

type ctPreparedFile struct {
	initial, final *types2.Scope
}

type ctPreparedPackage struct {
	instances []ctPreparedInstance
	sites     ctTraceSites
	localDefs map[*syntax.Name]*types2.TypeName
	files     []*syntax.File
}

// ctMethodTarget is the checked instance a direct comptime-method call
// rewrites to: a plain function whose first parameter is the receiver.
type ctMethodTarget struct {
	fn  *types2.Func
	rec *types2.LogosCtInst
}

func stageCtPreparedPackage(shared *packageLower, origins map[*types2.Var]ctByteOrigin) (*ctPreparedPackage, error) {
	pkg, info, files := shared.tpkg, shared.info, shared.files
	views := ctPackageViews{pkg: shared, instances: origins}
	p := &ctPreparedPackage{instances: make([]ctPreparedInstance, 0, len(info.LogosCtInst)), files: files}
	var byScope map[*types2.Scope]*ctPreparedFile
	for _, key := range slices.Sorted(maps.Keys(info.LogosCtInst)) {
		record := info.LogosCtInst[key]
		var file *ctPreparedFile
		if record.Pkg == pkg {
			scope := info.LogosCtGenerics[record.Origin].Scope
			if scope == nil {
				return nil, fmt.Errorf("logos: missing defining scope for comptime function %s", record.Origin)
			}
			file = byScope[scope]
			if file == nil {
				if byScope == nil {
					byScope = make(map[*types2.Scope]*ctPreparedFile)
				}
				file = &ctPreparedFile{initial: scope}
				byScope[scope] = file
			}
		}
		unit, err := stageCtPreparedUnit(record, &p.sites, &views)
		if err != nil {
			return nil, fmt.Errorf("logos: prepare %s: %w", record.Origin, err)
		}
		p.instances = append(p.instances, ctPreparedInstance{unit, record, file})
	}
	for name, obj := range info.Defs {
		if typ, ok := obj.(*types2.TypeName); ok && typ.Pkg() == pkg && typ.Parent() != pkg.Scope() {
			if p.localDefs == nil {
				p.localDefs = make(map[*syntax.Name]*types2.TypeName)
			}
			p.localDefs[name] = typ
		}
	}
	return p, nil
}

func (p *ctPreparedPackage) finish(pkg *types2.Package, info *types2.Info, conf *types2.Config) {
	if err := p.finalize(pkg, info, conf); err != nil {
		base.Fatalf("logos: finish comptime instances: %v", err)
	}
}

func (p *ctPreparedPackage) finalize(pkg *types2.Package, info *types2.Info, conf *types2.Config) error {
	if err := p.sites.bindUses(pkg, info); err != nil {
		return err
	}
	var locals map[*types2.TypeName]*types2.TypeName
	for name, old := range p.localDefs {
		if fresh, ok := info.Defs[name].(*types2.TypeName); ok {
			if locals == nil {
				locals = make(map[*types2.TypeName]*types2.TypeName)
			}
			locals[old] = fresh
		}
	}
	records := make(map[*types2.Func]*types2.LogosCtInst, len(p.instances))
	imports := make(map[string]bool, len(info.LogosCtImports))
	for _, path := range info.LogosCtImports {
		imports[path] = true
	}
	for _, inst := range p.instances {
		fn, record, err := inst.check(pkg, info, conf, locals)
		if err != nil {
			return fmt.Errorf("%s: %w", inst.record.Origin, err)
		}
		records[fn] = record
		ct := inst.unit.context
		if ct.owner != pkg {
			imports[ct.owner.Path()] = true
		}
		for _, path := range ct.importPaths() {
			imports[path] = true
		}
	}
	info.LogosCtPrepared = records
	p.rewriteMethodSites(info, records)
	info.LogosCtImports = slices.Sorted(maps.Keys(imports))
	info.LogosCtFinish = nil
	return nil
}

// rewriteMethodSites redirects every direct call of a comptime generic
// method in the compiled files and in every checked instance body to
// its checked instance. The instance is a plain function whose first
// parameter is the receiver, so the call recv.M(args) becomes
// Origin_logosct_<id>(recv, args). Calls inside instance bodies resolve
// through the body's own facts, and the fresh name is keyed there too,
// so logos eject prints the instance's ejected name. Method values and
// interface calls are out of scope: only a direct call carries a site
// key the drain produced.
func (p *ctPreparedPackage) rewriteMethodSites(info *types2.Info, records map[*types2.Func]*types2.LogosCtInst) {
	byID := make(map[string]ctMethodTarget, len(records))
	for fn, rec := range records {
		if rec.Origin.Signature().Recv() == nil {
			continue
		}
		byID[rec.ID] = ctMethodTarget{fn: fn, rec: rec}
	}
	if len(byID) == 0 {
		return
	}
	for _, file := range p.files {
		syntax.Inspect(file, func(n syntax.Node) bool {
			call, ok := n.(*syntax.CallExpr)
			if !ok {
				return true
			}
			rewriteMethodCall(info, call, byID)
			return true
		})
	}
	for _, rec := range records {
		if rec.Info == nil || rec.Decl == nil {
			continue
		}
		syntax.Inspect(rec.Decl, func(n syntax.Node) bool {
			call, ok := n.(*syntax.CallExpr)
			if !ok {
				return true
			}
			if fresh, id := rewriteMethodCall(rec.Info, call, byID); fresh != nil {
				if rec.Info.LogosCtSiteKeys == nil {
					rec.Info.LogosCtSiteKeys = make(map[*syntax.Name]string)
				}
				rec.Info.LogosCtSiteKeys[fresh] = id
			}
			return true
		})
	}
}

// rewriteMethodCall rewrites one direct comptime-method call to its
// instance. A pointer receiver wraps an addressable-by-construction
// value argument in &, mirroring Go's automatic addressing; a value
// receiver dereferences a pointer argument symmetrically.
func rewriteMethodCall(info *types2.Info, call *syntax.CallExpr, byID map[string]ctMethodTarget) (*syntax.Name, string) {
	fun := syntax.Unparen(call.Fun)
	if idx, ok := fun.(*syntax.IndexExpr); ok {
		fun = syntax.Unparen(idx.X)
	}
	sel, ok := fun.(*syntax.SelectorExpr)
	if !ok {
		return nil, ""
	}
	id := info.LogosCtSiteKeys[sel.Sel]
	target, ok := byID[id]
	if !ok {
		return nil, ""
	}
	selection, ok := info.Selections[sel]
	if !ok {
		return nil, ""
	}
	methodExpr := selection.Kind() == types2.MethodExpr
	if !methodExpr && selection.Kind() != types2.MethodVal {
		return nil, ""
	}
	sig := target.fn.Signature()
	if sig.Params().Len() == 0 {
		return nil, ""
	}
	// A method expression already passes the receiver explicitly;
	// a method value call prepends the selector's receiver.
	recvExpr := syntax.Expr(sel.X)
	newArgs := call.ArgList
	if methodExpr {
		if len(newArgs) == 0 {
			return nil, ""
		}
		recvExpr = newArgs[0]
	} else {
		newArgs = append([]syntax.Expr{syntax.Expr(syntax.Unparen(sel.X))}, call.ArgList...)
	}
	var projTyp types2.Type
	if got := info.TypeOf(recvExpr); got != nil {
		methodOrigin := target.fn.Origin()
		if dfn, ok := info.Uses[sel.Sel].(*types2.Func); ok && dfn.Signature().Recv() != nil {
			methodOrigin = dfn.Origin()
		}
		if proj, ptyp := ctPromotedProject(recvExpr, got, sel, info, methodOrigin); ptyp != nil {
			recvExpr = proj
			projTyp = ptyp
			if !methodExpr {
				newArgs[0] = proj
			} else if len(newArgs) != 0 {
				newArgs[0] = proj
			}
		}
	}
	recv := syntax.Unparen(recvExpr)
	arg := syntax.Expr(recv)
	var got types2.Type = info.TypeOf(recvExpr)
	if projTyp != nil {
		got = projTyp
	}
	if got != nil {
		switch ctMethodRecvAdjust(sig.Params().At(0).Type(), got) {
		case 1:
			arg = addrOf(recv.Pos(), recv)
			tvArg := syntax.TypeAndValue{Type: sig.Params().At(0).Type()}
			tvArg.SetIsValue()
			arg.SetTypeInfo(tvArg)
		case -1:
			arg = at(&syntax.Operation{Op: syntax.Mul, X: recv}, recv.Pos())
			tvArg := syntax.TypeAndValue{Type: sig.Params().At(0).Type()}
			tvArg.SetIsValue()
			arg.SetTypeInfo(tvArg)
		}
	}
	if !methodExpr {
		newArgs[0] = arg
	} else if len(newArgs) != 0 {
		if _, ok := arg.(*syntax.Operation); ok {
			adjusted := append([]syntax.Expr{arg}, newArgs[1:]...)
			newArgs = adjusted
		}
	}
	name := nameOf(sel.Sel.Pos(), target.rec.Origin.Name()+"_logosct_"+id)
	tv := syntax.TypeAndValue{Type: sig}
	tv.SetIsValue()
	name.SetTypeInfo(tv)
	call.Fun = name
	call.ArgList = newArgs
	if info.Uses == nil {
		info.Uses = make(map[*syntax.Name]types2.Object)
	}
	info.Uses[name] = target.fn
	// Instance functions check in a preparation scope, so they are not
	// package-scoped globals the backend resolves by itself. Mark the
	// reference the way exact generated-name bindings are marked, so the
	// writer emits a plain global reference to the emitted instance.
	if info.LogosCtGlobalRefs == nil {
		info.LogosCtGlobalRefs = make(map[types2.Object]bool)
	}
	info.LogosCtGlobalRefs[target.fn] = true
	return name, id
}

// ctPromotedProject rewrites a promoted comptime-method receiver to the
// embedded field that declares the method, following the checked
// selection's embedding path. It returns the projected expression and
// its type, or the original pair when the call is not promoted.
func ctPromotedProject(recvExpr syntax.Expr, recvTyp types2.Type, sel *syntax.SelectorExpr, info *types2.Info, origin *types2.Func) (syntax.Expr, types2.Type) {
	fields, _, ok := ctGroupRecvFields(recvTyp, sel, info, origin)
	if !ok {
		return recvExpr, recvTyp
	}
	curTyp := recvTyp
	proj := syntax.Unparen(recvExpr)
	for _, fld := range fields {
		name := nameOf(sel.Sel.Pos(), fld.Name())
		selNew := &syntax.SelectorExpr{X: proj, Sel: name}
		at(selNew, proj.Pos())
		tvFld := syntax.TypeAndValue{Type: fld.Type()}
		tvFld.SetIsValue()
		selNew.SetTypeInfo(tvFld)
		if fsel, ok := types2.LookupSelection(curTyp, true, fld.Pkg(), fld.Name()); ok {
			info.Selections[selNew] = &fsel
			info.Uses[name] = fsel.Obj()
		}
		proj = selNew
		curTyp = fld.Type()
	}
	return proj, curTyp
}

// ctMethodRecvAdjust reports how a method-call receiver argument must be
// adjusted for an instance whose first parameter wants a different
// indirection: 1 means wrap in &, -1 means dereference, 0 means as is.
func ctMethodRecvAdjust(want, got types2.Type) int {
	want, got = types2.Unalias(want), types2.Unalias(got)
	if ptr, ok := want.(*types2.Pointer); ok {
		if _, ok := got.(*types2.Pointer); !ok && types2.Identical(types2.Unalias(ptr.Elem()), got) {
			return 1
		}
		return 0
	}
	if ptr, ok := got.(*types2.Pointer); ok && types2.Identical(want, types2.Unalias(ptr.Elem())) {
		return -1
	}
	return 0
}

func (inst ctPreparedInstance) check(consumer *types2.Package, info *types2.Info, conf *types2.Config, locals map[*types2.TypeName]*types2.TypeName) (*types2.Func, *types2.LogosCtInst, error) {
	ct := inst.unit.context
	ct.consumer, ct.importer, ct.context, ct.localTypes = consumer, conf.Importer, conf.Context, locals
	parent, err := inst.ownerScope(info)
	if err != nil {
		return nil, nil, err
	}
	prepared := *conf
	prepared.Error = nil
	if version := inst.record.Info.FileVersions[inst.record.Decl.Pos().FileBase()]; version != "" {
		prepared.GoVersion = version
	}
	if err := ct.configure(&prepared); err != nil {
		return nil, nil, err
	}
	prepared.Context = ct.context
	facts, err := inst.unit.checkInfo(&prepared)
	if err != nil {
		return nil, nil, err
	}
	facts.LogosCtConstMapUses = ct.constMapUses
	fn, err := types2.LogosCheckCtPrepared(&prepared, ct.owner, parent, inst.unit.decl, inst.unit.helpers, facts)
	if err != nil {
		return nil, nil, err
	}
	readonly, err := inst.unit.readonly(facts)
	if err != nil {
		return nil, nil, err
	}
	targs := make([]types2.Type, len(inst.record.Targs))
	for i, arg := range inst.record.Targs {
		targs[i], err = ct.abiType(arg)
		if err != nil {
			return nil, nil, fmt.Errorf("project type argument %d: %w", i+1, err)
		}
	}
	result := *inst.record
	result.Decl, result.Helpers, result.Readonly = inst.unit.decl, inst.unit.helpers, readonly
	result.Pkg, result.Info, result.Sig, result.ABITargs = ct.owner, facts, fn.Signature(), targs
	return fn, &result, nil
}

// ctMethodReceiverBase returns the name of the defined receiver base type
// of a comptime generic method origin.
func ctMethodReceiverBase(origin *types2.Func) (string, bool) {
	recv := origin.Signature().Recv()
	if recv == nil {
		return "", false
	}
	t := types2.Unalias(recv.Type())
	if ptr, ok := t.(*types2.Pointer); ok {
		t = types2.Unalias(ptr.Elem())
	}
	named, ok := t.(*types2.Named)
	if !ok || named.Obj() == nil {
		return "", false
	}
	return named.Obj().Name(), true
}
func (inst ctPreparedInstance) ownerScope(info *types2.Info) (*types2.Scope, error) {
	ct := inst.unit.context
	if inst.file != nil {
		ct.owner = ct.consumer
		return inst.localScope()
	}
	path := ct.owner.Path()
	owner, err := ct.importer.Import(path)
	if err != nil {
		return nil, fmt.Errorf("import canonical comptime owner %q: %w", path, err)
	}
	if owner == nil || !owner.Complete() {
		return nil, fmt.Errorf("no complete canonical comptime owner for %q", path)
	}
	ct.owner = owner
	origin := inst.record.Origin
	if origin.Signature().Recv() != nil {
		recvBase, ok := ctMethodReceiverBase(origin)
		if !ok {
			return nil, fmt.Errorf("missing canonical comptime receiver for %s", inst.record.Origin)
		}
		typeName, ok := owner.Scope().Lookup(recvBase).(*types2.TypeName)
		if !ok {
			return nil, fmt.Errorf("missing canonical comptime receiver %s for %s", recvBase, inst.record.Origin)
		}
		canonical, _, _ := types2.LookupFieldOrMethod(typeName.Type(), true, owner, origin.Name())
		fn, ok := canonical.(*types2.Func)
		if !ok {
			return nil, fmt.Errorf("missing canonical comptime origin %s", inst.record.Origin)
		}
		origin = fn.Origin()
	} else {
		fn, ok := owner.Scope().Lookup(origin.Name()).(*types2.Func)
		if !ok {
			return nil, fmt.Errorf("missing canonical comptime origin %s", inst.record.Origin)
		}
		origin = fn
	}
	if info.LogosCtImport == nil {
		return nil, fmt.Errorf("missing canonical comptime origin %s", inst.record.Origin)
	}
	generic, ok := info.LogosCtImport(origin)
	if !ok || generic.Scope == nil || generic.Scope.Parent() != owner.Scope() {
		return nil, fmt.Errorf("missing canonical defining scope for %s", origin)
	}
	return generic.Scope, nil
}

func (inst ctPreparedInstance) localScope() (*types2.Scope, error) {
	ct := inst.unit.context
	if inst.file.final != nil {
		return inst.file.final, nil
	}
	original := inst.file.initial
	decl := inst.record.Decl
	scope := types2.NewScope(ct.owner.Scope(), decl.Pos(), syntax.EndPos(decl), "comptime owner file")
	for _, name := range original.Names() {
		obj := original.Lookup(name)
		if alias, ok := obj.(*types2.PkgName); ok {
			if alias.Imported() == types2.LogosComptimePackage() {
				continue
			}
			pkg, err := ct.importPackage(alias.Imported().Path())
			if err != nil {
				return nil, fmt.Errorf("rebind import %s: %w", alias.Name(), err)
			}
			scope.Insert(types2.NewPkgName(alias.Pos(), ct.owner, name, pkg))
			continue
		}
		if obj.Pkg() == types2.LogosComptimePackage() {
			continue
		}
		pkg, err := ct.importPackage(obj.Pkg().Path())
		if err != nil {
			return nil, fmt.Errorf("rebind dot import %s: %w", name, err)
		}
		canonical := pkg.Scope().Lookup(name)
		if canonical == nil {
			return nil, fmt.Errorf("missing canonical dot import %s.%s", pkg.Path(), name)
		}
		scope.Insert(canonical)
	}
	inst.file.final = scope
	return scope, nil
}
