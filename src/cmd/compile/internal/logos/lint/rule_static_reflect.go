// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package lint

import (
	"fmt"
	"go/constant"
	"strings"

	"cmd/compile/internal/syntax"
	"cmd/compile/internal/types2"
)

const staticReflectRule = "perf::static_reflect"

// staticReflect is perf::static_reflect: a statically resolvable reflect.TypeOf
// or reflect.TypeFor metadata query in a loGo/s file allocates or links runtime
// reflection metadata that virtual package comptime answers at compile time.
var staticReflect = Rule{
	ID:       staticReflectRule,
	Group:    Perf,
	Go:       false,
	LintOnly: true,
	Check:    checkStaticReflect,
}

type staticReflectMatch struct {
	call        *syntax.CallExpr
	pkg         *types2.PkgName
	imp         *syntax.ImportDecl
	reflectExpr string
	replacement string
}

type lintReflectContext struct {
	inFuncCalls        map[*syntax.CallExpr]bool
	blockedMethodCalls map[*syntax.CallExpr]bool
	exprStmtCalls      map[*syntax.CallExpr]bool
	goDeferCalls       map[*syntax.CallExpr]bool
	layoutPosCalls     map[*syntax.CallExpr]bool
	unsafeNumericCalls map[*syntax.CallExpr]bool
	sigVars            map[*types2.Var]bool
	totalVarUses       map[*types2.Var]int
	unknownTypeCache   map[types2.Type]bool
}

func buildLintReflectContext(f *syntax.File, info *types2.Info) lintReflectContext {
	ctx := lintReflectContext{
		inFuncCalls:        make(map[*syntax.CallExpr]bool),
		blockedMethodCalls: make(map[*syntax.CallExpr]bool),
		exprStmtCalls:      make(map[*syntax.CallExpr]bool),
		goDeferCalls:       make(map[*syntax.CallExpr]bool),
		layoutPosCalls:     make(map[*syntax.CallExpr]bool),
		unsafeNumericCalls: make(map[*syntax.CallExpr]bool),
		sigVars:            make(map[*types2.Var]bool),
		totalVarUses:       make(map[*types2.Var]int),
		unknownTypeCache:   make(map[types2.Type]bool),
	}
	noteSig := func(sig *types2.Signature) {
		if sig == nil {
			return
		}
		if recv := sig.Recv(); recv != nil {
			ctx.sigVars[recv] = true
		}
		for i := range sig.Params().Len() {
			ctx.sigVars[sig.Params().At(i)] = true
		}
		for i := range sig.Results().Len() {
			ctx.sigVars[sig.Results().At(i)] = true
		}
	}
	fileScope := info.Scopes[f]
	for _, decl := range f.DeclList {
		fn, ok := decl.(*syntax.FuncDecl)
		if !ok {
			continue
		}
		var sig *types2.Signature
		if obj, ok := info.Defs[fn.Name].(*types2.Func); ok && obj != nil {
			sig, _ = obj.Type().(*types2.Signature)
			noteSig(sig)
		}
		if fn.Body == nil {
			continue
		}
		blockedMethod := fn.Recv != nil && sig != nil &&
			(sig.RecvTypeParams().Len() > 0 || sig.TypeParams().Len() > 0) &&
			!types2.LogosUsesComptime(fn, fileScope)
		syntax.Inspect(fn.Body, func(n syntax.Node) bool {
			if call, ok := n.(*syntax.CallExpr); ok {
				ctx.inFuncCalls[call] = true
				if blockedMethod {
					ctx.blockedMethodCalls[call] = true
				}
			}
			return true
		})
	}
	syntax.Inspect(f, func(n syntax.Node) bool {
		switch n := n.(type) {
		case *syntax.FuncLit:
			if sig, ok := info.TypeOf(n).(*types2.Signature); ok {
				noteSig(sig)
			}
		case *syntax.ExprStmt:
			if call, ok := n.X.(*syntax.CallExpr); ok {
				ctx.exprStmtCalls[call] = true
			}
		case *syntax.CallStmt:
			if call, ok := syntax.Unparen(n.Call).(*syntax.CallExpr); ok {
				ctx.goDeferCalls[call] = true
			}
		case *syntax.Name:
			if v, ok := info.Uses[n].(*types2.Var); ok && v != nil {
				ctx.totalVarUses[v]++
			}
		}
		return true
	})
	var markLayoutPos func(syntax.Node, bool)
	markLayoutPos = func(root syntax.Node, active bool) {
		if root == nil {
			return
		}
		syntax.Inspect(root, func(cur syntax.Node) bool {
			if cur == nil {
				return false
			}
			if active {
				if call, ok := cur.(*syntax.CallExpr); ok {
					ctx.layoutPosCalls[call] = true
				}
				return true
			}
			switch st := cur.(type) {
			case *syntax.ConstForStmt:
				markLayoutPos(st.Range, true)
				markLayoutPos(st.Body, true)
				return false
			case *syntax.ConstIfStmt:
				markLayoutPos(st.Cond, true)
				markLayoutPos(st.Then, false)
				markLayoutPos(st.Else, false)
				return false
			}
			return true
		})
	}
	for _, decl := range f.DeclList {
		fn, ok := decl.(*syntax.FuncDecl)
		if !ok {
			continue
		}
		if len(fn.TParamList) > 0 {
			markLayoutPos(fn, true)
		} else if fn.Body != nil {
			markLayoutPos(fn.Body, false)
		}
	}
	markLintUnsafeNumericCalls(f, info, ctx.unsafeNumericCalls)
	return ctx
}

func lintConversionSafeForNumericConst(dst types2.Type) bool {
	if dst == nil {
		return false
	}
	switch u := dst.Underlying().(type) {
	case *types2.Interface:
		return true
	case *types2.Basic:
		return u.Info()&(types2.IsFloat|types2.IsComplex) != 0
	}
	return false
}

func markLintUnsafeNumericCalls(root syntax.Node, info *types2.Info, out map[*syntax.CallExpr]bool) {
	var walk func(syntax.Node, bool)
	walk = func(n syntax.Node, unsafe bool) {
		if n == nil {
			return
		}
		switch e := n.(type) {
		case *syntax.ParenExpr:
			walk(e.X, unsafe)
			return
		case *syntax.Operation:
			if e.Y == nil {
				switch e.Op {
				case syntax.Sub, syntax.Xor:
					walk(e.X, true)
				case syntax.Add:
					walk(e.X, unsafe)
				default:
					walk(e.X, false)
				}
				return
			}
			switch e.Op {
			case syntax.Shl, syntax.Shr, syntax.Add, syntax.Sub, syntax.Mul:
				walk(e.X, true)
				walk(e.Y, true)
			case syntax.And, syntax.Or, syntax.Xor, syntax.AndNot:
				walk(e.X, unsafe)
				walk(e.Y, unsafe)
			case syntax.Div, syntax.Rem:
				lhsUnsafe := unsafe
				if tv, ok := info.Types[e.Y]; ok && tv.Value != nil {
					iv := constant.ToInt(tv.Value)
					if iv.Kind() != constant.Int || constant.Sign(iv) <= 0 {
						lhsUnsafe = true
					}
				}
				walk(e.X, lhsUnsafe)
				walk(e.Y, true)
			default:
				walk(e.X, false)
				walk(e.Y, false)
			}
			return
		case *syntax.CallExpr:
			if unsafe {
				out[e] = true
			}
			if len(e.ArgList) == 1 && !e.HasDots && info.Types[e.Fun].IsType() {
				walk(e.Fun, false)
				walk(e.ArgList[0], unsafe || !lintConversionSafeForNumericConst(info.TypeOf(e)))
				return
			}
			walk(e.Fun, false)
			for _, arg := range e.ArgList {
				walk(arg, false)
			}
			return
		case *syntax.IndexExpr:
			walk(e.X, false)
			walk(e.Index, !info.Types[e.X].IsType())
			return
		case *syntax.SliceExpr:
			walk(e.X, false)
			for _, idx := range e.Index {
				walk(idx, true)
			}
			return
		}
		syntax.Inspect(n, func(cur syntax.Node) bool {
			if cur == nil || cur == n {
				return true
			}
			switch cur.(type) {
			case *syntax.ParenExpr, *syntax.Operation, *syntax.CallExpr, *syntax.IndexExpr, *syntax.SliceExpr:
				walk(cur, false)
				return false
			}
			return true
		})
	}
	walk(root, false)
}

func (ctx *lintReflectContext) isBlockLocalVar(v *types2.Var) bool {
	if v == nil || v.IsField() || ctx.sigVars[v] {
		return false
	}
	if pkg := v.Pkg(); pkg != nil && v.Parent() == pkg.Scope() {
		return false
	}
	return v.Parent() != nil
}

func checkStaticReflect(pass *Pass) {
	if pass.Info == nil || pass.Kind != KindLgo {
		return
	}
	for _, f := range pass.Files {
		checkStaticReflectFile(pass, f)
	}
}

func checkStaticReflectFile(pass *Pass, f *syntax.File) {
	src := pass.Source(f)
	reflectImps := make(map[*types2.PkgName]*syntax.ImportDecl)
	comptimeQual := ""
	for _, decl := range f.DeclList {
		imp, ok := decl.(*syntax.ImportDecl)
		if !ok || imp.Path == nil {
			continue
		}
		pn := pass.Info.PkgNameOf(imp)
		if pn == nil || pn.Imported() == nil {
			continue
		}
		switch pn.Imported().Path() {
		case "reflect":
			if pn.Name() != "." && pn.Name() != "_" {
				reflectImps[pn] = imp
			}
		case "comptime":
			if pn.Name() != "." && pn.Name() != "_" {
				comptimeQual = pn.Name()
			}
		}
	}
	if len(reflectImps) == 0 {
		return
	}
	qual := comptimeQual
	if qual == "" {
		qual = "comptime"
	}

	rctx := buildLintReflectContext(f, pass.Info)
	totalPkgRefs := make(map[*types2.PkgName]int)
	syntax.Inspect(f, func(n syntax.Node) bool {
		id, ok := n.(*syntax.Name)
		if !ok {
			return true
		}
		if pn, ok := pass.Info.Uses[id].(*types2.PkgName); ok && reflectImps[pn] != nil {
			totalPkgRefs[pn]++
		}
		return true
	})

	var matches []staticReflectMatch
	syntax.Inspect(f, func(n syntax.Node) bool {
		call, ok := n.(*syntax.CallExpr)
		if !ok {
			return true
		}
		m, ok := matchStaticReflectCall(pass, f, src, call, reflectImps, qual, &rctx)
		if !ok {
			return true
		}
		matches = append(matches, m)
		return false
	})

	for _, m := range matches {
		end := pass.CallEnd(f, m.call)
		fix := Fix{
			Description: "replace with " + m.replacement,
			Replacement: m.replacement,
		}
		if len(src) > 0 && !staticReflectHasInnerComment(src, syntax.StartPos(m.call), end) {
			if comptimeQual == "" {
				if edits, ok := staticReflectImportEdits(src, m.imp, totalPkgRefs[m.pkg] == 1); ok {
					fix = fix.WithEdits(edits)
				} else {
					fix = Fix{}
				}
			} else if totalPkgRefs[m.pkg] == 1 {
				if edits, ok := staticReflectRemoveImportEdits(src, f.Pos().Base(), m.imp); ok {
					fix = fix.WithEdits(edits)
				} else {
					fix = Fix{}
				}
			}
		} else {
			fix = Fix{}
		}
		var fixes []Fix
		if fix.Replacement != "" {
			fixes = []Fix{fix}
		}
		pass.Report(Diagnostic{
			Pos:     syntax.StartPos(m.call),
			End:     end,
			Message: fmt.Sprintf("static reflection query %s can be evaluated at compile time via %s", m.reflectExpr, m.replacement),
			Fixes:   fixes,
		})
	}
}

func matchStaticReflectCall(pass *Pass, f *syntax.File, src []byte, call *syntax.CallExpr, pkgs map[*types2.PkgName]*syntax.ImportDecl, qual string, rctx *lintReflectContext) (staticReflectMatch, bool) {
	var zero staticReflectMatch
	if len(call.ArgList) != 0 || call.HasDots {
		return zero, false
	}
	if rctx.blockedMethodCalls[call] || rctx.goDeferCalls[call] {
		return zero, false
	}
	sel, ok := syntax.Unparen(call.Fun).(*syntax.SelectorExpr)
	if !ok || sel.Sel == nil {
		return zero, false
	}
	rcall, ok := syntax.Unparen(sel.X).(*syntax.CallExpr)
	if !ok || rcall.HasDots {
		return zero, false
	}
	pkg, targText, targType, entryDesc, ok := extractLintReflectTarget(pass, f, src, rcall, pkgs, rctx)
	if !ok {
		return zero, false
	}
	if staticReflectShadowedAt(pass, f, call.Pos(), qual) {
		return zero, false
	}
	rep, ok := staticReflectReplacement(pass, f, call, qual, sel.Sel.Value, targText, targType, rctx)
	if !ok {
		return zero, false
	}
	if rctx.exprStmtCalls[call] {
		rep = "_ = " + rep
	}
	return staticReflectMatch{
		call:        call,
		pkg:         pkg,
		imp:         pkgs[pkg],
		reflectExpr: entryDesc + "." + sel.Sel.Value + "()",
		replacement: rep,
	}, true
}

func staticReflectReplacement(pass *Pass, f *syntax.File, call *syntax.CallExpr, qual, method, targText string, targType types2.Type, rctx *lintReflectContext) (string, bool) {
	pos := call.Pos()
	switch method {
	case "Name":
		if !types2.LogosComptimeMetaValid("TypeName", targType, rctx.unknownTypeCache) {
			return "", false
		}
		return qual + ".TypeName[" + targText + "]()", true
	case "String":
		if !types2.LogosComptimeMetaValid("TypeString", targType, rctx.unknownTypeCache) {
			return "", false
		}
		return qual + ".TypeString[" + targText + "]()", true
	case "PkgPath":
		if !types2.LogosComptimeMetaValid("PkgPath", targType, rctx.unknownTypeCache) {
			return "", false
		}
		return qual + ".PkgPath[" + targText + "]()", true
	case "Comparable":
		if !types2.LogosComptimeMetaValid("Comparable", targType, rctx.unknownTypeCache) {
			return "", false
		}
		return qual + ".Comparable[" + targText + "]()", true
	case "NumField":
		if rctx.unsafeNumericCalls[call] || !types2.LogosComptimeMetaValid("NumField", targType, rctx.unknownTypeCache) || staticReflectShadowedAt(pass, f, pos, "int") {
			return "", false
		}
		return "int(" + qual + ".NumField[" + targText + "]())", true
	case "Size":
		if rctx.unsafeNumericCalls[call] || !rctx.layoutPosCalls[call] || staticReflectShadowedAt(pass, f, pos, "uintptr") {
			return "", false
		}
		return "uintptr(" + qual + ".SizeOf[" + targText + "]())", true
	case "Align":
		if rctx.unsafeNumericCalls[call] || !rctx.layoutPosCalls[call] || staticReflectShadowedAt(pass, f, pos, "int") {
			return "", false
		}
		return "int(" + qual + ".AlignOf[" + targText + "]())", true
	case "Len":
		if rctx.unsafeNumericCalls[call] || !rctx.layoutPosCalls[call] || staticReflectShadowedAt(pass, f, pos, "int") {
			return "", false
		}
		if _, isArr := targType.Underlying().(*types2.Array); !isArr {
			return "", false
		}
		return "int(" + qual + ".Len[" + targText + "]())", true
	}
	return "", false
}

func extractLintReflectTarget(pass *Pass, f *syntax.File, src []byte, rcall *syntax.CallExpr, pkgs map[*types2.PkgName]*syntax.ImportDecl, rctx *lintReflectContext) (*types2.PkgName, string, types2.Type, string, bool) {
	if idx, ok := syntax.Unparen(rcall.Fun).(*syntax.IndexExpr); ok && len(rcall.ArgList) == 0 {
		sel, ok := syntax.Unparen(idx.X).(*syntax.SelectorExpr)
		if !ok || sel.Sel == nil || sel.Sel.Value != "TypeFor" {
			return nil, "", nil, "", false
		}
		qn, ok := sel.X.(*syntax.Name)
		if !ok {
			return nil, "", nil, "", false
		}
		pn, ok := pass.Info.Uses[qn].(*types2.PkgName)
		if !ok || pkgs[pn] == nil {
			return nil, "", nil, "", false
		}
		targs := syntax.UnpackListExpr(idx.Index)
		if len(targs) != 1 {
			return nil, "", nil, "", false
		}
		targType := pass.Info.TypeOf(targs[0])
		if targType == nil {
			return nil, "", nil, "", false
		}
		targText, ok := staticReflectTypeForArgText(src, idx)
		if !ok {
			targText = types2.TypeString(targType, types2.RelativeTo(pass.Pkg))
			if !staticReflectTypeSpellable(pass, f, rcall.Pos(), targType) {
				return nil, "", nil, "", false
			}
		}
		return pn, targText, targType, pn.Name() + ".TypeFor[" + targText + "]()", true
	}
	sel, ok := syntax.Unparen(rcall.Fun).(*syntax.SelectorExpr)
	if !ok || sel.Sel == nil || sel.Sel.Value != "TypeOf" || len(rcall.ArgList) != 1 {
		return nil, "", nil, "", false
	}
	qn, ok := sel.X.(*syntax.Name)
	if !ok {
		return nil, "", nil, "", false
	}
	pn, ok := pass.Info.Uses[qn].(*types2.PkgName)
	if !ok || pkgs[pn] == nil {
		return nil, "", nil, "", false
	}
	arg := syntax.Unparen(rcall.ArgList[0])
	if !staticReflectIsPureExpr(pass.Info, arg) {
		return nil, "", nil, "", false
	}
	if !rctx.inFuncCalls[rcall] && lintExprRefsPkgVar(pass.Info, arg) {
		return nil, "", nil, "", false
	}
	if lintArgStrandsLocal(pass.Info, arg, rctx) {
		return nil, "", nil, "", false
	}
	argType := pass.Info.TypeOf(arg)
	if argType == nil || types2.IsInterface(argType) {
		return nil, "", nil, "", false
	}
	if b, ok := argType.(*types2.Basic); ok && b.Info()&types2.IsUntyped != 0 {
		argType = types2.Default(argType)
	}
	spelled, ok := spellStaticReflectType(pass, f, arg.Pos(), argType)
	if !ok {
		return nil, "", nil, "", false
	}
	return pn, spelled, argType, pn.Name() + ".TypeOf(...)", true
}

func lintExprRefsPkgVar(info *types2.Info, e syntax.Expr) bool {
	if info == nil || e == nil {
		return false
	}
	found := false
	syntax.Inspect(e, func(n syntax.Node) bool {
		if id, ok := n.(*syntax.Name); ok {
			if v, ok := info.Uses[id].(*types2.Var); ok && v != nil && !v.IsField() {
				if pkg := v.Pkg(); pkg != nil && v.Parent() == pkg.Scope() {
					found = true
					return false
				}
			}
		}
		return !found
	})
	return found
}

func lintArgStrandsLocal(info *types2.Info, arg syntax.Expr, rctx *lintReflectContext) bool {
	argUses := make(map[*types2.Var]int)
	syntax.Inspect(arg, func(n syntax.Node) bool {
		if id, ok := n.(*syntax.Name); ok {
			if v, ok := info.Uses[id].(*types2.Var); ok && rctx.isBlockLocalVar(v) {
				argUses[v]++
			}
		}
		return true
	})
	for v, count := range argUses {
		if count >= rctx.totalVarUses[v] {
			return true
		}
	}
	return false
}

func staticReflectIsPureExpr(info *types2.Info, e syntax.Expr) bool {
	if info == nil || e == nil {
		return false
	}
	switch e := syntax.Unparen(e).(type) {
	case *syntax.Name:
		if e.Value == "nil" {
			return false
		}
		switch info.Uses[e].(type) {
		case *types2.Var, *types2.Const:
			return true
		}
		return false
	case *syntax.BasicLit:
		return true
	case *syntax.Operation:
		if (e.Op == syntax.And || e.Op == syntax.Add || e.Op == syntax.Sub) && e.Y == nil {
			return staticReflectIsPureExpr(info, e.X)
		}
	case *syntax.CompositeLit:
		litType := info.TypeOf(e)
		if litType == nil {
			return false
		}
		under := litType.Underlying()
		if mp, isMap := under.(*types2.Map); isMap && len(e.ElemList) > 0 && staticReflectCanHoldInterface(mp.Key(), make(map[types2.Type]bool)) {
			return false
		}
		_, isStruct := under.(*types2.Struct)
		for _, el := range e.ElemList {
			if kv, ok := el.(*syntax.KeyValueExpr); ok {
				if !isStruct && !staticReflectIsPureExpr(info, kv.Key) {
					return false
				}
				if !staticReflectIsPureExpr(info, kv.Value) {
					return false
				}
				continue
			}
			if !staticReflectIsPureExpr(info, el) {
				return false
			}
		}
		return true
	}
	return false
}

func staticReflectCanHoldInterface(t types2.Type, seen map[types2.Type]bool) bool {
	if t == nil {
		return false
	}
	t = types2.Unalias(t)
	if seen[t] {
		return false
	}
	seen[t] = true
	if _, isTP := t.(*types2.TypeParam); isTP {
		return true
	}
	switch u := t.Underlying().(type) {
	case *types2.Interface:
		return true
	case *types2.Array:
		return u.Len() > 0 && staticReflectCanHoldInterface(u.Elem(), seen)
	case *types2.Struct:
		for i := range u.NumFields() {
			if staticReflectCanHoldInterface(u.Field(i).Type(), seen) {
				return true
			}
		}
	}
	return false
}

func staticReflectTypeSpellable(pass *Pass, f *syntax.File, pos syntax.Pos, t types2.Type) bool {
	_, ok := spellStaticReflectType(pass, f, pos, t)
	return ok
}

func spellStaticReflectType(pass *Pass, f *syntax.File, pos syntax.Pos, t types2.Type) (string, bool) {
	switch u := types2.Unalias(t).(type) {
	case *types2.Basic:
		if u.Info()&types2.IsUntyped != 0 || u.Kind() == types2.Invalid || u.Kind() == types2.UnsafePointer {
			return "", false
		}
		name := types2.Typ[u.Kind()].Name()
		if staticReflectShadowedAt(pass, f, pos, name) {
			return "", false
		}
		return name, true
	case *types2.Pointer:
		elem, ok := spellStaticReflectType(pass, f, pos, u.Elem())
		if !ok {
			return "", false
		}
		return "*" + elem, true
	case *types2.Slice:
		elem, ok := spellStaticReflectType(pass, f, pos, u.Elem())
		if !ok {
			return "", false
		}
		return "[]" + elem, true
	case *types2.Array:
		elem, ok := spellStaticReflectType(pass, f, pos, u.Elem())
		if !ok {
			return "", false
		}
		return fmt.Sprintf("[%d]%s", u.Len(), elem), true
	case *types2.Map:
		k, okK := spellStaticReflectType(pass, f, pos, u.Key())
		v, okV := spellStaticReflectType(pass, f, pos, u.Elem())
		if !okK || !okV {
			return "", false
		}
		return "map[" + k + "]" + v, true
	case *types2.TypeParam:
		name := u.Obj().Name()
		if scope := staticReflectInnermostScope(pass, f, pos); scope != nil {
			if found := scope.LookupParent(name, pos); found == u.Obj() {
				return name, true
			}
		}
		return "", false
	case *types2.Named:
		if u.TypeArgs().Len() > 0 {
			return "", false
		}
		obj := u.Obj()
		if obj == nil {
			return "", false
		}
		if obj.Pkg() == nil {
			if staticReflectShadowedAt(pass, f, pos, obj.Name()) {
				return "", false
			}
			return obj.Name(), true
		}
		if scope := staticReflectInnermostScope(pass, f, pos); scope != nil {
			if found := scope.LookupParent(obj.Name(), pos); found == obj {
				return obj.Name(), true
			}
		}
		for _, decl := range f.DeclList {
			imp, ok := decl.(*syntax.ImportDecl)
			if !ok {
				continue
			}
			pn := pass.Info.PkgNameOf(imp)
			if pn != nil && pn.Imported() == obj.Pkg() && pn.Name() != "." && pn.Name() != "_" && !staticReflectShadowedAt(pass, f, pos, pn.Name()) {
				return pn.Name() + "." + obj.Name(), true
			}
		}
	}
	return "", false
}

func staticReflectInnermostScope(pass *Pass, f *syntax.File, pos syntax.Pos) *types2.Scope {
	if pass.Info == nil {
		return nil
	}
	fileScope := pass.Info.Scopes[f]
	if fileScope == nil && pass.Pkg != nil {
		return pass.Pkg.Scope().Innermost(pos)
	}
	if fileScope == nil {
		return nil
	}
	return fileScope.Innermost(pos)
}

func staticReflectShadowedAt(pass *Pass, f *syntax.File, pos syntax.Pos, name string) bool {
	scope := staticReflectInnermostScope(pass, f, pos)
	if scope == nil {
		return false
	}
	obj := scope.LookupParent(name, pos)
	if obj == nil || obj.Parent() == types2.Universe {
		return false
	}
	if pn, ok := obj.(*types2.PkgName); ok && pn.Imported() != nil && pn.Imported().Path() == "comptime" {
		return false
	}
	return true
}

func staticReflectTypeForArgText(src []byte, idx *syntax.IndexExpr) (string, bool) {
	endPos, ok := syntax.BracketEnd(src, idx.Pos(), syntax.LogosMode)
	if !ok {
		return "", false
	}
	s, ok1 := sourceOffset(src, idx.Pos())
	e, ok2 := sourceOffset(src, endPos)
	if !ok1 || !ok2 || s+1 >= e-1 {
		return "", false
	}
	text := strings.TrimSpace(string(src[s+1 : e-1]))
	text = strings.TrimSpace(strings.TrimSuffix(text, ","))
	return text, text != ""
}

func staticReflectHasInnerComment(src []byte, startPos, endPos syntax.Pos) bool {
	s, ok1 := sourceOffset(src, startPos)
	e, ok2 := sourceOffset(src, endPos)
	if !ok1 || !ok2 || s >= e || e > len(src) {
		return true
	}
	chunk := string(src[s:e])
	return strings.Contains(chunk, "//") || strings.Contains(chunk, "/*")
}

func staticReflectImportEdits(src []byte, imp *syntax.ImportDecl, replaceReflect bool) ([]SpanEdit, bool) {
	if imp == nil || imp.Path == nil {
		return nil, false
	}
	specStart := imp.Path.Pos()
	if imp.LocalPkgName != nil {
		specStart = imp.LocalPkgName.Pos()
	}
	specEnd := syntax.EndPos(imp.Path)
	s0, ok1 := sourceOffset(src, specStart)
	s1, ok2 := sourceOffset(src, specEnd)
	if !ok1 || !ok2 || s0 >= s1 || s1 > len(src) {
		return nil, false
	}
	origSpec := string(src[s0:s1])
	if replaceReflect {
		return []SpanEdit{{
			Pos:         specStart,
			End:         specEnd,
			Replacement: `"comptime"`,
		}}, true
	}
	if imp.Group != nil {
		return []SpanEdit{{
			Pos:         specStart,
			End:         specEnd,
			Replacement: "\"comptime\"\n\t" + origSpec,
		}}, true
	}
	return []SpanEdit{{
		Pos:         specStart,
		End:         specEnd,
		Replacement: origSpec + "\nimport \"comptime\"",
	}}, true
}

func staticReflectRemoveImportEdits(src []byte, base *syntax.PosBase, imp *syntax.ImportDecl) ([]SpanEdit, bool) {
	if imp == nil || imp.Path == nil || base == nil {
		return nil, false
	}
	specStart := imp.Path.Pos()
	if imp.LocalPkgName != nil {
		specStart = imp.LocalPkgName.Pos()
	}
	specEnd := syntax.EndPos(imp.Path)
	s0, ok1 := sourceOffset(src, specStart)
	s1, ok2 := sourceOffset(src, specEnd)
	if !ok1 || !ok2 || s0 >= s1 || s1 > len(src) {
		return nil, false
	}
	if imp.Group == nil {
		prefix := string(src[:s0])
		kw := strings.LastIndex(prefix, "import")
		if kw < 0 || strings.TrimSpace(prefix[kw+len("import"):]) != "" {
			return nil, false
		}
		rmStart := kw
		for rmStart > 0 && (src[rmStart-1] == ' ' || src[rmStart-1] == '\t') {
			rmStart--
		}
		rmEnd := s1
		for rmEnd < len(src) && (src[rmEnd] == ' ' || src[rmEnd] == '\t' || src[rmEnd] == ';') {
			rmEnd++
		}
		if rmEnd < len(src) && src[rmEnd] == '\r' {
			rmEnd++
		}
		if rmEnd < len(src) && src[rmEnd] == '\n' {
			rmEnd++
		}
		pos, okP := byteOffsetToPos(src, base, rmStart)
		end, okE := byteOffsetToPos(src, base, rmEnd)
		if !okP || !okE {
			return nil, false
		}
		return []SpanEdit{{Pos: pos, End: end, Replacement: ""}}, true
	}
	lineStart := s0
	for lineStart > 0 && (src[lineStart-1] == ' ' || src[lineStart-1] == '\t') {
		lineStart--
	}
	if lineStart == 0 || src[lineStart-1] != '\n' {
		return nil, false
	}
	lineEnd := s1
	for lineEnd < len(src) && (src[lineEnd] == ' ' || src[lineEnd] == '\t' || src[lineEnd] == ';') {
		lineEnd++
	}
	if lineEnd < len(src) && src[lineEnd] == '\r' {
		lineEnd++
	}
	if lineEnd >= len(src) || src[lineEnd] != '\n' {
		return nil, false
	}
	pos, okP := byteOffsetToPos(src, base, lineStart)
	end, okE := byteOffsetToPos(src, base, lineEnd+1)
	if !okP || !okE {
		return nil, false
	}
	return []SpanEdit{{Pos: pos, End: end, Replacement: ""}}, true
}

func byteOffsetToPos(src []byte, base *syntax.PosBase, off int) (syntax.Pos, bool) {
	if off < 0 || off > len(src) || base == nil {
		return syntax.Pos{}, false
	}
	var line, col uint = 1, 1
	for i := range off {
		if src[i] == '\n' {
			line++
			col = 1
		} else {
			col++
		}
	}
	return syntax.MakePos(base, line, col), true
}
