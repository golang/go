// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package logos

import (
	"fmt"
	"go/constant"
	"strings"

	"cmd/compile/internal/syntax"
	"cmd/compile/internal/types2"
)

const nextRuleReflect = "reflect-comptime"

type nextReflectEvent struct {
	call      *syntax.CallExpr
	pkg       *types2.PkgName
	typeOfArg syntax.Expr
	start     int
	end       int
	trailing  string
	rep       string
	eligible  bool
}

type nextReflectContext struct {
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

func buildNextReflectContext(f *syntax.File, info *types2.Info) nextReflectContext {
	ctx := nextReflectContext{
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
			if call, ok := unwrapParen(n.Call).(*syntax.CallExpr); ok {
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
	markNextUnsafeNumericCalls(f, info, ctx.unsafeNumericCalls)
	return ctx
}

func nextConversionSafeForNumericConst(dst types2.Type) bool {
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

func markNextUnsafeNumericCalls(root syntax.Node, info *types2.Info, out map[*syntax.CallExpr]bool) {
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
				walk(e.ArgList[0], unsafe || !nextConversionSafeForNumericConst(info.TypeOf(e)))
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

func (ctx *nextReflectContext) isBlockLocalVar(v *types2.Var) bool {
	if v == nil || v.IsField() || ctx.sigVars[v] {
		return false
	}
	if pkg := v.Pkg(); pkg != nil && v.Parent() == pkg.Scope() {
		return false
	}
	return v.Parent() != nil
}

func (s *nextScan) reflectFile(f *syntax.File) {
	if s.info == nil {
		return
	}
	var reflectImps []*syntax.ImportDecl
	reflectPkgs := make(map[*types2.PkgName]*syntax.ImportDecl)
	comptimeQual := ""
	for _, decl := range f.DeclList {
		imp, ok := decl.(*syntax.ImportDecl)
		if !ok || imp.Path == nil {
			continue
		}
		pn := s.info.PkgNameOf(imp)
		if pn == nil || pn.Imported() == nil {
			continue
		}
		switch pn.Imported().Path() {
		case "reflect":
			if pn.Name() != "." && pn.Name() != "_" {
				reflectPkgs[pn] = imp
				reflectImps = append(reflectImps, imp)
			}
		case "comptime":
			if pn.Name() != "." && pn.Name() != "_" {
				comptimeQual = pn.Name()
			}
		}
	}
	if len(reflectPkgs) == 0 {
		return
	}
	qual := comptimeQual
	if qual == "" {
		qual = "comptime"
	}

	var existingSpans [][2]int
	posBase := f.Pos().Base()
	for _, ed := range s.edits {
		es, err1 := offsetOf(s.starts, len(s.src), syntax.MakePos(posBase, uint(ed.StartLine), uint(ed.StartCol)))
		ee, err2 := offsetOf(s.starts, len(s.src), syntax.MakePos(posBase, uint(ed.EndLine), uint(ed.EndCol)))
		if err1 == nil && err2 == nil {
			existingSpans = append(existingSpans, [2]int{es, ee})
		}
	}
	overlapsExisting := func(start, end int) bool {
		for _, sp := range existingSpans {
			if start < sp[1] && sp[0] < end {
				return true
			}
		}
		return false
	}

	rctx := buildNextReflectContext(f, s.info)
	var events []nextReflectEvent
	rewrittenPkgRefs := make(map[*types2.PkgName]int)
	var visit func(syntax.Node) bool
	visit = func(n syntax.Node) bool {
		call, ok := n.(*syntax.CallExpr)
		if !ok {
			return true
		}
		if cs, okS := s.startOf(call); okS {
			if ce, okE := s.endOf(call); okE && overlapsExisting(cs, ce) {
				return false
			}
		}
		if ev, ok := s.matchReflectQueryCall(f, call, reflectPkgs, qual, &rctx); ok {
			events = append(events, ev)
			if ev.eligible {
				rewrittenPkgRefs[ev.pkg]++
				return false
			}
			return true
		}
		if pkg := s.directReflectEntryPkg(call, reflectPkgs); pkg != nil {
			events = append(events, nextReflectEvent{call: call, pkg: pkg})
		}
		return true
	}
	syntax.Inspect(f, visit)
	if len(events) == 0 {
		return
	}

	// Ensure removing reflect.TypeOf(arg) operands across the batch never strands
	// a block-local variable with zero remaining uses.
	candidateLocalUses := make(map[*types2.Var]int)
	for i := range events {
		if !events[i].eligible || events[i].typeOfArg == nil {
			continue
		}
		syntax.Inspect(events[i].typeOfArg, func(n syntax.Node) bool {
			if id, ok := n.(*syntax.Name); ok {
				if v, ok := s.info.Uses[id].(*types2.Var); ok && rctx.isBlockLocalVar(v) {
					candidateLocalUses[v]++
				}
			}
			return true
		})
	}
	for i := range events {
		if !events[i].eligible || events[i].typeOfArg == nil {
			continue
		}
		strandsLocal := false
		syntax.Inspect(events[i].typeOfArg, func(n syntax.Node) bool {
			if id, ok := n.(*syntax.Name); ok {
				if v, ok := s.info.Uses[id].(*types2.Var); ok && rctx.isBlockLocalVar(v) {
					if candidateLocalUses[v] >= rctx.totalVarUses[v] {
						strandsLocal = true
						return false
					}
				}
			}
			return !strandsLocal
		})
		if strandsLocal {
			events[i].eligible = false
			rewrittenPkgRefs[events[i].pkg]--
		}
	}

	totalPkgRefs := make(map[*types2.PkgName]int)
	syntax.Inspect(f, func(n syntax.Node) bool {
		id, ok := n.(*syntax.Name)
		if !ok {
			return true
		}
		if pn, ok := s.info.Uses[id].(*types2.PkgName); ok && reflectPkgs[pn] != nil {
			totalPkgRefs[pn]++
		}
		return true
	})

	anyEligible := false
	type fallbackKey struct {
		start int
		end   int
	}
	seenFallbacks := make(map[fallbackKey]bool)
	for _, ev := range events {
		if !ev.eligible {
			key := fallbackKey{start: int(ev.call.Pos().Line()), end: int(syntax.EndPos(ev.call).Line())}
			if seenFallbacks[key] {
				continue
			}
			seenFallbacks[key] = true
			s.tasks = append(s.tasks, NextTask{
				Category:    "ai-patch",
				Rule:        nextRuleReflect,
				StartLine:   key.start,
				EndLine:     key.end,
				Instruction: "replace dynamic reflect inspection with comptime intrinsics (const for over comptime.Fields[T](), const if predicates, or const switch) where types are known at compile time",
			})
			continue
		}
		anyEligible = true
		s.emitEdit(nextRuleReflect, ev.start, ev.end, ev.rep+ev.trailing)
	}
	if !anyEligible {
		return
	}
	imp := reflectImps[0]
	pn := s.info.PkgNameOf(imp)
	specPos := imp.Path.Pos()
	if imp.LocalPkgName != nil {
		specPos = imp.LocalPkgName.Pos()
	}
	start, errS := offsetOf(s.starts, len(s.src), specPos)
	end, okE := s.endOf(imp.Path)
	if errS != nil || !okE || start >= end {
		return
	}
	allReflectRewritten := pn != nil && totalPkgRefs[pn] > 0 && totalPkgRefs[pn] == rewrittenPkgRefs[pn]
	if comptimeQual != "" {
		if allReflectRewritten {
			if rmStart, rmEnd, ok := s.unusedImportRemoveSpan(imp, start, end); ok {
				s.emitEdit(nextRuleReflect, rmStart, rmEnd, "")
			}
		}
		return
	}
	if allReflectRewritten {
		s.emitEdit(nextRuleReflect, start, end, `"comptime"`)
		return
	}
	origSpec := strings.TrimSpace(string(s.src[start:end]))
	if imp.Group != nil {
		s.emitEdit(nextRuleReflect, start, end, "\"comptime\"\n\t"+origSpec)
	} else if kwStart := s.importKeywordStart(start); kwStart >= 0 {
		s.emitEdit(nextRuleReflect, kwStart, end, "import (\n\t\"comptime\"\n\t"+origSpec+"\n)")
	}
}

func (s *nextScan) unusedImportRemoveSpan(imp *syntax.ImportDecl, specStart, specEnd int) (int, int, bool) {
	if imp.Group == nil {
		kwStart := s.importKeywordStart(specStart)
		if kwStart < 0 {
			return 0, 0, false
		}
		rmStart := kwStart
		for rmStart > 0 && (s.src[rmStart-1] == ' ' || s.src[rmStart-1] == '\t') {
			rmStart--
		}
		rmEnd := specEnd
		for rmEnd < len(s.src) && (s.src[rmEnd] == ' ' || s.src[rmEnd] == '\t' || s.src[rmEnd] == ';') {
			rmEnd++
		}
		if rmEnd < len(s.src) && s.src[rmEnd] == '\r' {
			rmEnd++
		}
		if rmEnd < len(s.src) && s.src[rmEnd] == '\n' {
			rmEnd++
		}
		return rmStart, rmEnd, true
	}
	lineStart := specStart
	for lineStart > 0 && (s.src[lineStart-1] == ' ' || s.src[lineStart-1] == '\t') {
		lineStart--
	}
	if lineStart == 0 || s.src[lineStart-1] != '\n' {
		return 0, 0, false
	}
	lineEnd := specEnd
	for lineEnd < len(s.src) && (s.src[lineEnd] == ' ' || s.src[lineEnd] == '\t' || s.src[lineEnd] == ';') {
		lineEnd++
	}
	if lineEnd < len(s.src) && s.src[lineEnd] == '\r' {
		lineEnd++
	}
	if lineEnd >= len(s.src) || s.src[lineEnd] != '\n' {
		return 0, 0, false
	}
	return lineStart, lineEnd + 1, true
}

func (s *nextScan) importKeywordStart(specStart int) int {
	prefix := string(s.src[:specStart])
	idx := strings.LastIndex(prefix, "import")
	if idx < 0 {
		return -1
	}
	if strings.TrimSpace(prefix[idx+len("import"):]) != "" {
		return -1
	}
	return idx
}

func (s *nextScan) directReflectEntryPkg(call *syntax.CallExpr, pkgs map[*types2.PkgName]*syntax.ImportDecl) *types2.PkgName {
	fun := unwrapParen(call.Fun)
	if idx, ok := fun.(*syntax.IndexExpr); ok {
		fun = unwrapParen(idx.X)
	}
	sel, ok := fun.(*syntax.SelectorExpr)
	if !ok {
		return nil
	}
	switch sel.Sel.Value {
	case "TypeOf", "TypeFor", "ValueOf", "DeepEqual", "New", "Zero":
	default:
		return nil
	}
	qn, ok := sel.X.(*syntax.Name)
	if !ok {
		return nil
	}
	pn, ok := s.info.Uses[qn].(*types2.PkgName)
	if !ok || pkgs[pn] == nil {
		return nil
	}
	return pn
}

func (s *nextScan) matchReflectQueryCall(f *syntax.File, call *syntax.CallExpr, pkgs map[*types2.PkgName]*syntax.ImportDecl, qual string, rctx *nextReflectContext) (nextReflectEvent, bool) {
	var zero nextReflectEvent
	if len(call.ArgList) != 0 || call.HasDots {
		return zero, false
	}
	sel, ok := unwrapParen(call.Fun).(*syntax.SelectorExpr)
	if !ok || sel.Sel == nil {
		return zero, false
	}
	comptimeFn := ""
	isMeta := false
	needArray := false
	wrapUintptr := false
	wrapInt := false
	switch sel.Sel.Value {
	case "Name":
		comptimeFn = "TypeName"
		isMeta = true
	case "String":
		comptimeFn = "TypeString"
		isMeta = true
	case "PkgPath":
		comptimeFn = "PkgPath"
		isMeta = true
	case "Comparable":
		comptimeFn = "Comparable"
		isMeta = true
	case "NumField":
		comptimeFn = "NumField"
		isMeta = true
		wrapInt = true
	case "Size":
		if !rctx.layoutPosCalls[call] {
			return zero, false
		}
		comptimeFn = "SizeOf"
		wrapUintptr = true
	case "Align":
		if !rctx.layoutPosCalls[call] {
			return zero, false
		}
		comptimeFn = "AlignOf"
		wrapInt = true
	case "Len":
		if !rctx.layoutPosCalls[call] {
			return zero, false
		}
		comptimeFn = "Len"
		needArray = true
		wrapInt = true
	default:
		return zero, false
	}
	rcall, ok := unwrapParen(sel.X).(*syntax.CallExpr)
	if !ok || rcall.HasDots {
		return zero, false
	}
	pkg, targText, targType, typeOfArg, ok := s.extractStaticReflectTarget(f, rcall, pkgs, rctx)
	if !ok {
		return zero, false
	}
	if rctx.blockedMethodCalls[call] || rctx.goDeferCalls[call] {
		return nextReflectEvent{call: call, pkg: pkg}, true
	}
	if (wrapInt || wrapUintptr) && rctx.unsafeNumericCalls[call] {
		return nextReflectEvent{call: call, pkg: pkg}, true
	}
	if s.nameShadowedAt(f, call.Pos(), qual) {
		return nextReflectEvent{call: call, pkg: pkg}, true
	}
	if wrapUintptr && s.nameShadowedAt(f, call.Pos(), "uintptr") {
		return nextReflectEvent{call: call, pkg: pkg}, true
	}
	if wrapInt && s.nameShadowedAt(f, call.Pos(), "int") {
		return nextReflectEvent{call: call, pkg: pkg}, true
	}
	if isMeta && !types2.LogosComptimeMetaValid(comptimeFn, targType, rctx.unknownTypeCache) {
		return nextReflectEvent{call: call, pkg: pkg}, true
	}
	if needArray {
		if _, isArr := targType.Underlying().(*types2.Array); !isArr {
			return nextReflectEvent{call: call, pkg: pkg}, true
		}
	}
	start, okS := s.startOf(call)
	end, okE := s.endOf(call)
	if !okS || !okE {
		return zero, false
	}
	trailing, blocked := scanComments(s.src, start, end, end)
	if blocked {
		return nextReflectEvent{call: call, pkg: pkg}, true
	}
	rep := qual + "." + comptimeFn + "[" + targText + "]()"
	if wrapUintptr {
		rep = "uintptr(" + rep + ")"
	} else if wrapInt {
		rep = "int(" + rep + ")"
	}
	if rctx.exprStmtCalls[call] {
		rep = "_ = " + rep
	}
	return nextReflectEvent{
		call:      call,
		pkg:       pkg,
		typeOfArg: typeOfArg,
		start:     start,
		end:       end,
		trailing:  trailing,
		rep:       rep,
		eligible:  true,
	}, true
}

func (s *nextScan) extractStaticReflectTarget(f *syntax.File, rcall *syntax.CallExpr, pkgs map[*types2.PkgName]*syntax.ImportDecl, rctx *nextReflectContext) (*types2.PkgName, string, types2.Type, syntax.Expr, bool) {
	// Case 1: reflect.TypeFor[T]()
	if idx, ok := unwrapParen(rcall.Fun).(*syntax.IndexExpr); ok && len(rcall.ArgList) == 0 {
		sel, ok := unwrapParen(idx.X).(*syntax.SelectorExpr)
		if !ok || sel.Sel.Value != "TypeFor" {
			return nil, "", nil, nil, false
		}
		qn, ok := sel.X.(*syntax.Name)
		if !ok {
			return nil, "", nil, nil, false
		}
		pn, ok := s.info.Uses[qn].(*types2.PkgName)
		if !ok || pkgs[pn] == nil {
			return nil, "", nil, nil, false
		}
		targs := syntax.UnpackListExpr(idx.Index)
		if len(targs) != 1 {
			return nil, "", nil, nil, false
		}
		targType := s.info.TypeOf(targs[0])
		if targType == nil {
			return nil, "", nil, nil, false
		}
		ts, okS := s.startOf(targs[0])
		te, okE := s.endOf(targs[0])
		if !okS || !okE {
			return nil, "", nil, nil, false
		}
		return pn, strings.TrimSpace(string(s.src[ts:te])), targType, nil, true
	}
	// Case 2: reflect.TypeOf(pureConcreteExpr)
	sel, ok := unwrapParen(rcall.Fun).(*syntax.SelectorExpr)
	if !ok || sel.Sel.Value != "TypeOf" || len(rcall.ArgList) != 1 {
		return nil, "", nil, nil, false
	}
	qn, ok := sel.X.(*syntax.Name)
	if !ok {
		return nil, "", nil, nil, false
	}
	pn, ok := s.info.Uses[qn].(*types2.PkgName)
	if !ok || pkgs[pn] == nil {
		return nil, "", nil, nil, false
	}
	arg := unwrapParen(rcall.ArgList[0])
	if !nextIsPureExpr(s.info, arg) {
		return nil, "", nil, nil, false
	}
	// Package-level initializers derive initialization order from package-variable
	// references; dropping such a reference would reorder package initialization.
	if !rctx.inFuncCalls[rcall] && nextExprRefsPkgVar(s.info, arg) {
		return nil, "", nil, nil, false
	}
	argType := s.info.TypeOf(arg)
	if argType == nil || types2.IsInterface(argType) {
		return nil, "", nil, nil, false
	}
	if b, ok := argType.(*types2.Basic); ok && b.Info()&types2.IsUntyped != 0 {
		argType = types2.Default(argType)
	}
	spelled, ok := s.spellNextType(f, arg.Pos(), argType)
	if !ok {
		return nil, "", nil, nil, false
	}
	return pn, spelled, argType, arg, true
}

func nextExprRefsPkgVar(info *types2.Info, e syntax.Expr) bool {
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

func nextIsPureExpr(info *types2.Info, e syntax.Expr) bool {
	if info == nil || e == nil {
		return false
	}
	switch e := unwrapParen(e).(type) {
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
			return nextIsPureExpr(info, e.X)
		}
	case *syntax.CompositeLit:
		litType := info.TypeOf(e)
		if litType == nil {
			return false
		}
		under := litType.Underlying()
		if mp, isMap := under.(*types2.Map); isMap && len(e.ElemList) > 0 && nextTypeCanHoldInterface(mp.Key(), make(map[types2.Type]bool)) {
			return false
		}
		_, isStruct := under.(*types2.Struct)
		for _, el := range e.ElemList {
			if kv, ok := el.(*syntax.KeyValueExpr); ok {
				if !isStruct && !nextIsPureExpr(info, kv.Key) {
					return false
				}
				if !nextIsPureExpr(info, kv.Value) {
					return false
				}
				continue
			}
			if !nextIsPureExpr(info, el) {
				return false
			}
		}
		return true
	}
	return false
}

func nextTypeCanHoldInterface(t types2.Type, seen map[types2.Type]bool) bool {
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
		return u.Len() > 0 && nextTypeCanHoldInterface(u.Elem(), seen)
	case *types2.Struct:
		for i := range u.NumFields() {
			if nextTypeCanHoldInterface(u.Field(i).Type(), seen) {
				return true
			}
		}
	}
	return false
}

func (s *nextScan) spellNextType(f *syntax.File, pos syntax.Pos, t types2.Type) (string, bool) {
	switch u := types2.Unalias(t).(type) {
	case *types2.Basic:
		if u.Info()&types2.IsUntyped != 0 || u.Kind() == types2.Invalid || u.Kind() == types2.UnsafePointer {
			return "", false
		}
		name := types2.Typ[u.Kind()].Name()
		if s.nameShadowedAt(f, pos, name) {
			return "", false
		}
		return name, true
	case *types2.Pointer:
		elem, ok := s.spellNextType(f, pos, u.Elem())
		if !ok {
			return "", false
		}
		return "*" + elem, true
	case *types2.Slice:
		elem, ok := s.spellNextType(f, pos, u.Elem())
		if !ok {
			return "", false
		}
		return "[]" + elem, true
	case *types2.Array:
		elem, ok := s.spellNextType(f, pos, u.Elem())
		if !ok {
			return "", false
		}
		return fmt.Sprintf("[%d]%s", u.Len(), elem), true
	case *types2.Map:
		k, okK := s.spellNextType(f, pos, u.Key())
		v, okV := s.spellNextType(f, pos, u.Elem())
		if !okK || !okV {
			return "", false
		}
		return "map[" + k + "]" + v, true
	case *types2.TypeParam:
		name := u.Obj().Name()
		if scope := s.innermostScope(f, pos); scope != nil {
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
			if s.nameShadowedAt(f, pos, obj.Name()) {
				return "", false
			}
			return obj.Name(), true
		}
		if scope := s.innermostScope(f, pos); scope != nil {
			found := scope.LookupParent(obj.Name(), pos)
			if found == obj {
				return obj.Name(), true
			}
		}
		for _, decl := range f.DeclList {
			imp, ok := decl.(*syntax.ImportDecl)
			if !ok {
				continue
			}
			pn := s.info.PkgNameOf(imp)
			if pn != nil && pn.Imported() == obj.Pkg() && pn.Name() != "." && pn.Name() != "_" && !s.nameShadowedAt(f, pos, pn.Name()) {
				return pn.Name() + "." + obj.Name(), true
			}
		}
	}
	return "", false
}

func (s *nextScan) innermostScope(f *syntax.File, pos syntax.Pos) *types2.Scope {
	fileScope := s.info.Scopes[f]
	if fileScope == nil {
		return nil
	}
	return fileScope.Innermost(pos)
}

func (s *nextScan) nameShadowedAt(f *syntax.File, pos syntax.Pos, name string) bool {
	scope := s.innermostScope(f, pos)
	if scope == nil {
		return false
	}
	obj := scope.LookupParent(name, pos)
	if obj == nil {
		return false
	}
	if obj.Parent() == types2.Universe {
		return false
	}
	if pn, ok := obj.(*types2.PkgName); ok && pn.Imported() != nil && pn.Imported().Path() == "comptime" {
		return false
	}
	return true
}
