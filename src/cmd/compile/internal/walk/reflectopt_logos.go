// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package walk

import (
	"go/constant"
	"math"
	"reflect"
	"slices"
	"strings"

	"cmd/compile/internal/base"
	"cmd/compile/internal/ir"
	"cmd/compile/internal/reflectdata"
	"cmd/compile/internal/typecheck"
	"cmd/compile/internal/types"
	"cmd/internal/obj"
	"cmd/internal/src"
)

func logosReflectOptActive() bool {
	return base.Debug.LogosReflectOpt > 0
}

// LogosOptimizeReflectPackage folds statically resolvable reflect queries
// across every function in pkg before inlining, devirtualization, and escape
// analysis so unused reflect.TypeFor/abi.TypeFor generic instantiations and
// interface conversions disappear before escape analysis and deadcode.
func LogosOptimizeReflectPackage(pkg *ir.Package) {
	if !logosReflectOptActive() || pkg == nil {
		return
	}
	if logosSkipReflectOptPkg() {
		return
	}
	prev := ir.CurFunc
	defer func() { ir.CurFunc = prev }()
	for _, fn := range pkg.Funcs {
		ir.CurFunc = fn
		logosOptimizeReflect(fn)
	}
}

func logosSkipReflectOptPkg() bool {
	if base.Ctxt == nil {
		return true
	}
	switch base.Ctxt.Pkgpath {
	case "reflect", "runtime", "internal/reflectlite", "internal/abi":
		return true
	}
	return false
}

type logosReflectEffect struct {
	stmt ir.Node
	expr ir.Node
}

type logosLocalKind uint8

const (
	logosLocalType logosLocalKind = iota
	logosLocalValue
	logosLocalStructField
	logosLocalStructTag
)

type logosAddrLval struct {
	base *ir.Name
	path []*types.Sym
}

func (a *logosAddrLval) expr(pos src.XPos) ir.Node {
	var cur ir.Node = a.base
	for _, sym := range a.path {
		cur = typecheck.Expr(ir.NewSelectorExpr(pos, ir.ODOT, cur, sym))
	}
	return cur
}

func (a *logosAddrLval) extend(syms ...*types.Sym) *logosAddrLval {
	next := make([]*types.Sym, 0, len(a.path)+len(syms))
	next = append(next, a.path...)
	next = append(next, syms...)
	return &logosAddrLval{base: a.base, path: next}
}

type logosResolvedStructField struct {
	field *types.Field
	index []int
}

type logosStaticReflectLocal struct {
	def       *ir.AssignStmt
	defList   *ir.AssignListStmt
	kind      logosLocalKind
	typ       *types.Type
	addr      *logosAddrLval
	fieldInfo *logosResolvedStructField
	tagStr    string
	effects   []logosReflectEffect
}

type logosReflectOptPass struct {
	fn         *ir.Func
	locals     map[*ir.Name]*logosStaticReflectLocal
	localOrder []*ir.Name
	editStmt   func(ir.Node) ir.Node
	folded     bool
}

func logosOptimizeReflect(fn *ir.Func) {
	if !logosReflectOptActive() || fn == nil || len(fn.Body) == 0 || logosSkipReflectOptPkg() {
		return
	}
	locals, localOrder := logosCollectStaticReflectLocals(fn)
	pass := &logosReflectOptPass{
		fn:         fn,
		locals:     locals,
		localOrder: localOrder,
	}

	var (
		editStmt                func(ir.Node) ir.Node
		editStmts               func(ir.Nodes)
		editExpr                func(ir.Node) ir.Node
		editExprs               func(ir.Nodes)
		editNonInitExprChildren func(ir.Node)
	)
	editStmts = func(list ir.Nodes) {
		for i := range list {
			list[i] = editStmt(list[i])
		}
	}
	editExprs = func(list ir.Nodes) {
		for i := range list {
			list[i] = editExpr(list[i])
		}
	}
	editNonInitExprChildren = func(n ir.Node) {
		init := n.Init()
		initIdx := 0
		ir.EditChildren(n, func(c ir.Node) ir.Node {
			for initIdx < len(init) && init[initIdx] == nil {
				initIdx++
			}
			if initIdx < len(init) && c == init[initIdx] {
				initIdx++
				return c
			}
			return editExpr(c)
		})
	}
	editCallArgsKeepCall := func(call *ir.CallExpr) {
		if call == nil {
			return
		}
		editStmts(call.Init())
		call.Fun = editExpr(call.Fun)
		editExprs(call.Args)
	}

	editStmt = func(n ir.Node) ir.Node {
		if n == nil {
			return nil
		}
		if as, ok := n.(*ir.AssignStmt); ok && as.Op() == ir.OAS {
			if nm, ok := as.X.(*ir.Name); ok && pass.locals[nm] != nil && pass.locals[nm].def == as {
				// Keep candidate local RHS intact until all uses are
				// folded; unused definitions are stripped below.
				editStmts(as.Init())
				return n
			}
		}
		if as2, ok := n.(*ir.AssignListStmt); ok && len(as2.Lhs) == 2 {
			if nm, ok := as2.Lhs[0].(*ir.Name); ok && pass.locals[nm] != nil && pass.locals[nm].defList == as2 {
				editStmts(as2.Init())
				if !as2.Def {
					if _, isName := as2.Lhs[1].(*ir.Name); !isName && !ir.IsBlank(as2.Lhs[1]) {
						as2.Lhs[1] = editExpr(as2.Lhs[1])
					}
				}
				if len(as2.Rhs) == 2 {
					as2.Rhs[1] = editExpr(as2.Rhs[1])
				}
				return n
			}
		}
		switch s := n.(type) {
		case *ir.AssignListStmt:
			editStmts(s.Init())
			if repl := pass.tryFoldAssignList2(s, editExpr); repl != nil {
				pass.folded = true
				return repl
			}
			editNonInitExprChildren(s)
			return s
		case *ir.CallExpr:
			if setStmt := pass.tryFoldReflectValueSetStmt(s, editExpr); setStmt != nil {
				pass.folded = true
				return setStmt
			}
			// Fold inside expression context, then wrap non-call replacements in a
			// blank assignment so walk/order never sees a bare expression/literal
			// in statement position.
			repl := editExpr(s)
			if repl == s {
				return s
			}
			if _, isCall := repl.(*ir.CallExpr); isCall {
				return repl
			}
			return typecheck.Stmt(ir.NewAssignStmt(s.Pos(), ir.BlankNode, repl))
		case *ir.GoDeferStmt:
			editStmts(s.Init())
			if call, ok := s.Call.(*ir.CallExpr); ok {
				editCallArgsKeepCall(call)
			}
			return s
		case *ir.TailCallStmt:
			editStmts(s.Init())
			editCallArgsKeepCall(s.Call)
			return s
		case *ir.BlockStmt:
			editStmts(s.Init())
			editStmts(s.List)
			return s
		case *ir.IfStmt:
			editStmts(s.Init())
			s.Cond = editExpr(s.Cond)
			editStmts(s.Body)
			editStmts(s.Else)
			return s
		case *ir.ForStmt:
			editStmts(s.Init())
			s.Cond = editExpr(s.Cond)
			s.Post = editStmt(s.Post)
			editStmts(s.Body)
			return s
		case *ir.RangeStmt:
			editStmts(s.Init())
			s.X = editExpr(s.X)
			s.Key = editExpr(s.Key)
			s.Value = editExpr(s.Value)
			editStmts(s.Body)
			return s
		case *ir.SwitchStmt:
			editStmts(s.Init())
			if ts, ok := s.Tag.(*ir.TypeSwitchGuard); ok {
				editStmts(ts.Init())
				ts.X = editExpr(ts.X)
			} else if s.Tag != nil {
				s.Tag = editExpr(s.Tag)
			}
			for _, c := range s.Cases {
				editStmts(c.Init())
				editExprs(c.List)
				editStmts(c.Body)
			}
			editStmts(s.Compiled)
			return s
		case *ir.SelectStmt:
			editStmts(s.Init())
			for _, c := range s.Cases {
				editStmts(c.Init())
				c.Comm = editStmt(c.Comm)
				editStmts(c.Body)
			}
			editStmts(s.Compiled)
			return s
		case *ir.CaseClause:
			editStmts(s.Init())
			editExprs(s.List)
			editStmts(s.Body)
			return s
		case *ir.CommClause:
			editStmts(s.Init())
			s.Comm = editStmt(s.Comm)
			editStmts(s.Body)
			return s
		default:
			editStmts(n.Init())
			editNonInitExprChildren(n)
			return n
		}
	}

	pass.editStmt = func(n ir.Node) ir.Node { return editStmt(n) }

	editExpr = func(n ir.Node) ir.Node {
		if n == nil {
			return nil
		}
		editStmts(n.Init())
		if repl := pass.tryFold(n, editExpr); repl != nil {
			pass.folded = true
			return repl
		}
		if inl, ok := n.(*ir.InlinedCallExpr); ok {
			editStmts(inl.Body)
			editExprs(inl.ReturnVars)
			return inl
		}
		editNonInitExprChildren(n)
		if repl := pass.tryFold(n, nil); repl != nil {
			pass.folded = true
			return repl
		}
		return n
	}

	editStmts(fn.Body)
	if !pass.folded || len(pass.locals) == 0 {
		return
	}

	reads := make(map[*ir.Name]int, len(pass.locals))
	defYDeps := make(map[*ir.Name][]*ir.Name, len(pass.locals))
	var countReads func(ir.Node, *ir.Name)
	countReads = func(n ir.Node, owner *ir.Name) {
		if n == nil {
			return
		}
		if _, isDecl := n.(*ir.Decl); isDecl {
			return
		}
		if as, ok := n.(*ir.AssignStmt); ok && as.Op() == ir.OAS {
			if nm, ok := as.X.(*ir.Name); ok && pass.locals[nm] != nil && pass.locals[nm].def == as {
				for _, st := range as.Init() {
					countReads(st, owner)
				}
				countReads(as.Y, nm)
				return
			}
		}
		if as2, ok := n.(*ir.AssignListStmt); ok && len(as2.Lhs) == 2 && (len(as2.Rhs) == 1 || len(as2.Rhs) == 2) {
			if nm, ok := as2.Lhs[0].(*ir.Name); ok && pass.locals[nm] != nil && pass.locals[nm].defList == as2 {
				for _, st := range as2.Init() {
					countReads(st, owner)
				}
				if _, isName := as2.Lhs[1].(*ir.Name); !isName && !ir.IsBlank(as2.Lhs[1]) {
					countReads(as2.Lhs[1], owner)
				}
				countReads(as2.Rhs[0], nm)
				if len(as2.Rhs) == 2 {
					countReads(as2.Rhs[1], owner)
				}
				return
			}
		}
		if nm, ok := n.(*ir.Name); ok && pass.locals[nm] != nil {
			reads[nm]++
			if owner != nil {
				defYDeps[owner] = append(defYDeps[owner], nm)
			}
		}
		ir.DoChildren(n, func(c ir.Node) bool {
			countReads(c, owner)
			return false
		})
	}
	for _, st := range fn.Body {
		countReads(st, nil)
	}

	eliminated := make(map[*ir.Name]bool, len(pass.locals))
	queue := make([]*ir.Name, 0, len(pass.locals))
	for _, nm := range pass.localOrder {
		if info := pass.locals[nm]; info != nil && (info.def != nil || info.defList != nil) && reads[nm] == 0 {
			queue = append(queue, nm)
		}
	}
	for head := 0; head < len(queue); head++ {
		nm := queue[head]
		info := pass.locals[nm]
		if eliminated[nm] || reads[nm] != 0 || info == nil || (info.def == nil && info.defList == nil) {
			continue
		}
		eliminated[nm] = true
		deps := defYDeps[nm]
		defYDeps[nm] = nil
		for _, dep := range deps {
			reads[dep]--
		}
		if info.def != nil {
			pos := info.def.Pos()
			prevInitLen := len(info.def.Init())
			if info.def.Y != nil {
				ir.TakeInit(info.def.Y)
			}
			logosEmitEffects(info.def.PtrInit(), pos, info.effects, editStmt, editExpr)
			for _, st := range info.def.Init()[prevInitLen:] {
				countReads(st, nil)
			}
			info.def.Y = typecheck.Expr(ir.NewZero(pos, nm.Type()))
		} else if info.defList != nil {
			as2 := info.defList
			pos := as2.Pos()
			prevInitLen := len(as2.Init())
			if len(as2.Rhs) >= 1 && as2.Rhs[0] != nil {
				ir.TakeInit(as2.Rhs[0])
			}
			logosEmitEffects(as2.PtrInit(), pos, info.effects, editStmt, editExpr)
			for _, st := range as2.Init()[prevInitLen:] {
				countReads(st, nil)
			}
			if len(as2.Rhs) == 2 {
				as2.Rhs[0] = typecheck.Expr(ir.NewZero(pos, nm.Type()))
			} else {
				boolTyp := types.Types[types.TBOOL]
				if as2.Lhs[1] != nil && !ir.IsBlank(as2.Lhs[1]) && as2.Lhs[1].Type() != nil {
					boolTyp = as2.Lhs[1].Type()
				}
				as2.SetOp(ir.OAS2)
				as2.Rhs = []ir.Node{
					typecheck.Expr(ir.NewZero(pos, nm.Type())),
					logosTypedConst(pos, boolTyp, constant.MakeBool(true)),
				}
			}
		}
		for _, dep := range deps {
			if !eliminated[dep] && reads[dep] == 0 {
				if dinfo := pass.locals[dep]; dinfo != nil && (dinfo.def != nil || dinfo.defList != nil) {
					queue = append(queue, dep)
				}
			}
		}
	}
	for _, nm := range pass.localOrder {
		if !eliminated[nm] {
			if info := pass.locals[nm]; info != nil {
				if info.def != nil {
					info.def.Y = editExpr(info.def.Y)
				} else if info.defList != nil && len(info.defList.Rhs) >= 1 {
					info.defList.Rhs[0] = editExpr(info.defList.Rhs[0])
				}
			}
		}
	}
}

func logosCollectStaticReflectLocals(fn *ir.Func) (map[*ir.Name]*logosStaticReflectLocal, []*ir.Name) {
	hasGoto := false
	assignCount := make(map[*ir.Name]int)
	defs := make(map[*ir.Name]*ir.AssignStmt)
	defLists := make(map[*ir.Name]*ir.AssignListStmt)
	var defOrder []*ir.Name
	noteTarget := func(x ir.Node) {
		for x != nil {
			switch u := x.(type) {
			case *ir.Name:
				assignCount[u]++
				return
			case *ir.SelectorExpr:
				x = u.X
			case *ir.IndexExpr:
				x = u.X
			case *ir.ParenExpr:
				x = u.X
			default:
				return
			}
		}
	}
	isTrackableLocal := func(nm *ir.Name) bool {
		return nm != nil && nm.Class == ir.PAUTO && nm.Curfn == fn && !nm.Addrtaken() && !nm.IsClosureVar() && !nm.Byval()
	}
	ir.Visit(fn, func(n ir.Node) {
		switch s := n.(type) {
		case *ir.BranchStmt:
			if s.Op() == ir.OGOTO && (s.Label == nil || !strings.HasPrefix(s.Label.Name, ".")) {
				hasGoto = true
			}
		case *ir.AssignStmt:
			noteTarget(s.X)
			if s.Op() == ir.OAS {
				if nm, ok := s.X.(*ir.Name); ok && isTrackableLocal(nm) && (s.Def || ir.IsAutoTmp(nm)) {
					if _, exists := defs[nm]; !exists && defLists[nm] == nil {
						defOrder = append(defOrder, nm)
					}
					defs[nm] = s
				}
			}
		case *ir.AssignListStmt:
			for _, l := range s.Lhs {
				noteTarget(l)
			}
			if (s.Op() == ir.OAS2FUNC && len(s.Lhs) == 2 && len(s.Rhs) == 1) ||
				(s.Op() == ir.OAS2 && len(s.Lhs) == 2 && len(s.Rhs) == 2) {
				if nm, ok := s.Lhs[0].(*ir.Name); ok && isTrackableLocal(nm) && (s.Def || ir.IsAutoTmp(nm)) && isReflectType(nm.Type(), "StructField") {
					if _, exists := defLists[nm]; !exists && defs[nm] == nil {
						defOrder = append(defOrder, nm)
					}
					defLists[nm] = s
				}
			}
		case *ir.AssignOpStmt:
			noteTarget(s.X)
		case *ir.RangeStmt:
			noteTarget(s.Key)
			noteTarget(s.Value)
		case *ir.ClosureExpr:
			for _, cv := range s.Func.ClosureVars {
				assignCount[cv.Canonical()] += 2
			}
		}
	})
	if hasGoto || len(defOrder) == 0 {
		return nil, nil
	}

	defRHS := func(nm *ir.Name) ir.Node {
		if assignCount[nm] != 1 {
			return nil
		}
		if d := defs[nm]; d != nil {
			return d.Y
		}
		if dl := defLists[nm]; dl != nil && (len(dl.Rhs) == 1 || len(dl.Rhs) == 2) {
			return dl.Rhs[0]
		}
		return nil
	}

	// Sort candidate definitions in dependency post-order iteratively so linear
	// chains (t0 -> t1 -> ... -> tn) resolve in one O(N) pass without deep
	// recursion or quadratic map rescans.
	type dfsFrame struct {
		nm   *ir.Name
		deps []*ir.Name
		idx  int
	}
	state := make(map[*ir.Name]uint8, len(defOrder))
	topo := make([]*ir.Name, 0, len(defOrder))
	var stack []dfsFrame
	for _, root := range defOrder {
		if state[root] != 0 {
			continue
		}
		rhs := defRHS(root)
		if rhs == nil {
			state[root] = 2
			continue
		}
		state[root] = 1
		var rootDeps []*ir.Name
		ir.Visit(rhs, func(n ir.Node) {
			if dep, ok := n.(*ir.Name); ok && (defs[dep] != nil || defLists[dep] != nil) && state[dep] == 0 {
				rootDeps = append(rootDeps, dep)
			}
		})
		stack = append(stack, dfsFrame{nm: root, deps: rootDeps})
		for len(stack) > 0 {
			top := &stack[len(stack)-1]
			if top.idx < len(top.deps) {
				dep := top.deps[top.idx]
				top.idx++
				if state[dep] != 0 {
					continue
				}
				drhs := defRHS(dep)
				if drhs == nil {
					state[dep] = 2
					continue
				}
				state[dep] = 1
				var ddeps []*ir.Name
				ir.Visit(drhs, func(n ir.Node) {
					if nextDep, ok := n.(*ir.Name); ok && (defs[nextDep] != nil || defLists[nextDep] != nil) && state[nextDep] == 0 {
						ddeps = append(ddeps, nextDep)
					}
				})
				stack = append(stack, dfsFrame{nm: dep, deps: ddeps})
				continue
			}
			state[top.nm] = 2
			topo = append(topo, top.nm)
			stack = stack[:len(stack)-1]
		}
	}

	var out map[*ir.Name]*logosStaticReflectLocal
	var keptOrder []*ir.Name
	record := func(nm *ir.Name, loc *logosStaticReflectLocal) {
		if out == nil {
			out = make(map[*ir.Name]*logosStaticReflectLocal)
		}
		out[nm] = loc
		keptOrder = append(keptOrder, nm)
	}
	for _, nm := range topo {
		if dl := defLists[nm]; dl != nil && assignCount[nm] == 1 {
			if dl.Op() == ir.OAS2FUNC && len(dl.Rhs) == 1 {
				if sf, found, effects, ok := logosResolveFieldByNameCall(dl.Rhs[0], out, 0); ok && found && sf != nil {
					record(nm, &logosStaticReflectLocal{
						defList:   dl,
						kind:      logosLocalStructField,
						fieldInfo: sf,
						effects:   effects,
					})
				}
			} else if dl.Op() == ir.OAS2 && len(dl.Rhs) == 2 {
				if sf, effects, ok := logosResolveStructFieldExpr(dl.Rhs[0], out); ok && sf != nil {
					record(nm, &logosStaticReflectLocal{
						defList:   dl,
						kind:      logosLocalStructField,
						fieldInfo: sf,
						effects:   effects,
					})
				}
			}
			continue
		}
		def := defs[nm]
		if def == nil || assignCount[nm] != 1 || def.Y == nil {
			continue
		}
		if t, effects, ok := logosResolveReflectTypeExpr(def.Y, out); ok {
			record(nm, &logosStaticReflectLocal{def: def, kind: logosLocalType, typ: t, effects: effects})
			continue
		}
		if sf, effects, ok := logosResolveStructFieldExpr(def.Y, out); ok {
			record(nm, &logosStaticReflectLocal{def: def, kind: logosLocalStructField, fieldInfo: sf, effects: effects})
			continue
		}
		if isReflectType(nm.Type(), "StructTag") {
			if tagStr, effects, ok := logosResolveStructTag(def.Y, out); ok {
				record(nm, &logosStaticReflectLocal{def: def, kind: logosLocalStructTag, tagStr: tagStr, effects: effects})
				continue
			}
		}
		if t, addr, effects, ok := logosResolveAddressableValueExpr(def.Y, out, 0); ok {
			record(nm, &logosStaticReflectLocal{def: def, kind: logosLocalValue, typ: t, addr: addr, effects: effects})
			continue
		}
		if t, inner, ok := logosResolveConcreteValueOf(def.Y); ok {
			record(nm, &logosStaticReflectLocal{def: def, kind: logosLocalValue, typ: t, effects: []logosReflectEffect{{expr: inner}}})
		}
	}
	return out, keptOrder
}

func (p *logosReflectOptPass) tryFoldAssignList2(s *ir.AssignListStmt, editChild func(ir.Node) ir.Node) ir.Node {
	if s.Op() != ir.OAS2FUNC || len(s.Lhs) != 2 || len(s.Rhs) != 1 {
		return nil
	}
	var rhsEff []logosReflectEffect
	call, ok := logosPeelConvNopEffects(s.Rhs[0], &rhsEff).(*ir.CallExpr)
	if !ok {
		return nil
	}
	pos := s.Pos()
	editLhs := func() {
		for i := range s.Lhs {
			if s.Def {
				if _, isName := s.Lhs[i].(*ir.Name); isName {
					continue
				}
			}
			if !ir.IsBlank(s.Lhs[i]) && editChild != nil {
				s.Lhs[i] = editChild(s.Lhs[i])
			}
		}
	}

	// Pattern 1: val, ok := tag.Lookup(constKey)
	if recv, mname, args, ok := logosReflectMethodCall(call, "StructTag"); ok && mname == "Lookup" && len(args) == 1 {
		if key, keyInit, ok := logosConstStringWithInit(args[0]); ok {
			if tagStr, recvEffects, ok := logosResolveStructTag(recv, p.locals); ok {
				editLhs()
				logosEmitEffects(s.PtrInit(), pos, rhsEff, p.editStmt, editChild)
				for _, st := range call.Init() {
					s.PtrInit().Append(p.editStmt(st))
				}
				logosEmitEffects(s.PtrInit(), pos, recvEffects, p.editStmt, editChild)
				var keyEffects []logosReflectEffect
				logosAppendStmtsEffects(&keyEffects, keyInit)
				logosEmitEffects(s.PtrInit(), pos, keyEffects, p.editStmt, editChild)
				got, found := reflect.StructTag(tagStr).Lookup(key)
				strTyp := types.Types[types.TSTRING]
				if s.Lhs[0] != nil && !ir.IsBlank(s.Lhs[0]) && s.Lhs[0].Type() != nil {
					strTyp = s.Lhs[0].Type()
				}
				boolTyp := types.Types[types.TBOOL]
				if s.Lhs[1] != nil && !ir.IsBlank(s.Lhs[1]) && s.Lhs[1].Type() != nil {
					boolTyp = s.Lhs[1].Type()
				}
				s.SetOp(ir.OAS2)
				s.Rhs = []ir.Node{
					logosTypedConst(pos, strTyp, constant.MakeString(got)),
					logosTypedConst(pos, boolTyp, constant.MakeBool(found)),
				}
				return s
			}
		}
	}

	// Pattern 2: _, ok := t.FieldByName(constName) or f, ok := t.FieldByName(missingConstName)
	if _, found, effects, ok := logosResolveFieldByNameCall(s.Rhs[0], p.locals, 0); ok && (!found || ir.IsBlank(s.Lhs[0])) {
		sfTyp := logosCallTupleResultType(call, 0)
		if sfTyp == nil && s.Lhs[0] != nil && !ir.IsBlank(s.Lhs[0]) {
			sfTyp = s.Lhs[0].Type()
		}
		if sfTyp == nil {
			return nil
		}
		boolTyp := types.Types[types.TBOOL]
		if s.Lhs[1] != nil && !ir.IsBlank(s.Lhs[1]) && s.Lhs[1].Type() != nil {
			boolTyp = s.Lhs[1].Type()
		}
		editLhs()
		logosEmitEffects(s.PtrInit(), pos, effects, p.editStmt, editChild)
		s.SetOp(ir.OAS2)
		s.Rhs = []ir.Node{
			typecheck.Expr(ir.NewZero(pos, sfTyp)),
			logosTypedConst(pos, boolTyp, constant.MakeBool(found)),
		}
		return s
	}

	return nil
}

func logosCallTupleResultType(call *ir.CallExpr, idx int) *types.Type {
	if call == nil || call.Type() == nil || !call.Type().IsResults() {
		return nil
	}
	if idx < 0 || idx >= call.Type().NumFields() {
		return nil
	}
	return call.Type().Field(idx).Type
}

func (p *logosReflectOptPass) tryFoldReflectValueSetStmt(call *ir.CallExpr, editChild func(ir.Node) ir.Node) ir.Node {
	recv, mname, args, ok := logosReflectMethodCall(call, "Value")
	if !ok {
		return nil
	}
	switch mname {
	case "SetBool", "SetInt", "SetUint", "SetFloat", "SetComplex", "SetString", "SetZero", "Set":
	default:
		return nil
	}
	lvalTyp, addr, recvEffects, ok := logosResolveAddressableValueExpr(recv, p.locals, 0)
	if !ok || addr == nil || lvalTyp == nil || lvalTyp.IsInterface() || lvalTyp.HasShape() {
		return nil
	}
	pos := call.Pos()
	var rhs ir.Node
	switch mname {
	case "SetZero":
		if len(args) != 0 {
			return nil
		}
		rhs = typecheck.Expr(ir.NewZero(pos, lvalTyp))
	case "SetBool":
		if len(args) != 1 || !lvalTyp.IsBoolean() {
			return nil
		}
		arg := args[0]
		if editChild != nil {
			arg = editChild(arg)
		}
		rhs = arg
		if !types.Identical(rhs.Type(), lvalTyp) {
			rhs = typecheck.Expr(ir.NewConvExpr(pos, ir.OCONVNOP, lvalTyp, rhs))
		}
	case "SetInt":
		if len(args) != 1 || !lvalTyp.IsInteger() || !lvalTyp.IsSigned() {
			return nil
		}
		arg := args[0]
		if editChild != nil {
			arg = editChild(arg)
		}
		rhs = arg
		if !types.Identical(rhs.Type(), lvalTyp) {
			rhs = typecheck.Expr(ir.NewConvExpr(pos, ir.OCONV, lvalTyp, rhs))
		}
	case "SetUint":
		if len(args) != 1 || !lvalTyp.IsInteger() || lvalTyp.IsSigned() {
			return nil
		}
		arg := args[0]
		if editChild != nil {
			arg = editChild(arg)
		}
		rhs = arg
		if !types.Identical(rhs.Type(), lvalTyp) {
			rhs = typecheck.Expr(ir.NewConvExpr(pos, ir.OCONV, lvalTyp, rhs))
		}
	case "SetFloat":
		if len(args) != 1 || !lvalTyp.IsFloat() {
			return nil
		}
		arg := args[0]
		if editChild != nil {
			arg = editChild(arg)
		}
		rhs = arg
		if !types.Identical(rhs.Type(), lvalTyp) {
			rhs = typecheck.Expr(ir.NewConvExpr(pos, ir.OCONV, lvalTyp, rhs))
		}
	case "SetComplex":
		if len(args) != 1 || !lvalTyp.IsComplex() {
			return nil
		}
		arg := args[0]
		if editChild != nil {
			arg = editChild(arg)
		}
		rhs = arg
		if !types.Identical(rhs.Type(), lvalTyp) {
			rhs = typecheck.Expr(ir.NewConvExpr(pos, ir.OCONV, lvalTyp, rhs))
		}
	case "SetString":
		if len(args) != 1 || !lvalTyp.IsString() {
			return nil
		}
		arg := args[0]
		if editChild != nil {
			arg = editChild(arg)
		}
		rhs = arg
		if !types.Identical(rhs.Type(), lvalTyp) {
			rhs = typecheck.Expr(ir.NewConvExpr(pos, ir.OCONVNOP, lvalTyp, rhs))
		}
	case "Set":
		if len(args) != 1 {
			return nil
		}
		rt, rInner, rok := logosResolveConcreteValueWithLocals(args[0], p.locals, pos)
		if !rok || rt == nil || !types.Identical(logosFormalType(rt), logosFormalType(lvalTyp)) {
			return nil
		}
		if editChild != nil {
			rInner = editChild(rInner)
		}
		rhs = rInner
		if !types.Identical(rhs.Type(), lvalTyp) {
			rhs = typecheck.Expr(ir.NewConvExpr(pos, ir.OCONVNOP, lvalTyp, rhs))
		}
	}
	if rhs == nil {
		return nil
	}
	as := ir.NewAssignStmt(pos, addr.expr(pos), rhs)
	for _, st := range call.Init() {
		as.PtrInit().Append(p.editStmt(st))
	}
	logosEmitEffects(as.PtrInit(), pos, recvEffects, p.editStmt, editChild)
	return typecheck.Stmt(as)
}

func (p *logosReflectOptPass) tryFold(n ir.Node, editChild func(ir.Node) ir.Node) ir.Node {
	switch n := n.(type) {
	case *ir.TypeAssertExpr:
		if n.Op() == ir.ODOTTYPE {
			return p.tryFoldTypeAssert(n, editChild)
		}
	case *ir.BinaryExpr:
		if n.Op() == ir.OEQ || n.Op() == ir.ONE {
			return p.tryFoldTypeEq(n, editChild)
		}
	case *ir.SelectorExpr:
		if n.Op() == ir.ODOT {
			return p.tryFoldStructFieldSel(n, editChild)
		}
	case *ir.UnaryExpr:
		if n.Op() == ir.OLEN {
			return p.tryFoldStructFieldIndexLen(n, editChild)
		}
	case *ir.IndexExpr:
		if n.Op() == ir.OINDEX {
			return p.tryFoldStructFieldIndexAt(n, editChild)
		}
	case *ir.CallExpr:
		return p.tryFoldCall(n, editChild)
	}
	return nil
}

func (p *logosReflectOptPass) tryFoldStructFieldIndexLen(u *ir.UnaryExpr, editChild func(ir.Node) ir.Node) ir.Node {
	sel, ok := logosPeelConvNop(u.X).(*ir.SelectorExpr)
	if !ok || sel.Op() != ir.ODOT || sel.Sel == nil || sel.Sel.Name != "Index" {
		return nil
	}
	sf, effects, ok := logosResolveStructFieldExpr(sel.X, p.locals)
	if !ok || sf == nil {
		return nil
	}
	pos := u.Pos()
	var init ir.Nodes
	init.Append(u.Init()...)
	init.Append(sel.Init()...)
	logosEmitEffects(&init, pos, effects, p.editStmt, editChild)
	return ir.InitExpr(init, logosTypedConst(pos, u.Type(), constant.MakeInt64(int64(len(sf.index)))))
}

func (p *logosReflectOptPass) tryFoldStructFieldIndexAt(ix *ir.IndexExpr, editChild func(ir.Node) ir.Node) ir.Node {
	sel, ok := logosPeelConvNop(ix.X).(*ir.SelectorExpr)
	if !ok || sel.Op() != ir.ODOT || sel.Sel == nil || sel.Sel.Name != "Index" {
		return nil
	}
	k, kInit, ok := logosConstIntWithInit(ix.Index)
	if !ok || k < 0 {
		return nil
	}
	sf, effects, ok := logosResolveStructFieldExpr(sel.X, p.locals)
	if !ok || sf == nil || k >= int64(len(sf.index)) {
		return nil
	}
	pos := ix.Pos()
	var init ir.Nodes
	init.Append(ix.Init()...)
	init.Append(sel.Init()...)
	logosEmitEffects(&init, pos, effects, p.editStmt, editChild)
	var kEff []logosReflectEffect
	logosAppendStmtsEffects(&kEff, kInit)
	logosEmitEffects(&init, pos, kEff, p.editStmt, editChild)
	return ir.InitExpr(init, logosTypedConst(pos, ix.Type(), constant.MakeInt64(int64(sf.index[k]))))
}

func (p *logosReflectOptPass) tryFoldTypeAssert(ta *ir.TypeAssertExpr, editChild func(ir.Node) ir.Node) ir.Node {
	target := ta.Type()
	if target == nil || target.IsInterface() || target.HasShape() {
		return nil
	}
	var taXEff []logosReflectEffect
	icall, ok := logosPeelConvNopEffects(ta.X, &taXEff).(*ir.CallExpr)
	if !ok {
		return nil
	}
	recv, mname, args, ok := logosReflectMethodCall(icall, "Value")
	if !ok || mname != "Interface" || len(args) != 0 {
		return nil
	}
	pos := ta.Pos()
	var init ir.Nodes
	init.Append(ta.Init()...)
	logosEmitEffects(&init, pos, taXEff, p.editStmt, editChild)
	init.Append(icall.Init()...)

	// Pattern 1: reflect.New(tExpr).Interface().(*T) -> new(T)
	// Require exact pointer type identity (unnamed *T, not a defined pointer
	// type `type P *T`, which must panic at runtime).
	if target.IsPtr() && !target.Elem().NotInHeap() {
		var recvEff []logosReflectEffect
		if rcall, ok := logosPeelConvNopEffects(recv, &recvEff).(*ir.CallExpr); ok && logosIsReflectPkgFunc(rcall, "New") && len(rcall.Args) == 1 {
			if t, effects, ok := logosResolveReflectTypeExpr(rcall.Args[0], p.locals); ok && types.Identical(types.NewPtr(logosFormalType(t)), logosFormalType(target)) {
				logosEmitEffects(&init, pos, recvEff, p.editStmt, editChild)
				init.Append(rcall.Init()...)
				logosEmitEffects(&init, pos, effects, p.editStmt, editChild)
				nw := typecheck.Expr(ir.NewUnaryExpr(pos, ir.ONEW, ir.TypeNode(target.Elem())))
				return ir.InitExpr(init, nw)
			}
		}
		// Pattern 1b: addressable v.Addr().Interface().(*T) -> &lval
		if rcall, ok := logosPeelConvNopEffects(recv, &recvEff).(*ir.CallExpr); ok {
			if arecv, amname, aargs, ok := logosReflectMethodCall(rcall, "Value"); ok && amname == "Addr" && len(aargs) == 0 {
				if lvalTyp, addr, aeff, ok := logosResolveAddressableValueExpr(arecv, p.locals, 0); ok && addr != nil && types.Identical(types.NewPtr(logosFormalType(lvalTyp)), logosFormalType(target)) {
					logosEmitEffects(&init, pos, recvEff, p.editStmt, editChild)
					init.Append(rcall.Init()...)
					logosEmitEffects(&init, pos, aeff, p.editStmt, editChild)
					ptrExpr := typecheck.Expr(ir.NewAddrExpr(pos, addr.expr(pos)))
					if !types.Identical(ptrExpr.Type(), target) {
						ptrExpr = typecheck.Expr(ir.NewConvExpr(pos, ir.OCONVNOP, target, ptrExpr))
					}
					return ir.InitExpr(init, ptrExpr)
				}
			}
		}
	}

	// Pattern 2: reflect.Zero(tExpr).Interface().(T) -> zero value of T
	{
		var recvEff []logosReflectEffect
		if rcall, ok := logosPeelConvNopEffects(recv, &recvEff).(*ir.CallExpr); ok && logosIsReflectPkgFunc(rcall, "Zero") && len(rcall.Args) == 1 {
			if t, effects, ok := logosResolveReflectTypeExpr(rcall.Args[0], p.locals); ok && types.Identical(logosFormalType(t), logosFormalType(target)) {
				logosEmitEffects(&init, pos, recvEff, p.editStmt, editChild)
				init.Append(rcall.Init()...)
				logosEmitEffects(&init, pos, effects, p.editStmt, editChild)
				z := typecheck.Expr(ir.NewZero(pos, target))
				return ir.InitExpr(init, z)
			}
		}
	}

	// Pattern 3: reflect.ValueOf(x).Interface().(T) or addressable v.Interface().(T) -> x
	if t, inner, ok := logosResolveConcreteValueWithLocals(recv, p.locals, pos); ok && types.Identical(logosFormalType(t), logosFormalType(target)) {
		if editChild != nil {
			inner = editChild(inner)
		}
		out := inner
		if !types.Identical(out.Type(), target) {
			out = typecheck.Expr(ir.NewConvExpr(pos, ir.OCONVNOP, target, out))
		}
		return ir.InitExpr(init, out)
	}
	return nil
}

func (p *logosReflectOptPass) tryFoldTypeEq(b *ir.BinaryExpr, editChild func(ir.Node) ir.Node) ir.Node {
	if b.X == nil || b.Y == nil || !isReflectType(b.X.Type(), "Type") || !isReflectType(b.Y.Type(), "Type") {
		return nil
	}
	tx, effX, okx := logosResolveReflectTypeExpr(b.X, p.locals)
	if !okx {
		return nil
	}
	ty, effY, oky := logosResolveReflectTypeExpr(b.Y, p.locals)
	if !oky {
		return nil
	}
	eq := types.Identical(logosFormalType(tx), logosFormalType(ty))
	if b.Op() == ir.ONE {
		eq = !eq
	}
	pos := b.Pos()
	var init ir.Nodes
	init.Append(b.Init()...)
	logosEmitEffects(&init, pos, effX, p.editStmt, editChild)
	logosEmitEffects(&init, pos, effY, p.editStmt, editChild)
	lit := logosTypedConst(pos, b.Type(), constant.MakeBool(eq))
	return ir.InitExpr(init, lit)
}

func (p *logosReflectOptPass) tryFoldStructFieldSel(sel *ir.SelectorExpr, editChild func(ir.Node) ir.Node) ir.Node {
	if sel == nil || sel.Sel == nil || sel.X == nil {
		return nil
	}
	sf, effects, ok := logosResolveStructFieldExpr(sel.X, p.locals)
	if !ok || sf == nil || sf.field == nil {
		return nil
	}
	f := sf.field
	pos := sel.Pos()
	var val constant.Value
	switch sel.Sel.Name {
	case "Name":
		if f.Sym == nil {
			return nil
		}
		val = constant.MakeString(f.Sym.Name)
	case "PkgPath":
		if f.Sym == nil {
			return nil
		}
		pkgPath := ""
		if !types.IsExported(f.Sym.Name) && f.Sym.Pkg != nil {
			pkgPath = f.Sym.Pkg.Path
		}
		val = constant.MakeString(pkgPath)
	case "Tag":
		val = constant.MakeString(f.Note)
	case "Offset":
		val = constant.MakeUint64(uint64(f.Offset))
	case "Anonymous":
		val = constant.MakeBool(f.Embedded != 0)
	default:
		return nil
	}
	var init ir.Nodes
	init.Append(sel.Init()...)
	logosEmitEffects(&init, pos, effects, p.editStmt, editChild)
	return ir.InitExpr(init, logosTypedConst(pos, sel.Type(), val))
}

func (p *logosReflectOptPass) tryFoldCall(call *ir.CallExpr, editChild func(ir.Node) ir.Node) ir.Node {
	pos := call.Pos()

	// Top-level reflect.DeepEqual(x, y) on identical value-comparable concrete types.
	if logosIsReflectPkgFunc(call, "DeepEqual") && len(call.Args) == 2 {
		if x, effX, okx := logosUnboxConcreteIfaceWithEffects(call.Args[0]); okx {
			if y, effY, oky := logosUnboxConcreteIfaceWithEffects(call.Args[1]); oky {
				if types.Identical(x.Type(), y.Type()) && logosDeepEqualIsValueEq(x.Type()) {
					var init ir.Nodes
					init.Append(call.Init()...)
					logosEmitEffects(&init, pos, effX, p.editStmt, editChild)
					if editChild != nil {
						x = editChild(x)
						y = editChild(y)
					}
					if len(effY) > 0 {
						var yInit ir.Nodes
						logosEmitEffects(&yInit, pos, effY, p.editStmt, editChild)
						y = ir.InitExpr(yInit, y)
					}
					cmp := typecheck.DefaultLit(typecheck.Expr(ir.NewBinaryExpr(pos, ir.OEQ, x, y)), call.Type())
					if !types.Identical(cmp.Type(), call.Type()) {
						cmp = typecheck.Conv(cmp, call.Type())
					}
					return ir.InitExpr(init, cmp)
				}
			}
		}
	}

	// StructTag.Get(constKey) on a static StructField.Tag, tracked StructTag local, or constant StructTag.
	if recv, mname, args, ok := logosReflectMethodCall(call, "StructTag"); ok && mname == "Get" && len(args) == 1 {
		if key, keyInit, ok := logosConstStringWithInit(args[0]); ok {
			if tagStr, recvEffects, ok := logosResolveStructTag(recv, p.locals); ok {
				var init ir.Nodes
				init.Append(call.Init()...)
				logosEmitEffects(&init, pos, recvEffects, p.editStmt, editChild)
				var keyEffects []logosReflectEffect
				logosAppendStmtsEffects(&keyEffects, keyInit)
				logosEmitEffects(&init, pos, keyEffects, p.editStmt, editChild)
				got := reflect.StructTag(tagStr).Get(key)
				return ir.InitExpr(init, logosTypedConst(pos, call.Type(), constant.MakeString(got)))
			}
		}
	}

	// StructField.IsExported() on a static StructField.
	if recv, mname, args, ok := logosReflectMethodCall(call, "StructField"); ok && mname == "IsExported" && len(args) == 0 {
		if sf, effects, ok := logosResolveStructFieldExpr(recv, p.locals); ok && sf != nil && sf.field != nil && sf.field.Sym != nil {
			var init ir.Nodes
			init.Append(call.Init()...)
			logosEmitEffects(&init, pos, effects, p.editStmt, editChild)
			return ir.InitExpr(init, logosTypedConst(pos, call.Type(), constant.MakeBool(types.IsExported(sf.field.Sym.Name))))
		}
	}

	// Methods on reflect.Type (ODOTINTER or devirtualized OMETHEXPR).
	if recv, mname, args, ok := logosReflectTypeMethodCall(call); ok {
		if t, recvEffects, ok := logosResolveReflectTypeExpr(recv, p.locals); ok {
			if val, argEffects, ok := p.evalReflectTypeQuery(t, mname, args); ok {
				var init ir.Nodes
				init.Append(call.Init()...)
				logosEmitEffects(&init, pos, recvEffects, p.editStmt, editChild)
				logosEmitEffects(&init, pos, argEffects, p.editStmt, editChild)
				return ir.InitExpr(init, logosTypedConst(pos, call.Type(), val))
			}
		}
	}

	// Methods on reflect.Value (inline reflect.ValueOf, addressable ValueOf(&x).Elem(), or tracked local).
	if recv, mname, args, ok := logosReflectMethodCall(call, "Value"); ok && len(args) == 0 {
		if repl := p.tryFoldReflectValueMethod(call, recv, mname, editChild); repl != nil {
			return repl
		}
	}

	return nil
}

func (p *logosReflectOptPass) evalReflectTypeQuery(t *types.Type, mname string, args []ir.Node) (constant.Value, []logosReflectEffect, bool) {
	t = logosFormalType(t)
	if t == nil || t.HasShape() || t.Underlying() == nil {
		return nil, nil, false
	}
	if len(args) == 1 {
		switch mname {
		case "Implements":
			ut, argEffects, ok := logosResolveReflectTypeExpr(args[0], p.locals)
			if !ok || ut == nil || ut.HasShape() || !ut.IsInterface() || ut.Underlying() == nil {
				return nil, nil, false
			}
			return constant.MakeBool(typecheck.Implements(t, ut)), argEffects, true
		case "AssignableTo":
			ut, argEffects, ok := logosResolveReflectTypeExpr(args[0], p.locals)
			if !ok || ut == nil || ut.HasShape() || ut.Underlying() == nil {
				return nil, nil, false
			}
			return constant.MakeBool(logosIRReflectAssignableTo(ut, t)), argEffects, true
		case "ConvertibleTo":
			ut, argEffects, ok := logosResolveReflectTypeExpr(args[0], p.locals)
			if !ok || ut == nil || ut.HasShape() || ut.Underlying() == nil {
				return nil, nil, false
			}
			return constant.MakeBool(logosIRReflectConvertibleTo(ut, t)), argEffects, true
		case "OverflowInt":
			if !t.IsInteger() || !t.IsSigned() {
				return nil, nil, false
			}
			x, xInit, ok := logosConstInt64FullWithInit(args[0])
			if !ok {
				return nil, nil, false
			}
			types.CalcSize(t)
			bitSize := uint(t.Size() * 8)
			trunc := (x << (64 - bitSize)) >> (64 - bitSize)
			var eff []logosReflectEffect
			logosAppendStmtsEffects(&eff, xInit)
			return constant.MakeBool(x != trunc), eff, true
		case "OverflowUint":
			if !t.IsInteger() || t.IsSigned() {
				return nil, nil, false
			}
			x, xInit, ok := logosConstUint64FullWithInit(args[0])
			if !ok {
				return nil, nil, false
			}
			types.CalcSize(t)
			bitSize := uint(t.Size() * 8)
			trunc := (x << (64 - bitSize)) >> (64 - bitSize)
			var eff []logosReflectEffect
			logosAppendStmtsEffects(&eff, xInit)
			return constant.MakeBool(x != trunc), eff, true
		case "OverflowFloat":
			if !t.IsFloat() {
				return nil, nil, false
			}
			f, fInit, ok := logosConstFloat64WithInit(args[0])
			if !ok {
				return nil, nil, false
			}
			ax := math.Abs(f)
			overflows := t.Kind() == types.TFLOAT32 && math.MaxFloat32 < ax && ax <= math.MaxFloat64
			var eff []logosReflectEffect
			logosAppendStmtsEffects(&eff, fInit)
			return constant.MakeBool(overflows), eff, true
		}
		return nil, nil, false
	}
	if len(args) != 0 {
		return nil, nil, false
	}
	switch mname {
	case "Kind":
		return constant.MakeUint64(uint64(reflectdata.ABIKindOfType(t))), nil, true
	case "ChanDir":
		if t.Kind() != types.TCHAN {
			return nil, nil, false
		}
		switch t.ChanDir() {
		case types.Crecv:
			return constant.MakeInt64(int64(reflect.RecvDir)), nil, true
		case types.Csend:
			return constant.MakeInt64(int64(reflect.SendDir)), nil, true
		case types.Cboth:
			return constant.MakeInt64(int64(reflect.BothDir)), nil, true
		}
		return nil, nil, false
	case "Size":
		types.CalcSize(t)
		return constant.MakeUint64(uint64(t.Size())), nil, true
	case "Align", "FieldAlign":
		types.CalcSize(t)
		align := uint8(t.Alignment())
		if align == 0 {
			align = 1
		}
		return constant.MakeInt64(int64(align)), nil, true
	case "Bits":
		if !t.IsInteger() && !t.IsFloat() && !t.IsComplex() {
			return nil, nil, false
		}
		types.CalcSize(t)
		return constant.MakeInt64(t.Size() * 8), nil, true
	case "String":
		return constant.MakeString(t.NameString()), nil, true
	case "Name":
		if t.Sym() == nil || t.Sym().Name == "" {
			return constant.MakeString(""), nil, true
		}
		return constant.MakeString(logosReflectNameFromString(t.NameString())), nil, true
	case "PkgPath":
		if t.Sym() == nil || t.Sym().Name == "" || t.Sym().Pkg == nil || t.Sym().Pkg == types.BuiltinPkg {
			return constant.MakeString(""), nil, true
		}
		return constant.MakeString(t.Sym().Pkg.Path), nil, true
	case "Comparable":
		return constant.MakeBool(types.IsComparable(t)), nil, true
	case "NumField":
		if !t.IsStruct() {
			return nil, nil, false
		}
		return constant.MakeInt64(int64(t.NumFields())), nil, true
	case "NumIn":
		if t.Kind() != types.TFUNC {
			return nil, nil, false
		}
		return constant.MakeInt64(int64(t.NumParams())), nil, true
	case "NumOut":
		if t.Kind() != types.TFUNC {
			return nil, nil, false
		}
		return constant.MakeInt64(int64(t.NumResults())), nil, true
	case "IsVariadic":
		if t.Kind() != types.TFUNC {
			return nil, nil, false
		}
		return constant.MakeBool(t.IsVariadic()), nil, true
	case "Len":
		if !t.IsArray() {
			return nil, nil, false
		}
		return constant.MakeInt64(t.NumElem()), nil, true
	case "NumMethod":
		return constant.MakeInt64(int64(logosReflectNumMethod(t))), nil, true
	}
	return nil, nil, false
}

func (p *logosReflectOptPass) tryFoldReflectValueMethod(call *ir.CallExpr, recv ir.Node, mname string, editChild func(ir.Node) ir.Node) ir.Node {
	pos := call.Pos()
	var (
		t          *types.Type
		inner      ir.Node
		hasLiveVal bool
		canAddr    bool
		canSet     bool
		knowAddr   bool
		recvEff    []logosReflectEffect
	)
	if addrTyp, addr, aeff, ok := logosResolveAddressableValueExpr(recv, p.locals, 0); ok && addr != nil {
		t = logosFormalType(addrTyp)
		inner = addr.expr(pos)
		hasLiveVal = true
		canAddr = true
		canSet = true
		knowAddr = true
		recvEff = aeff
	} else if ct, inExpr, ok := logosResolveConcreteValueOf(recv); ok {
		t = logosFormalType(ct)
		inner = inExpr
		hasLiveVal = true
		canAddr = false
		canSet = false
		knowAddr = true
	} else if nm, ok := logosPeelConvNopEffects(recv, &recvEff).(*ir.Name); ok && p.locals[nm] != nil && p.locals[nm].kind == logosLocalValue {
		loc := p.locals[nm]
		t = logosFormalType(loc.typ)
		if loc.addr != nil {
			inner = loc.addr.expr(pos)
			hasLiveVal = true
			canAddr = true
			canSet = true
		} else {
			canAddr = false
			canSet = false
		}
		knowAddr = true
	}
	if t == nil || t.HasShape() {
		return nil
	}

	var init ir.Nodes
	init.Append(call.Init()...)
	logosEmitEffects(&init, pos, recvEff, p.editStmt, editChild)

	// Type-only and addressability metadata queries on reflect.Value.
	var val constant.Value
	switch mname {
	case "Kind":
		if !t.IsInterface() {
			val = constant.MakeUint64(uint64(reflectdata.ABIKindOfType(t)))
		}
	case "IsValid":
		if !t.IsInterface() {
			val = constant.MakeBool(true)
		}
	case "CanAddr":
		if knowAddr && !t.IsInterface() {
			val = constant.MakeBool(canAddr)
		}
	case "CanSet":
		if knowAddr && !t.IsInterface() {
			val = constant.MakeBool(canSet)
		}
	case "NumField":
		if t.IsStruct() {
			val = constant.MakeInt64(int64(t.NumFields()))
		}
	case "NumMethod":
		val = constant.MakeInt64(int64(logosReflectNumMethod(t)))
	case "Len":
		if t.IsArray() {
			val = constant.MakeInt64(t.NumElem())
		}
	case "Cap":
		if t.IsArray() {
			val = constant.MakeInt64(t.NumElem())
		}
	}
	if val != nil {
		if hasLiveVal && !canAddr {
			logosAppendSideEffect(&init, pos, inner, editChild)
		}
		return ir.InitExpr(init, logosTypedConst(pos, call.Type(), val))
	}

	// Direct value extractions on inline reflect.ValueOf(x).<Method>() or
	// fixed-address ValueOf(&x).Elem().<Method>().
	if !hasLiveVal || inner == nil {
		return nil
	}
	if editChild != nil && !canAddr {
		inner = editChild(inner)
	}
	var out ir.Node
	switch mname {
	case "Len":
		switch t.Kind() {
		case types.TSLICE, types.TSTRING, types.TMAP, types.TCHAN:
			out = typecheck.Expr(ir.NewUnaryExpr(pos, ir.OLEN, inner))
		}
	case "Cap":
		switch t.Kind() {
		case types.TSLICE, types.TCHAN:
			out = typecheck.Expr(ir.NewUnaryExpr(pos, ir.OCAP, inner))
		}
	case "Bool":
		if t.IsBoolean() {
			out = typecheck.Expr(ir.NewConvExpr(pos, ir.OCONVNOP, call.Type(), inner))
		}
	case "Int":
		if t.IsInteger() && t.IsSigned() {
			out = typecheck.Expr(ir.NewConvExpr(pos, ir.OCONV, call.Type(), inner))
		}
	case "Uint":
		if t.IsInteger() && !t.IsSigned() {
			out = typecheck.Expr(ir.NewConvExpr(pos, ir.OCONV, call.Type(), inner))
		}
	case "Float":
		if t.IsFloat() {
			out = typecheck.Expr(ir.NewConvExpr(pos, ir.OCONV, call.Type(), inner))
		}
	case "Complex":
		if t.IsComplex() {
			out = typecheck.Expr(ir.NewConvExpr(pos, ir.OCONV, call.Type(), inner))
		}
	case "String":
		if t.IsString() {
			out = typecheck.Expr(ir.NewConvExpr(pos, ir.OCONVNOP, call.Type(), inner))
		}
	case "IsNil":
		switch t.Kind() {
		case types.TPTR, types.TMAP, types.TSLICE, types.TCHAN, types.TFUNC, types.TINTER:
			out = typecheck.DefaultLit(typecheck.Expr(ir.NewBinaryExpr(pos, ir.OEQ, inner, typecheck.NodNil())), call.Type())
		}
	case "IsZero":
		if logosIsZeroIsValueEq(t) {
			z := typecheck.Expr(ir.NewZero(pos, inner.Type()))
			out = typecheck.DefaultLit(typecheck.Expr(ir.NewBinaryExpr(pos, ir.OEQ, inner, z)), call.Type())
		}
	}
	if out == nil {
		return nil
	}
	if !types.Identical(out.Type(), call.Type()) {
		out = typecheck.Conv(out, call.Type())
	}
	return ir.InitExpr(init, out)
}

func logosResolveReflectTypeExpr(expr ir.Node, locals map[*ir.Name]*logosStaticReflectLocal) (*types.Type, []logosReflectEffect, bool) {
	return logosResolveReflectTypeDepth(expr, locals, 0)
}

func logosResolveReflectTypeDepth(expr ir.Node, locals map[*ir.Name]*logosStaticReflectLocal, depth int) (*types.Type, []logosReflectEffect, bool) {
	if expr == nil || depth > 8 {
		return nil, nil, false
	}
	var effects []logosReflectEffect
	expr = logosPeelConvNopEffects(expr, &effects)
	switch e := expr.(type) {
	case *ir.Name:
		if info := locals[e]; info != nil && info.kind == logosLocalType && info.typ != nil && !info.typ.HasShape() {
			return logosFormalType(info.typ), effects, true
		}
		if ir.IsAutoTmp(e) {
			if as, ok := e.Defn.(*ir.AssignStmt); ok && as.X == e && as.Y != nil {
				if t, sub, ok := logosResolveReflectTypeDepth(as.Y, locals, depth+1); ok && logosEffectsArePure(sub) {
					return t, effects, true
				}
			}
		}
	case *ir.InlinedCallExpr:
		if t := logosTypeFromInlinedTypeFor(e); t != nil {
			logosAppendStmtsEffects(&effects, e.Init())
			return logosFormalType(t), effects, true
		}
	case *ir.SelectorExpr:
		if e.Op() == ir.ODOT && e.Sel.Name == "Type" {
			if sf, sub, ok := logosResolveStructFieldDepth(e.X, locals, depth+1); ok && sf != nil && sf.field != nil && sf.field.Type != nil && !sf.field.Type.HasShape() {
				logosAppendStmtsEffects(&effects, e.Init())
				effects = append(effects, sub...)
				return logosFormalType(sf.field.Type), effects, true
			}
		}
	case *ir.CallExpr:
		logosAppendStmtsEffects(&effects, e.Init())
		if t := logosTypeFromTypeForCall(e); t != nil {
			return logosFormalType(t), effects, true
		}
		if logosIsReflectPkgFunc(e, "TypeOf") && len(e.Args) == 1 {
			if inner, argEffects, ok := logosUnboxConcreteIfaceWithEffects(e.Args[0]); ok {
				effects = append(effects, argEffects...)
				effects = append(effects, logosReflectEffect{expr: inner})
				return logosFormalType(inner.Type()), effects, true
			}
			return nil, nil, false
		}
		if (logosIsReflectPkgFunc(e, "PointerTo") || logosIsReflectPkgFunc(e, "PtrTo")) && len(e.Args) == 1 {
			if t, sub, ok := logosResolveReflectTypeDepth(e.Args[0], locals, depth+1); ok {
				effects = append(effects, sub...)
				return types.NewPtr(t), effects, true
			}
			return nil, nil, false
		}
		if logosIsReflectPkgFunc(e, "SliceOf") && len(e.Args) == 1 {
			if t, sub, ok := logosResolveReflectTypeDepth(e.Args[0], locals, depth+1); ok {
				effects = append(effects, sub...)
				return types.NewSlice(t), effects, true
			}
			return nil, nil, false
		}
		if logosIsReflectPkgFunc(e, "ArrayOf") && len(e.Args) == 2 {
			count, countInit, okC := logosConstIntWithInit(e.Args[0])
			if !okC || count < 0 {
				return nil, nil, false
			}
			t, sub, okT := logosResolveReflectTypeDepth(e.Args[1], locals, depth+1)
			if !okT || t == nil || t.HasShape() {
				return nil, nil, false
			}
			types.CalcSize(t)
			maxMem := int64(1)<<(uint(types.PtrSize*8)-2) - 1
			if t.Size() > 0 && count > maxMem/t.Size() {
				return nil, nil, false
			}
			logosAppendStmtsEffects(&effects, countInit)
			effects = append(effects, sub...)
			return types.NewArray(t, count), effects, true
		}
		if logosIsReflectPkgFunc(e, "MapOf") && len(e.Args) == 2 {
			kt, subK, okK := logosResolveReflectTypeDepth(e.Args[0], locals, depth+1)
			if !okK || kt == nil || kt.HasShape() || !types.IsComparable(kt) {
				return nil, nil, false
			}
			vt, subV, okV := logosResolveReflectTypeDepth(e.Args[1], locals, depth+1)
			if !okV || vt == nil || vt.HasShape() {
				return nil, nil, false
			}
			effects = append(effects, subK...)
			effects = append(effects, subV...)
			return types.NewMap(kt, vt), effects, true
		}
		if logosIsReflectPkgFunc(e, "ChanOf") && len(e.Args) == 2 {
			dir, dirInit, okD := logosConstIntWithInit(e.Args[0])
			if !okD {
				return nil, nil, false
			}
			var cdir types.ChanDir
			switch reflect.ChanDir(dir) {
			case reflect.RecvDir:
				cdir = types.Crecv
			case reflect.SendDir:
				cdir = types.Csend
			case reflect.BothDir:
				cdir = types.Cboth
			default:
				return nil, nil, false
			}
			et, subE, okE := logosResolveReflectTypeDepth(e.Args[1], locals, depth+1)
			if !okE || et == nil || et.HasShape() {
				return nil, nil, false
			}
			types.CalcSize(et)
			if et.Size() >= (1 << 16) {
				return nil, nil, false
			}
			logosAppendStmtsEffects(&effects, dirInit)
			effects = append(effects, subE...)
			return types.NewChan(et, cdir), effects, true
		}
		if recv, mname, args, ok := logosReflectMethodCall(e, "Value"); ok && mname == "Type" && len(args) == 0 {
			if addrTyp, _, aeff, ok := logosResolveAddressableValueExpr(recv, locals, depth+1); ok && addrTyp != nil && !addrTyp.IsInterface() {
				effects = append(effects, aeff...)
				return logosFormalType(addrTyp), effects, true
			}
			if t, inner, ok := logosResolveConcreteValueOf(recv); ok {
				effects = append(effects, logosReflectEffect{expr: inner})
				return logosFormalType(t), effects, true
			}
			var recvEff []logosReflectEffect
			if nm, ok := logosPeelConvNopEffects(recv, &recvEff).(*ir.Name); ok && locals[nm] != nil && locals[nm].kind == logosLocalValue && !locals[nm].typ.IsInterface() {
				effects = append(effects, recvEff...)
				return logosFormalType(locals[nm].typ), effects, true
			}
			return nil, nil, false
		}
		if recv, mname, args, ok := logosReflectTypeMethodCall(e); ok {
			t, sub, ok := logosResolveReflectTypeDepth(recv, locals, depth+1)
			if !ok {
				return nil, nil, false
			}
			effects = append(effects, sub...)
			switch mname {
			case "Elem":
				if len(args) == 0 {
					switch t.Kind() {
					case types.TPTR, types.TARRAY, types.TSLICE, types.TCHAN, types.TMAP:
						return logosFormalType(t.Elem()), effects, true
					}
				}
			case "Key":
				if len(args) == 0 && t.IsMap() {
					return logosFormalType(t.Key()), effects, true
				}
			case "In":
				if len(args) == 1 && t.Kind() == types.TFUNC {
					if idx, idxInit, ok := logosConstIntWithInit(args[0]); ok && 0 <= idx && idx < int64(t.NumParams()) {
						logosAppendStmtsEffects(&effects, idxInit)
						return logosFormalType(t.Param(int(idx)).Type), effects, true
					}
				}
			case "Out":
				if len(args) == 1 && t.Kind() == types.TFUNC {
					if idx, idxInit, ok := logosConstIntWithInit(args[0]); ok && 0 <= idx && idx < int64(t.NumResults()) {
						logosAppendStmtsEffects(&effects, idxInit)
						return logosFormalType(t.Result(int(idx)).Type), effects, true
					}
				}
			}
		}
	}
	return nil, nil, false
}

func logosResolveStructFieldExpr(expr ir.Node, locals map[*ir.Name]*logosStaticReflectLocal) (*logosResolvedStructField, []logosReflectEffect, bool) {
	return logosResolveStructFieldDepth(expr, locals, 0)
}

func logosResolveStructFieldDepth(expr ir.Node, locals map[*ir.Name]*logosStaticReflectLocal, depth int) (*logosResolvedStructField, []logosReflectEffect, bool) {
	if expr == nil || depth > 8 {
		return nil, nil, false
	}
	var effects []logosReflectEffect
	unwrapped := logosPeelConvNopEffects(expr, &effects)
	if nm, ok := unwrapped.(*ir.Name); ok {
		if info := locals[nm]; info != nil && info.kind == logosLocalStructField && info.fieldInfo != nil {
			return info.fieldInfo, effects, true
		}
		return nil, nil, false
	}
	call, ok := unwrapped.(*ir.CallExpr)
	if !ok {
		return nil, nil, false
	}
	recv, mname, args, ok := logosReflectTypeMethodCall(call)
	if !ok || len(args) != 1 {
		return nil, nil, false
	}
	switch mname {
	case "Field":
		idx, idxInit, ok := logosConstIntWithInit(args[0])
		if !ok {
			return nil, nil, false
		}
		t, recvEffects, ok := logosResolveReflectTypeDepth(recv, locals, depth+1)
		if !ok || !t.IsStruct() || idx < 0 || idx >= int64(t.NumFields()) {
			return nil, nil, false
		}
		logosAppendStmtsEffects(&effects, call.Init())
		effects = append(effects, recvEffects...)
		logosAppendStmtsEffects(&effects, idxInit)
		types.CalcSize(t)
		return &logosResolvedStructField{field: t.Field(int(idx)), index: []int{int(idx)}}, effects, true
	case "FieldByIndex":
		indices, idxEffects, ok := logosConstIntSliceWithEffects(args[0])
		if !ok || len(indices) == 0 {
			return nil, nil, false
		}
		t, recvEffects, ok := logosResolveReflectTypeDepth(recv, locals, depth+1)
		if !ok || !t.IsStruct() {
			return nil, nil, false
		}
		sf, ok := logosEvalFieldByIndex(t, indices)
		if !ok {
			return nil, nil, false
		}
		logosAppendStmtsEffects(&effects, call.Init())
		effects = append(effects, recvEffects...)
		effects = append(effects, idxEffects...)
		return sf, effects, true
	}
	return nil, nil, false
}

func logosResolveFieldByNameCall(expr ir.Node, locals map[*ir.Name]*logosStaticReflectLocal, depth int) (*logosResolvedStructField, bool, []logosReflectEffect, bool) {
	if expr == nil || depth > 8 {
		return nil, false, nil, false
	}
	var effects []logosReflectEffect
	call, ok := logosPeelConvNopEffects(expr, &effects).(*ir.CallExpr)
	if !ok {
		return nil, false, nil, false
	}
	recv, mname, args, ok := logosReflectTypeMethodCall(call)
	if !ok || mname != "FieldByName" || len(args) != 1 {
		return nil, false, nil, false
	}
	name, nameInit, ok := logosConstStringWithInit(args[0])
	if !ok {
		return nil, false, nil, false
	}
	t, recvEffects, ok := logosResolveReflectTypeDepth(recv, locals, depth+1)
	if !ok || t == nil || !t.IsStruct() {
		return nil, false, nil, false
	}
	sf, found, valid := logosEvalFieldByName(t, name)
	if !valid {
		return nil, false, nil, false
	}
	logosAppendStmtsEffects(&effects, call.Init())
	effects = append(effects, recvEffects...)
	logosAppendStmtsEffects(&effects, nameInit)
	return sf, found, effects, true
}

func logosConstIntSliceWithEffects(arg ir.Node) ([]int, []logosReflectEffect, bool) {
	var effects []logosReflectEffect
	arg = logosPeelConvNopEffects(arg, &effects)
	cl, ok := arg.(*ir.CompLitExpr)
	if !ok || (cl.Op() != ir.OSLICELIT && cl.Op() != ir.OCOMPLIT) || cl.Type() == nil || !cl.Type().IsSlice() || cl.Type().Elem().Kind() != types.TINT {
		return nil, nil, false
	}
	logosAppendStmtsEffects(&effects, cl.Init())
	out := make([]int, 0, len(cl.List))
	for _, el := range cl.List {
		if _, keyed := el.(*ir.KeyExpr); keyed {
			return nil, nil, false
		}
		v, vInit, ok := logosConstIntWithInit(el)
		if !ok || v < 0 || v > math.MaxInt32 {
			return nil, nil, false
		}
		logosAppendStmtsEffects(&effects, vInit)
		out = append(out, int(v))
	}
	return out, effects, true
}

func logosEvalFieldByIndex(t *types.Type, indices []int) (*logosResolvedStructField, bool) {
	if t == nil || !t.IsStruct() || len(indices) == 0 {
		return nil, false
	}
	cur := t
	var f *types.Field
	for step, x := range indices {
		if step > 0 && cur.IsPtr() && cur.Elem().IsStruct() {
			cur = cur.Elem()
		}
		if !cur.IsStruct() || x < 0 || x >= cur.NumFields() {
			return nil, false
		}
		types.CalcSize(cur)
		f = cur.Field(x)
		cur = f.Type
	}
	if f == nil {
		return nil, false
	}
	return &logosResolvedStructField{field: f, index: []int{indices[len(indices)-1]}}, true
}

// logosEvalFieldByName mirrors reflect.(*structType).FieldByName and
// FieldByNameFunc (BFS across embedded T and *T structs with same-depth
// ambiguity annihilation and cycle protection).
func logosEvalFieldByName(root *types.Type, name string) (*logosResolvedStructField, bool, bool) {
	if root == nil || root.HasShape() || !root.IsStruct() {
		return nil, false, false
	}
	types.CalcSize(root)
	hasEmbeds := false
	if name != "" {
		for i, tf := range root.Fields() {
			if tf.Sym != nil && tf.Sym.Name == name {
				return &logosResolvedStructField{field: tf, index: []int{i}}, true, true
			}
			if tf.Embedded != 0 {
				hasEmbeds = true
			}
		}
	}
	if !hasEmbeds {
		return nil, false, true
	}

	type fieldScan struct {
		typ   *types.Type
		key   *types.Sym
		index []int
	}
	rootKey := types.TypeSym(logosFormalType(root))
	var current []fieldScan
	next := []fieldScan{{typ: root, key: rootKey}}
	var nextCount map[*types.Sym]int
	visited := make(map[*types.Sym]bool)

	var result *logosResolvedStructField
	found := false

	for len(next) > 0 {
		current, next = next, current[:0]
		count := nextCount
		nextCount = nil

		for _, scan := range current {
			st := scan.typ
			if visited[scan.key] {
				continue
			}
			visited[scan.key] = true
			types.CalcSize(st)
			for i, f := range st.Fields() {
				fname := ""
				if f.Sym != nil {
					fname = f.Sym.Name
				}
				var ntyp *types.Type
				if f.Embedded != 0 {
					ntyp = logosFormalType(f.Type)
					if ntyp != nil && ntyp.IsPtr() {
						ntyp = logosFormalType(ntyp.Elem())
					}
				}
				if fname == name {
					if count[scan.key] > 1 || found {
						return nil, false, true
					}
					idx := make([]int, 0, len(scan.index)+1)
					idx = append(idx, scan.index...)
					idx = append(idx, i)
					result = &logosResolvedStructField{field: f, index: idx}
					found = true
					continue
				}
				if found || ntyp == nil || !ntyp.IsStruct() || ntyp.HasShape() {
					continue
				}
				nkey := types.TypeSym(ntyp)
				if nextCount[nkey] > 0 {
					nextCount[nkey] = 2
					continue
				}
				if nextCount == nil {
					nextCount = make(map[*types.Sym]int)
				}
				nextCount[nkey] = 1
				if count[scan.key] > 1 {
					nextCount[nkey] = 2
				}
				idx := make([]int, 0, len(scan.index)+1)
				idx = append(idx, scan.index...)
				idx = append(idx, i)
				next = append(next, fieldScan{typ: ntyp, key: nkey, index: idx})
			}
		}
		if found {
			break
		}
	}
	return result, found, true
}

func logosResolveStructTag(expr ir.Node, locals map[*ir.Name]*logosStaticReflectLocal) (string, []logosReflectEffect, bool) {
	var effects []logosReflectEffect
	expr = logosPeelConvNopEffects(expr, &effects)
	if nm, ok := expr.(*ir.Name); ok {
		if info := locals[nm]; info != nil && info.kind == logosLocalStructTag {
			return info.tagStr, effects, true
		}
	}
	if s, sInit, ok := logosConstStringWithInit(expr); ok {
		logosAppendStmtsEffects(&effects, sInit)
		return s, effects, true
	}
	if sel, ok := expr.(*ir.SelectorExpr); ok && sel.Op() == ir.ODOT && sel.Sel.Name == "Tag" {
		if sf, fieldEffects, ok := logosResolveStructFieldExpr(sel.X, locals); ok && sf != nil && sf.field != nil {
			logosAppendStmtsEffects(&effects, sel.Init())
			effects = append(effects, fieldEffects...)
			return sf.field.Note, effects, true
		}
	}
	return "", nil, false
}

// logosExtractFixedAddrLval extracts a fixed, provably non-nil, non-panicking
// addressable lvalue {base, path} from &base.A.B where base is a local, param,
// or package global variable and every selector step is a direct value-struct
// field (no pointer indirections).
func logosExtractFixedAddrLval(n ir.Node) (*logosAddrLval, *types.Type, bool) {
	if len(n.Init()) > 0 {
		return nil, nil, false
	}
	addr, ok := n.(*ir.AddrExpr)
	if !ok || addr.Op() != ir.OADDR || addr.X == nil {
		return nil, nil, false
	}
	target := addr.X
	var revPath []*types.Sym
	cur := target
	for {
		if len(cur.Init()) > 0 {
			return nil, nil, false
		}
		if sel, ok := cur.(*ir.SelectorExpr); ok && sel.Op() == ir.ODOT && sel.X != nil && sel.Sel != nil {
			xt := sel.X.Type()
			if xt == nil || xt.IsPtr() || xt.IsInterface() || !xt.IsStruct() {
				return nil, nil, false
			}
			revPath = append(revPath, sel.Sel)
			cur = sel.X
			continue
		}
		break
	}
	nm, ok := cur.(*ir.Name)
	if !ok || nm.Type() == nil || nm.Type().HasShape() {
		return nil, nil, false
	}
	switch nm.Class {
	case ir.PAUTO, ir.PPARAM, ir.PPARAMOUT, ir.PEXTERN:
	default:
		return nil, nil, false
	}
	slices.Reverse(revPath)
	return &logosAddrLval{base: nm, path: revPath}, target.Type(), true
}

// logosResolveAddressableValueExpr resolves provably non-nil addressable and
// settable reflect.Value expressions:
//   - reflect.ValueOf(&x).Elem()
//   - reflect.Indirect(reflect.ValueOf(&x))
//   - tracked addressable Value locals
//   - .Field(constIdx) / .FieldByName(constExportedName) chains over exported
//     direct or value-embedded struct fields.
func logosResolveAddressableValueExpr(expr ir.Node, locals map[*ir.Name]*logosStaticReflectLocal, depth int) (*types.Type, *logosAddrLval, []logosReflectEffect, bool) {
	if expr == nil || depth > 8 {
		return nil, nil, nil, false
	}
	var effects []logosReflectEffect
	unwrapped := logosPeelConvNopEffects(expr, &effects)
	if nm, ok := unwrapped.(*ir.Name); ok {
		if loc := locals[nm]; loc != nil && loc.kind == logosLocalValue && loc.addr != nil && loc.typ != nil && !loc.typ.HasShape() {
			return loc.typ, loc.addr, effects, true
		}
		return nil, nil, nil, false
	}
	call, ok := unwrapped.(*ir.CallExpr)
	if !ok {
		return nil, nil, nil, false
	}
	logosAppendStmtsEffects(&effects, call.Init())

	// reflect.Indirect(reflect.ValueOf(&x))
	if logosIsReflectPkgFunc(call, "Indirect") && len(call.Args) == 1 {
		if t, addr, sub, ok := logosResolveValueOfAddrArg(call.Args[0]); ok {
			effects = append(effects, sub...)
			return t, addr, effects, true
		}
		// reflect.Indirect on an already non-pointer addressable value returns it unchanged.
		if t, addr, sub, ok := logosResolveAddressableValueExpr(call.Args[0], locals, depth+1); ok && !t.IsPtr() && !t.IsInterface() {
			effects = append(effects, sub...)
			return t, addr, effects, true
		}
		return nil, nil, nil, false
	}

	recv, mname, args, ok := logosReflectMethodCall(call, "Value")
	if !ok {
		return nil, nil, nil, false
	}
	switch mname {
	case "Elem":
		if len(args) == 0 {
			if t, addr, sub, ok := logosResolveValueOfAddrArg(recv); ok {
				effects = append(effects, sub...)
				return t, addr, effects, true
			}
		}
	case "Field":
		if len(args) == 1 {
			idx, idxInit, okI := logosConstIntWithInit(args[0])
			if !okI || idx < 0 {
				return nil, nil, nil, false
			}
			rt, addr, sub, okR := logosResolveAddressableValueExpr(recv, locals, depth+1)
			if !okR || !rt.IsStruct() || idx >= int64(rt.NumFields()) {
				return nil, nil, nil, false
			}
			f := rt.Field(int(idx))
			if f.Sym == nil || f.Sym.IsBlank() || !types.IsExported(f.Sym.Name) {
				return nil, nil, nil, false
			}
			effects = append(effects, sub...)
			logosAppendStmtsEffects(&effects, idxInit)
			return f.Type, addr.extend(f.Sym), effects, true
		}
	case "FieldByName":
		if len(args) == 1 {
			name, nameInit, okN := logosConstStringWithInit(args[0])
			if !okN || name == "" || name == "_" || !types.IsExported(name) {
				return nil, nil, nil, false
			}
			rt, addr, sub, okR := logosResolveAddressableValueExpr(recv, locals, depth+1)
			if !okR || !rt.IsStruct() {
				return nil, nil, nil, false
			}
			sf, found, valid := logosEvalFieldByName(rt, name)
			if !valid || !found || sf == nil || len(sf.index) == 0 {
				return nil, nil, nil, false
			}
			// Ensure every intermediate embedded step is an exported non-pointer
			// struct so flagRO is never set and no nil-pointer dereference exists.
			cur := rt
			var syms []*types.Sym
			for _, stepIdx := range sf.index {
				if !cur.IsStruct() || stepIdx < 0 || stepIdx >= cur.NumFields() {
					return nil, nil, nil, false
				}
				f := cur.Field(stepIdx)
				if f.Sym == nil || f.Sym.IsBlank() || !types.IsExported(f.Sym.Name) {
					return nil, nil, nil, false
				}
				syms = append(syms, f.Sym)
				cur = f.Type
			}
			effects = append(effects, sub...)
			logosAppendStmtsEffects(&effects, nameInit)
			return sf.field.Type, addr.extend(syms...), effects, true
		}
	}
	return nil, nil, nil, false
}

func logosArgFromInlinedValueOf(inl *ir.InlinedCallExpr) (ir.Node, ir.Nodes, bool) {
	if inl == nil || base.Ctxt == nil || len(inl.ReturnVars) != 1 || inl.ReturnVars[0] == nil {
		return nil, nil, false
	}
	pos := base.Ctxt.PosTable.Pos(inl.ReturnVars[0].Pos())
	if pos.Base() == nil {
		return nil, nil, false
	}
	idx := pos.Base().InliningIndex()
	if idx < 0 || obj.TrimInlineHash(base.Ctxt.InlTree.InlinedFunction(idx).Name) != "reflect.ValueOf" {
		return nil, nil, false
	}
	var pre ir.Nodes
	for _, st := range inl.Init() {
		if d, isDecl := st.(*ir.Decl); isDecl && d.X != nil && d.X.InlFormal() {
			continue
		}
		if as2, ok := st.(*ir.AssignListStmt); ok && len(as2.Lhs) == 1 && len(as2.Rhs) == 1 {
			if nm, ok := as2.Lhs[0].(*ir.Name); ok && nm.InlFormal() && nm.Type() != nil && nm.Type().IsEmptyInterface() {
				pre.Append(as2.Init()...)
				return as2.Rhs[0], pre, true
			}
		}
		if as, ok := st.(*ir.AssignStmt); ok && as.Op() == ir.OAS && as.Y != nil {
			if nm, ok := as.X.(*ir.Name); ok && nm.InlFormal() && nm.Type() != nil && nm.Type().IsEmptyInterface() {
				pre.Append(as.Init()...)
				return as.Y, pre, true
			}
		}
		pre.Append(st)
	}
	return nil, nil, false
}

func logosResolveValueOfAddrArg(expr ir.Node) (*types.Type, *logosAddrLval, []logosReflectEffect, bool) {
	var effects []logosReflectEffect
	unwrapped := logosPeelConvNopEffects(expr, &effects)
	var valArg ir.Node
	switch v := unwrapped.(type) {
	case *ir.CallExpr:
		if !logosIsReflectPkgFunc(v, "ValueOf") || len(v.Args) != 1 {
			return nil, nil, nil, false
		}
		logosAppendStmtsEffects(&effects, v.Init())
		valArg = v.Args[0]
	case *ir.InlinedCallExpr:
		arg, pre, ok := logosArgFromInlinedValueOf(v)
		if !ok {
			return nil, nil, nil, false
		}
		logosAppendStmtsEffects(&effects, pre)
		valArg = arg
	default:
		return nil, nil, nil, false
	}
	inner, argEffects, ok := logosUnboxConcreteIfaceWithEffects(valArg)
	if !ok || inner == nil || inner.Type() == nil || !inner.Type().IsPtr() {
		return nil, nil, nil, false
	}
	addr, targetTyp, ok := logosExtractFixedAddrLval(logosPeelConvNop(inner))
	if !ok || targetTyp == nil || targetTyp.IsInterface() || targetTyp.HasShape() {
		return nil, nil, nil, false
	}
	effects = append(effects, argEffects...)
	return targetTyp, addr, effects, true
}

func logosResolveConcreteValueWithLocals(expr ir.Node, locals map[*ir.Name]*logosStaticReflectLocal, pos src.XPos) (*types.Type, ir.Node, bool) {
	if addrTyp, addr, aeff, ok := logosResolveAddressableValueExpr(expr, locals, 0); ok && addr != nil && !addrTyp.IsInterface() {
		out := addr.expr(pos)
		if len(aeff) > 0 {
			var init ir.Nodes
			logosEmitEffects(&init, pos, aeff, nil, nil)
			if len(init) > 0 {
				out = ir.InitExpr(init, out)
			}
		}
		return addrTyp, out, true
	}
	return logosResolveConcreteValueOf(expr)
}

func logosResolveConcreteValueOf(expr ir.Node) (*types.Type, ir.Node, bool) {
	return logosResolveConcreteValueDepth(expr, 0)
}

func logosWrapValueStep(pos src.XPos, baseInit ir.Nodes, inner ir.Node, sym *types.Sym, argInit ir.Nodes) (ir.Node, bool) {
	var init ir.Nodes
	init.Append(baseInit...)
	if len(argInit) > 0 {
		if ir.CurFunc == nil {
			return nil, false
		}
		tmp := typecheck.TempAt(pos, ir.CurFunc, inner.Type())
		init.Append(typecheck.Stmt(ir.NewAssignStmt(pos, tmp, inner)))
		inner = tmp
	}
	init.Append(argInit...)
	sel := typecheck.Expr(ir.NewSelectorExpr(pos, ir.ODOT, inner, sym))
	if len(init) > 0 {
		sel = ir.InitExpr(init, sel)
	}
	return sel, true
}

func logosResolveConcreteValueDepth(expr ir.Node, depth int) (*types.Type, ir.Node, bool) {
	if expr == nil || depth > 8 {
		return nil, nil, false
	}
	var outerInit ir.Nodes
	for expr != nil && expr.Op() == ir.OCONVNOP {
		outerInit.Append(expr.Init()...)
		expr = expr.(*ir.ConvExpr).X
	}
	if inl, ok := expr.(*ir.InlinedCallExpr); ok {
		arg, pre, ok := logosArgFromInlinedValueOf(inl)
		if !ok {
			return nil, nil, false
		}
		outerInit.Append(pre...)
		inner, argInit, ok := logosUnboxConcreteIfaceInit(arg)
		if !ok {
			return nil, nil, false
		}
		outerInit.Append(argInit...)
		if len(outerInit) > 0 {
			inner = ir.InitExpr(outerInit, inner)
		}
		return logosFormalType(inner.Type()), inner, true
	}
	call, ok := expr.(*ir.CallExpr)
	if !ok {
		return nil, nil, false
	}
	outerInit.Append(call.Init()...)
	if logosIsReflectPkgFunc(call, "ValueOf") && len(call.Args) == 1 {
		inner, argInit, ok := logosUnboxConcreteIfaceInit(call.Args[0])
		if !ok {
			return nil, nil, false
		}
		outerInit.Append(argInit...)
		if len(outerInit) > 0 {
			inner = ir.InitExpr(outerInit, inner)
		}
		return logosFormalType(inner.Type()), inner, true
	}
	recv, mname, args, ok := logosReflectMethodCall(call, "Value")
	if !ok || len(args) != 1 {
		return nil, nil, false
	}
	switch mname {
	case "Field":
		idx, idxInit, ok := logosConstIntWithInit(args[0])
		if !ok || idx < 0 {
			return nil, nil, false
		}
		rt, inner, ok := logosResolveConcreteValueDepth(recv, depth+1)
		if !ok || !rt.IsStruct() || idx >= int64(rt.NumFields()) {
			return nil, nil, false
		}
		f := rt.Field(int(idx))
		if f.Sym == nil || f.Sym.IsBlank() || !types.IsExported(f.Sym.Name) {
			return nil, nil, false
		}
		sel, ok := logosWrapValueStep(call.Pos(), outerInit, inner, f.Sym, idxInit)
		if !ok {
			return nil, nil, false
		}
		return logosFormalType(f.Type), sel, true
	case "FieldByName":
		name, nameInit, ok := logosConstStringWithInit(args[0])
		if !ok || name == "" || name == "_" || !types.IsExported(name) {
			return nil, nil, false
		}
		rt, inner, ok := logosResolveConcreteValueDepth(recv, depth+1)
		if !ok || !rt.IsStruct() {
			return nil, nil, false
		}
		for _, f := range rt.Fields() {
			if f.Sym != nil && f.Sym.Name == name {
				sel, ok := logosWrapValueStep(call.Pos(), outerInit, inner, f.Sym, nameInit)
				if !ok {
					return nil, nil, false
				}
				return logosFormalType(f.Type), sel, true
			}
		}
	}
	return nil, nil, false
}

func logosIRHasName(t *types.Type) bool {
	t = logosFormalType(t)
	if t == nil {
		return false
	}
	return t.Sym() != nil && t.Sym().Name != ""
}

func logosIRFirstUnexportedPkgPath(st *types.Type) string {
	for _, f := range st.Fields() {
		if f.Sym != nil && !types.IsExported(f.Sym.Name) {
			if f.Sym.Pkg != nil {
				return f.Sym.Pkg.Path
			}
			return ""
		}
	}
	return ""
}

func logosIRReflectIdentical(T, V *types.Type, cmpTags bool) bool {
	T = logosFormalType(T)
	V = logosFormalType(V)
	if cmpTags {
		return types.Identical(T, V)
	}
	if types.Identical(T, V) {
		return true
	}
	if logosIRHasName(T) != logosIRHasName(V) {
		return false
	}
	if logosIRHasName(T) {
		return false
	}
	return logosIRReflectUnderlyingIdentical(T, V, false)
}

func logosIRReflectUnderlyingIdentical(T, V *types.Type, cmpTags bool) bool {
	T = logosFormalType(T)
	V = logosFormalType(V)
	if types.Identical(T, V) {
		return true
	}
	if T == nil || V == nil || reflectdata.ABIKindOfType(T) != reflectdata.ABIKindOfType(V) {
		return false
	}
	switch T.Kind() {
	case types.TBOOL,
		types.TINT, types.TINT8, types.TINT16, types.TINT32, types.TINT64,
		types.TUINT, types.TUINT8, types.TUINT16, types.TUINT32, types.TUINT64, types.TUINTPTR,
		types.TFLOAT32, types.TFLOAT64,
		types.TCOMPLEX64, types.TCOMPLEX128,
		types.TSTRING, types.TUNSAFEPTR:
		return true
	case types.TARRAY:
		return T.NumElem() == V.NumElem() && logosIRReflectIdentical(T.Elem(), V.Elem(), cmpTags)
	case types.TCHAN:
		return T.ChanDir() == V.ChanDir() && logosIRReflectIdentical(T.Elem(), V.Elem(), cmpTags)
	case types.TFUNC:
		if T.IsVariadic() != V.IsVariadic() || T.NumParams() != V.NumParams() || T.NumResults() != V.NumResults() {
			return false
		}
		for i := range T.NumParams() {
			if !logosIRReflectIdentical(T.Param(i).Type, V.Param(i).Type, cmpTags) {
				return false
			}
		}
		for i := range T.NumResults() {
			if !logosIRReflectIdentical(T.Result(i).Type, V.Result(i).Type, cmpTags) {
				return false
			}
		}
		return true
	case types.TINTER:
		return logosReflectNumMethod(T) == 0 && logosReflectNumMethod(V) == 0
	case types.TMAP:
		return logosIRReflectIdentical(T.Key(), V.Key(), cmpTags) && logosIRReflectIdentical(T.Elem(), V.Elem(), cmpTags)
	case types.TPTR, types.TSLICE:
		return logosIRReflectIdentical(T.Elem(), V.Elem(), cmpTags)
	case types.TSTRUCT:
		if T.NumFields() != V.NumFields() || logosIRFirstUnexportedPkgPath(T) != logosIRFirstUnexportedPkgPath(V) {
			return false
		}
		types.CalcSize(T)
		types.CalcSize(V)
		for i := range T.NumFields() {
			tf := T.Field(i)
			vf := V.Field(i)
			tn := ""
			if tf.Sym != nil {
				tn = tf.Sym.Name
			}
			vn := ""
			if vf.Sym != nil {
				vn = vf.Sym.Name
			}
			if tn != vn || (tf.Embedded != 0) != (vf.Embedded != 0) || tf.Offset != vf.Offset {
				return false
			}
			if cmpTags && tf.Note != vf.Note {
				return false
			}
			if !logosIRReflectIdentical(tf.Type, vf.Type, cmpTags) {
				return false
			}
		}
		return true
	}
	return false
}

func logosIRSpecialChanAssignable(dst, src *types.Type) bool {
	return dst.Kind() == types.TCHAN && src.Kind() == types.TCHAN &&
		src.ChanDir() == types.Cboth &&
		(!logosIRHasName(dst) || !logosIRHasName(src)) &&
		types.Identical(logosFormalType(dst.Elem()), logosFormalType(src.Elem()))
}

func logosIRReflectAssignableTo(dst, src *types.Type) bool {
	dst = logosFormalType(dst)
	src = logosFormalType(src)
	if types.Identical(dst, src) {
		return true
	}
	if (!logosIRHasName(dst) || !logosIRHasName(src)) && reflectdata.ABIKindOfType(dst) == reflectdata.ABIKindOfType(src) {
		if logosIRSpecialChanAssignable(dst, src) || logosIRReflectUnderlyingIdentical(dst, src, true) {
			return true
		}
	}
	return dst.IsInterface() && typecheck.Implements(src, dst)
}

func logosIRReflectConvertibleTo(dst, src *types.Type) bool {
	dst = logosFormalType(dst)
	src = logosFormalType(src)
	switch {
	case src.IsInteger():
		if dst.IsInteger() || dst.IsFloat() || dst.IsString() {
			return true
		}
	case src.IsFloat():
		if dst.IsInteger() || dst.IsFloat() {
			return true
		}
	case src.IsComplex():
		if dst.IsComplex() {
			return true
		}
	case src.IsString():
		if dst.IsSlice() {
			ek := dst.Elem().Kind()
			if ek == types.TUINT8 || ek == types.TINT32 {
				return true
			}
		}
	case src.IsSlice():
		if dst.IsString() {
			ek := src.Elem().Kind()
			if ek == types.TUINT8 || ek == types.TINT32 {
				return true
			}
		}
		if dst.IsPtr() && dst.Elem().IsArray() && types.Identical(logosFormalType(src.Elem()), logosFormalType(dst.Elem().Elem())) {
			return true
		}
		if dst.IsArray() && types.Identical(logosFormalType(src.Elem()), logosFormalType(dst.Elem())) {
			return true
		}
	case src.Kind() == types.TCHAN:
		if logosIRSpecialChanAssignable(dst, src) {
			return true
		}
	}
	if logosIRReflectUnderlyingIdentical(dst, src, false) {
		return true
	}
	if dst.IsPtr() && !logosIRHasName(dst) && src.IsPtr() && !logosIRHasName(src) &&
		logosIRReflectUnderlyingIdentical(dst.Elem(), src.Elem(), false) {
		return true
	}
	return dst.IsInterface() && typecheck.Implements(src, dst)
}

func logosIsZeroIsValueEq(t *types.Type) bool {
	if t == nil || t.HasShape() || !types.IsComparable(t) {
		return false
	}
	switch t.Kind() {
	case types.TBOOL,
		types.TINT, types.TINT8, types.TINT16, types.TINT32, types.TINT64,
		types.TUINT, types.TUINT8, types.TUINT16, types.TUINT32, types.TUINT64, types.TUINTPTR,
		types.TSTRING,
		types.TPTR, types.TUNSAFEPTR, types.TCHAN:
		return true
	case types.TARRAY:
		if t.NumElem() == 0 {
			return true
		}
		return logosIsZeroIsValueEq(t.Elem())
	case types.TSTRUCT:
		for _, f := range t.Fields() {
			if !logosIsZeroIsValueEq(f.Type) {
				return false
			}
		}
		return true
	}
	return false
}

func logosUnboxConcreteIfaceInit(arg ir.Node) (ir.Node, ir.Nodes, bool) {
	var init ir.Nodes
	for arg != nil && arg.Op() == ir.OCONVNOP {
		init.Append(arg.Init()...)
		arg = arg.(*ir.ConvExpr).X
	}
	conv, ok := arg.(*ir.ConvExpr)
	if !ok || conv.Op() != ir.OCONVIFACE || conv.X == nil {
		return nil, nil, false
	}
	t := conv.X.Type()
	if t == nil || t.IsInterface() || t.HasShape() || t.IsUntyped() {
		return nil, nil, false
	}
	init.Append(conv.Init()...)
	return conv.X, init, true
}

func logosUnboxConcreteIfaceWithEffects(arg ir.Node) (ir.Node, []logosReflectEffect, bool) {
	inner, init, ok := logosUnboxConcreteIfaceInit(arg)
	if !ok {
		return nil, nil, false
	}
	var effects []logosReflectEffect
	logosAppendStmtsEffects(&effects, init)
	return inner, effects, true
}

func logosTypeFromTypeForCall(call *ir.CallExpr) *types.Type {
	if call == nil || call.Fun == nil {
		return nil
	}
	fn := ir.StaticCalleeName(call.Fun)
	if fn == nil || fn.Sym() == nil || fn.Sym().Pkg == nil || fn.Sym().Pkg.Path != "reflect" {
		return nil
	}
	name := fn.Sym().Name
	if name != "TypeFor" && !strings.HasPrefix(name, "TypeFor[") {
		return nil
	}
	if len(call.Args) != 1 {
		return nil
	}
	return logosTypeFromDictArg(call.Args[0])
}

func logosTypeFromInlinedTypeFor(inl *ir.InlinedCallExpr) *types.Type {
	if inl == nil || base.Ctxt == nil || len(inl.ReturnVars) != 1 || inl.ReturnVars[0] == nil {
		return nil
	}
	pos := base.Ctxt.PosTable.Pos(inl.ReturnVars[0].Pos())
	if pos.Base() == nil {
		return nil
	}
	// Verify inl itself is an inlined reflect.TypeFor / internal/abi.TypeFor
	// call before reading its dictionary, so an inlined user helper that
	// conditionally calls reflect.TypeFor is never misfolded or stripped of
	// side effects.
	idx := pos.Base().InliningIndex()
	if idx < 0 {
		return nil
	}
	inlFn := obj.TrimInlineHash(base.Ctxt.InlTree.InlinedFunction(idx).Name)
	inlBase, _, _ := strings.Cut(inlFn, "[")
	if inlBase != "reflect.TypeFor" && inlBase != "internal/abi.TypeFor" {
		return nil
	}
	var found *types.Type
	for _, list := range []ir.Nodes{inl.Init(), inl.Body} {
		for _, st := range list {
			ir.Visit(st, func(n ir.Node) {
				if found != nil {
					return
				}
				if addr, ok := n.(*ir.AddrExpr); ok {
					if nm, ok := addr.X.(*ir.Name); ok && nm.Sym() != nil && strings.Contains(nm.Sym().Name, ".TypeFor[") {
						found = logosTypeFromDictName(nm)
					}
				}
			})
			if found != nil {
				return found
			}
		}
	}
	return nil
}

func logosTypeFromDictArg(arg ir.Node) *types.Type {
	arg = logosPeelConvNop(arg)
	addr, ok := arg.(*ir.AddrExpr)
	if !ok {
		return nil
	}
	nm, ok := addr.X.(*ir.Name)
	if !ok {
		return nil
	}
	return logosTypeFromDictName(nm)
}

func logosTypeFromDictName(nm *ir.Name) *types.Type {
	if nm == nil || nm.Sym() == nil {
		return nil
	}
	lsym := nm.Linksym()
	if lsym == nil {
		return nil
	}
	for _, r := range lsym.R {
		if r.Sym == nil {
			continue
		}
		// reflect..dict.TypeFor[T] points to internal/abi..dict.TypeFor[T],
		// whose rtypes[0] points to TypeLinksym(*T).
		for _, r2 := range r.Sym.R {
			if r2.Sym == nil || r2.Sym.TypeInfo() == nil {
				continue
			}
			if pt, ok := r2.Sym.TypeInfo().Type.(*types.Type); ok && pt != nil && pt.IsPtr() && !pt.Elem().HasShape() {
				return pt.Elem()
			}
		}
		if r.Sym.TypeInfo() != nil {
			if t, ok := r.Sym.TypeInfo().Type.(*types.Type); ok && t != nil && !t.HasShape() {
				return t
			}
		}
	}
	return nil
}

func logosIsReflectPkgFunc(call *ir.CallExpr, want string) bool {
	if call == nil || call.Fun == nil {
		return false
	}
	fn := ir.StaticCalleeName(call.Fun)
	if fn == nil || fn.Sym() == nil || fn.Sym().Pkg == nil || fn.Sym().Pkg.Path != "reflect" {
		return false
	}
	return fn.Sym().Name == want
}

func logosReflectMethodCall(call *ir.CallExpr, recvTypeName string) (recv ir.Node, method string, args []ir.Node, ok bool) {
	if call == nil || call.Fun == nil {
		return nil, "", nil, false
	}
	dot, isDot := call.Fun.(*ir.SelectorExpr)
	if !isDot || dot.Sel == nil || dot.X == nil {
		return nil, "", nil, false
	}
	checkRecvType := func(rt *types.Type) bool {
		if rt == nil {
			return false
		}
		if rt.IsPtr() {
			rt = rt.Elem()
		}
		return isReflectType(rt, recvTypeName)
	}
	switch dot.Op() {
	case ir.ODOTMETH, ir.ODOTINTER:
		if checkRecvType(dot.X.Type()) {
			return dot.X, dot.Sel.Name, call.Args, true
		}
	case ir.OMETHEXPR:
		if len(call.Args) >= 1 && checkRecvType(dot.X.Type()) {
			return call.Args[0], dot.Sel.Name, call.Args[1:], true
		}
	}
	return nil, "", nil, false
}

func logosReflectTypeMethodCall(call *ir.CallExpr) (recv ir.Node, method string, args []ir.Node, ok bool) {
	if recv, method, args, ok := logosReflectMethodCall(call, "Type"); ok {
		return recv, method, args, true
	}
	if recv, method, args, ok := logosReflectMethodCall(call, "rtype"); ok {
		return recv, method, args, true
	}
	return nil, "", nil, false
}

func logosFormalType(t *types.Type) *types.Type {
	switch t {
	case types.AnyType, types.ByteType, types.RuneType:
		return types.Types[t.Kind()]
	}
	return t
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

func logosReflectNumMethod(t *types.Type) int {
	if t.IsInterface() {
		types.CalcSize(t)
		n := 0
		for _, f := range t.AllMethods() {
			if f.Type.Kind() == types.TFUNC && f.Sym != nil {
				n++
			}
		}
		return n
	}
	return len(logosConcreteExportedMethods(t))
}

func logosConcreteExportedMethods(t *types.Type) []*types.Field {
	if t == nil || t.IsInterface() || t.HasShape() {
		return nil
	}
	mt := types.ReceiverBaseType(t)
	if mt == nil {
		return nil
	}
	typecheck.CalcMethods(mt)
	var out []*types.Field
	for _, f := range mt.AllMethods() {
		if f.Sym == nil || !f.IsMethod() || f.Nointerface() || !types.IsMethodApplicable(t, f) {
			continue
		}
		if types.IsExported(f.Sym.Name) {
			out = append(out, f)
		}
	}
	return out
}

// logosDeepEqualIsValueEq reports whether reflect.DeepEqual(a, b) is
// semantically identical to Go's built-in a == b for all values of concrete
// type t (no pointers, unsafe.Pointer, slices, maps, funcs, interfaces, or
// blank struct fields at any depth).
func logosDeepEqualIsValueEq(t *types.Type) bool {
	if t == nil || t.HasShape() || !types.IsComparable(t) {
		return false
	}
	switch t.Kind() {
	case types.TBOOL,
		types.TINT, types.TINT8, types.TINT16, types.TINT32, types.TINT64,
		types.TUINT, types.TUINT8, types.TUINT16, types.TUINT32, types.TUINT64, types.TUINTPTR,
		types.TFLOAT32, types.TFLOAT64,
		types.TCOMPLEX64, types.TCOMPLEX128,
		types.TSTRING,
		types.TCHAN:
		return true
	case types.TARRAY:
		if t.NumElem() == 0 {
			return true
		}
		return logosDeepEqualIsValueEq(t.Elem())
	case types.TSTRUCT:
		for _, f := range t.Fields() {
			if f.Sym == nil || f.Sym.IsBlank() || !logosDeepEqualIsValueEq(f.Type) {
				return false
			}
		}
		return true
	}
	return false
}

func logosPeelConvNop(n ir.Node) ir.Node {
	for n != nil && n.Op() == ir.OCONVNOP {
		n = n.(*ir.ConvExpr).X
	}
	return n
}

func logosPeelConvNopEffects(n ir.Node, effects *[]logosReflectEffect) ir.Node {
	for n != nil && n.Op() == ir.OCONVNOP {
		if effects != nil {
			logosAppendStmtsEffects(effects, n.Init())
		}
		n = n.(*ir.ConvExpr).X
	}
	return n
}

func logosAppendStmtsEffects(effects *[]logosReflectEffect, list ir.Nodes) {
	for _, st := range list {
		*effects = append(*effects, logosReflectEffect{stmt: st})
	}
}

func logosEffectsArePure(effects []logosReflectEffect) bool {
	for _, ef := range effects {
		if ef.stmt != nil {
			return false
		}
		if ef.expr != nil && !logosIsPureNoPanic(ef.expr) {
			return false
		}
	}
	return true
}

func logosEmitEffects(init *ir.Nodes, pos src.XPos, effects []logosReflectEffect, editStmt, editChild func(ir.Node) ir.Node) {
	for _, ef := range effects {
		if ef.stmt != nil {
			st := ef.stmt
			if editChild != nil && editStmt != nil {
				st = editStmt(st)
			}
			init.Append(st)
			continue
		}
		logosAppendSideEffect(init, pos, ef.expr, editChild)
	}
}

func logosConstStringWithInit(n ir.Node) (string, ir.Nodes, bool) {
	var init ir.Nodes
	for n != nil && n.Op() == ir.OCONVNOP {
		init.Append(n.Init()...)
		n = n.(*ir.ConvExpr).X
	}
	if n != nil && ir.IsConst(n, constant.String) {
		init.Append(n.Init()...)
		return constant.StringVal(n.Val()), init, true
	}
	return "", nil, false
}

func logosConstString(n ir.Node) (string, bool) {
	s, _, ok := logosConstStringWithInit(n)
	return s, ok
}

func logosConstIntWithInit(n ir.Node) (int64, ir.Nodes, bool) {
	var init ir.Nodes
	for n != nil && n.Op() == ir.OCONVNOP {
		init.Append(n.Init()...)
		n = n.(*ir.ConvExpr).X
	}
	if n != nil && ir.IsSmallIntConst(n) {
		init.Append(n.Init()...)
		return ir.Int64Val(n), init, true
	}
	return 0, nil, false
}

func logosConstInt64FullWithInit(n ir.Node) (int64, ir.Nodes, bool) {
	var init ir.Nodes
	for n != nil && n.Op() == ir.OCONVNOP {
		init.Append(n.Init()...)
		n = n.(*ir.ConvExpr).X
	}
	if n != nil && ir.IsConst(n, constant.Int) {
		if v, ok := constant.Int64Val(n.Val()); ok {
			init.Append(n.Init()...)
			return v, init, true
		}
	}
	return 0, nil, false
}

func logosConstUint64FullWithInit(n ir.Node) (uint64, ir.Nodes, bool) {
	var init ir.Nodes
	for n != nil && n.Op() == ir.OCONVNOP {
		init.Append(n.Init()...)
		n = n.(*ir.ConvExpr).X
	}
	if n != nil && ir.IsConst(n, constant.Int) {
		if v, ok := constant.Uint64Val(n.Val()); ok {
			init.Append(n.Init()...)
			return v, init, true
		}
	}
	return 0, nil, false
}

func logosConstFloat64WithInit(n ir.Node) (float64, ir.Nodes, bool) {
	var init ir.Nodes
	for n != nil && n.Op() == ir.OCONVNOP {
		init.Append(n.Init()...)
		n = n.(*ir.ConvExpr).X
	}
	if n != nil && (ir.IsConst(n, constant.Float) || ir.IsConst(n, constant.Int)) {
		if f, _ := constant.Float64Val(n.Val()); !math.IsNaN(f) {
			init.Append(n.Init()...)
			return f, init, true
		}
	}
	return 0, nil, false
}

func logosConstInt(n ir.Node) (int64, bool) {
	v, _, ok := logosConstIntWithInit(n)
	return v, ok
}

func logosTypedConst(pos src.XPos, typ *types.Type, val constant.Value) ir.Node {
	lit := ir.NewBasicLit(pos, typ, val)
	return typecheck.Expr(lit)
}

func logosIsPureNoPanic(n ir.Node) bool {
	if n == nil {
		return true
	}
	if len(n.Init()) > 0 {
		return false
	}
	switch n := n.(type) {
	case *ir.Name:
		return n.Class == ir.PAUTO || n.Class == ir.PPARAM || n.Class == ir.PPARAMOUT || n.Class == ir.PEXTERN || n.Class == ir.PFUNC
	case *ir.BasicLit, *ir.NilExpr:
		return true
	case *ir.ConvExpr:
		if n.Op() == ir.OCONVNOP || n.Op() == ir.OCONV {
			return logosIsPureNoPanic(n.X)
		}
	case *ir.AddrExpr:
		if nm, ok := n.X.(*ir.Name); ok {
			return logosIsPureNoPanic(nm)
		}
		if sel, ok := n.X.(*ir.SelectorExpr); ok {
			return logosIsPureNoPanic(sel)
		}
	case *ir.SelectorExpr:
		if n.Op() == ir.ODOT && n.X != nil && n.X.Type() != nil && !n.X.Type().IsPtr() && !n.X.Type().IsInterface() {
			return logosIsPureNoPanic(n.X)
		}
	case *ir.CompLitExpr:
		if (n.Op() == ir.OMAPLIT || (n.Type() != nil && n.Type().IsMap())) && len(n.List) > 0 {
			return false
		}
		for _, el := range n.List {
			v := el
			if kv, ok := el.(*ir.StructKeyExpr); ok {
				v = kv.Value
			} else if kv, ok := el.(*ir.KeyExpr); ok {
				if !logosIsPureNoPanic(kv.Key) {
					return false
				}
				v = kv.Value
			}
			if !logosIsPureNoPanic(v) {
				return false
			}
		}
		return true
	}
	return false
}

func logosAppendSideEffect(init *ir.Nodes, pos src.XPos, se ir.Node, editChild func(ir.Node) ir.Node) {
	if se == nil || logosIsPureNoPanic(se) {
		return
	}
	if editChild != nil {
		se = editChild(se)
	}
	init.Append(typecheck.Stmt(ir.NewAssignStmt(pos, ir.BlankNode, se)))
}

// logosIndexedMethodName resolves reflect.Type.Method(constIdx) or
// reflect.Value.Method(constIdx) to the exact method name when the receiver
// type and constant method index are statically known, allowing usemethod and
// classifyCallReceiver to emit R_USENAMEDMETHOD instead of AttrReflectMethod.
func logosIndexedMethodName(call *ir.CallExpr) (string, bool) {
	if !logosReflectOptActive() || call == nil {
		return "", false
	}
	if name, ok := staticMethodName(call); ok {
		return name, true
	}
	dot, ok := call.Fun.(*ir.SelectorExpr)
	if !ok || dot.Sel == nil || dot.Sel.Name != "Method" {
		return "", false
	}
	var recv, idxArg ir.Node
	switch dot.Op() {
	case ir.ODOTINTER, ir.ODOTMETH:
		if len(call.Args) != 1 {
			return "", false
		}
		recv, idxArg = dot.X, call.Args[0]
	case ir.OMETHEXPR:
		if len(call.Args) != 2 {
			return "", false
		}
		recv, idxArg = call.Args[0], call.Args[1]
	default:
		return "", false
	}
	if recv != nil && isReflectType(recv.Type(), "Type") && !standardReflectType(recv, call, 0) {
		return "", false
	}
	idx, ok := logosConstInt(idxArg)
	if !ok || idx < 0 {
		return "", false
	}
	t := logosResolveMethodLookupReceiverType(recv, call)
	if t == nil || t.HasShape() {
		return "", false
	}
	if t.IsInterface() {
		types.CalcSize(t)
		var ims []*types.Field
		for _, f := range t.AllMethods() {
			if f.Type.Kind() == types.TFUNC && f.Sym != nil {
				ims = append(ims, f)
			}
		}
		if idx >= int64(len(ims)) {
			return "", false
		}
		return ims[idx].Sym.Name, true
	}
	ms := logosConcreteExportedMethods(t)
	if idx >= int64(len(ms)) {
		return "", false
	}
	return ms[idx].Sym.Name, true
}

func logosPeelReflectRecv(n ir.Node) ir.Node {
	for n != nil {
		if n.Op() == ir.OCONVNOP {
			n = n.(*ir.ConvExpr).X
			continue
		}
		if ta, ok := n.(*ir.TypeAssertExpr); ok && ta.X != nil && ta.Type() != nil && ta.Type().IsPtr() && isReflectType(ta.Type().Elem(), "rtype") {
			n = ta.X
			continue
		}
		break
	}
	return n
}

func logosInlinedTypeForType(recv *ir.Name, at ir.Node) *types.Type {
	if recv == nil || !recv.InlFormal() || base.Ctxt == nil || ir.CurFunc == nil {
		return nil
	}
	pos := base.Ctxt.PosTable.Pos(recv.Pos())
	if pos.Base() == nil {
		return nil
	}
	idx := pos.Base().InliningIndex()
	if idx < 0 {
		return nil
	}
	inlBase, _, _ := strings.Cut(obj.TrimInlineHash(base.Ctxt.InlTree.InlinedFunction(idx).Name), "[")
	if inlBase != "reflect.TypeFor" && inlBase != "internal/abi.TypeFor" {
		return nil
	}
	for _, param := range ir.CurFunc.Dcl {
		if !param.InlFormal() {
			continue
		}
		ppos := base.Ctxt.PosTable.Pos(param.Pos())
		if ppos.Base() == nil || ppos.Base().InliningIndex() != idx {
			continue
		}
		if as2, ok := param.Defn.(*ir.AssignListStmt); ok {
			for i, l := range as2.Lhs {
				if l == param && i < len(as2.Rhs) {
					if t := logosTypeFromDictArg(as2.Rhs[i]); t != nil {
						return logosFormalType(t)
					}
				}
			}
		}
		if as, ok := param.Defn.(*ir.AssignStmt); ok && as.X == param && as.Y != nil {
			if t := logosTypeFromDictArg(as.Y); t != nil {
				return logosFormalType(t)
			}
		}
		if rhs, _ := findAssignRHS(param, at); rhs != nil {
			if t := logosTypeFromDictArg(rhs); t != nil {
				return logosFormalType(t)
			}
		}
	}
	return nil
}

func logosResolveMethodLookupReceiverType(recv, at ir.Node) *types.Type {
	return logosResolveMethodLookupReceiverDepth(recv, at, 0)
}

func logosResolveMethodLookupReceiverDepth(recv, at ir.Node, depth int) *types.Type {
	if recv == nil || depth > 8 {
		return nil
	}
	recv = logosPeelReflectRecv(recv)
	// Value receiver: reflect.ValueOf(concrete) or local assigned from it.
	if arg, _ := valueOfArgument(recv, at); arg != nil {
		if t := valueOfConcreteType(arg); t != nil && !t.IsInterface() && !t.HasShape() {
			return logosFormalType(t)
		}
	}
	if t, _, ok := logosResolveReflectTypeExpr(recv, nil); ok {
		return t
	}
	if nm, ok := recv.(*ir.Name); ok {
		if t := logosInlinedTypeForType(nm, at); t != nil {
			return t
		}
		if nm.Class == ir.PAUTO && !nm.Addrtaken() && !nm.IsClosureVar() {
			if ir.IsAutoTmp(nm) {
				if as, ok := nm.Defn.(*ir.AssignStmt); ok && as.X == nm && as.Y != nil {
					if t := logosResolveMethodLookupReceiverDepth(as.Y, as, depth+1); t != nil {
						return t
					}
				}
			}
			if rhs, assign := findAssignRHS(nm, at); rhs != nil {
				return logosResolveMethodLookupReceiverDepth(rhs, assign, depth+1)
			}
		}
	}
	return nil
}

// logosSingleMethodLookupResult handles single-value assignments `m := t.Method(constIdx)`
// (reflect.Type.Method returns a single reflect.Method, unlike MethodByName's
// 2-tuple) so m.Func.Call(...) does not trigger AttrReflectMethod.
func logosSingleMethodLookupResult(as *ir.AssignStmt) (*ir.Name, string, bool) {
	if !logosReflectOptActive() || as == nil || as.Op() != ir.OAS || as.Y == nil {
		return nil, "", false
	}
	m, ok := as.X.(*ir.Name)
	if !ok || m.Class != ir.PAUTO || m.Addrtaken() || !isReflectType(m.Type(), "Method") {
		return nil, "", false
	}
	name, ok := logosTypeIndexedMethodExprName(as.Y, as)
	if !ok || isInvokingMethodName(name) {
		return nil, "", false
	}
	return m, name, true
}

func logosTypeIndexedMethodExprName(x, at ir.Node) (string, bool) {
	if !logosReflectOptActive() || x == nil || !isReflectType(x.Type(), "Method") {
		return "", false
	}
	x = logosPeelConvNop(x)
	if tmp, ok := x.(*ir.Name); ok && ir.IsAutoTmp(tmp) {
		if def, ok := tmp.Defn.(*ir.AssignStmt); ok && def.X == tmp && def.Y != nil {
			x = logosPeelConvNop(def.Y)
		} else if rhs, _ := findAssignRHS(tmp, at); rhs != nil {
			x = logosPeelConvNop(rhs)
		}
	}
	call, ok := x.(*ir.CallExpr)
	if !ok {
		return "", false
	}
	return logosIndexedMethodName(call)
}

func logosDirectTypeIndexedMethodLookup(x, at ir.Node) bool {
	name, ok := logosTypeIndexedMethodExprName(x, at)
	return ok && !isInvokingMethodName(name)
}

func logosFixedIndexedMethodLookup(x ir.Node) bool {
	if !logosReflectOptActive() {
		return false
	}
	call, ok := x.(*ir.CallExpr)
	if !ok {
		return false
	}
	name, ok := logosIndexedMethodName(call)
	if !ok {
		return false
	}
	if isInvokingMethodName(name) {
		return len(call.Args) == 2 && unrelatedMethodsLookup(call, name)
	}
	return true
}

func logosMarkUnusedReflectSym(_ *obj.LSym) {}
