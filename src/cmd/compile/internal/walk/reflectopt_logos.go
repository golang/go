// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package walk

import (
	"go/constant"
	"reflect"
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

type logosStaticReflectLocal struct {
	def     *ir.AssignStmt
	typ     *types.Type
	isValue bool
	effects []logosReflectEffect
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
		if as, ok := n.(*ir.AssignStmt); ok && as.Op() == ir.OAS && as.Def {
			if nm, ok := as.X.(*ir.Name); ok && pass.locals[nm] != nil && pass.locals[nm].def == as {
				// Keep candidate local definitions intact until all uses are
				// folded; unused definitions are stripped below.
				return n
			}
		}
		switch s := n.(type) {
		case *ir.CallExpr:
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
		if as, ok := n.(*ir.AssignStmt); ok && as.Op() == ir.OAS && as.Def {
			if nm, ok := as.X.(*ir.Name); ok && pass.locals[nm] != nil && pass.locals[nm].def == as {
				for _, st := range as.Init() {
					countReads(st, owner)
				}
				countReads(as.Y, nm)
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
		if info := pass.locals[nm]; info != nil && info.def != nil && reads[nm] == 0 {
			queue = append(queue, nm)
		}
	}
	for head := 0; head < len(queue); head++ {
		nm := queue[head]
		info := pass.locals[nm]
		if eliminated[nm] || reads[nm] != 0 || info == nil || info.def == nil {
			continue
		}
		eliminated[nm] = true
		deps := defYDeps[nm]
		defYDeps[nm] = nil
		for _, dep := range deps {
			reads[dep]--
		}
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
		for _, dep := range deps {
			if !eliminated[dep] && reads[dep] == 0 {
				if dinfo := pass.locals[dep]; dinfo != nil && dinfo.def != nil {
					queue = append(queue, dep)
				}
			}
		}
	}
	for _, nm := range pass.localOrder {
		if !eliminated[nm] {
			if info := pass.locals[nm]; info != nil && info.def != nil {
				editStmts(info.def.Init())
				info.def.Y = editExpr(info.def.Y)
			}
		}
	}
}

func logosCollectStaticReflectLocals(fn *ir.Func) (map[*ir.Name]*logosStaticReflectLocal, []*ir.Name) {
	hasGoto := false
	assignCount := make(map[*ir.Name]int)
	defs := make(map[*ir.Name]*ir.AssignStmt)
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
	ir.Visit(fn, func(n ir.Node) {
		switch s := n.(type) {
		case *ir.BranchStmt:
			if s.Op() == ir.OGOTO {
				hasGoto = true
			}
		case *ir.AssignStmt:
			noteTarget(s.X)
			if s.Op() == ir.OAS && s.Def {
				if nm, ok := s.X.(*ir.Name); ok && nm.Class == ir.PAUTO && nm.Curfn == fn && !nm.Addrtaken() && !nm.IsClosureVar() && !nm.Byval() {
					if _, exists := defs[nm]; !exists {
						defOrder = append(defOrder, nm)
					}
					defs[nm] = s
				}
			}
		case *ir.AssignListStmt:
			for _, l := range s.Lhs {
				noteTarget(l)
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
	if hasGoto || len(defs) == 0 {
		return nil, nil
	}

	// Sort candidate definitions in dependency post-order iteratively so linear
	// chains (t0 -> t1 -> ... -> tn) resolve in one O(N) pass without deep
	// recursion or quadratic map rescans.
	type dfsFrame struct {
		nm   *ir.Name
		deps []*ir.Name
		idx  int
	}
	state := make(map[*ir.Name]uint8, len(defs))
	topo := make([]*ir.Name, 0, len(defOrder))
	var stack []dfsFrame
	for _, root := range defOrder {
		if state[root] != 0 {
			continue
		}
		def := defs[root]
		if def == nil || assignCount[root] != 1 || def.Y == nil {
			state[root] = 2
			continue
		}
		state[root] = 1
		var rootDeps []*ir.Name
		ir.Visit(def.Y, func(n ir.Node) {
			if dep, ok := n.(*ir.Name); ok && defs[dep] != nil && state[dep] == 0 {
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
				ddef := defs[dep]
				if ddef == nil || assignCount[dep] != 1 || ddef.Y == nil {
					state[dep] = 2
					continue
				}
				state[dep] = 1
				var ddeps []*ir.Name
				ir.Visit(ddef.Y, func(n ir.Node) {
					if nextDep, ok := n.(*ir.Name); ok && defs[nextDep] != nil && state[nextDep] == 0 {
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
	for _, nm := range topo {
		def := defs[nm]
		if t, effects, ok := logosResolveReflectTypeExpr(def.Y, out); ok {
			if out == nil {
				out = make(map[*ir.Name]*logosStaticReflectLocal)
			}
			out[nm] = &logosStaticReflectLocal{def: def, typ: t, isValue: false, effects: effects}
			keptOrder = append(keptOrder, nm)
			continue
		}
		if t, inner, ok := logosResolveConcreteValueOf(def.Y); ok {
			if out == nil {
				out = make(map[*ir.Name]*logosStaticReflectLocal)
			}
			out[nm] = &logosStaticReflectLocal{def: def, typ: t, isValue: true, effects: []logosReflectEffect{{expr: inner}}}
			keptOrder = append(keptOrder, nm)
		}
	}
	return out, keptOrder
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
	case *ir.CallExpr:
		return p.tryFoldCall(n, editChild)
	}
	return nil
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

	// Pattern 3: reflect.ValueOf(x).Interface().(T) -> x
	if t, inner, ok := logosResolveConcreteValueOf(recv); ok && types.Identical(logosFormalType(t), logosFormalType(target)) {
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
	f, effects, ok := logosResolveStructFieldExpr(sel.X, p.locals)
	if !ok {
		return nil
	}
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

	// StructTag.Get(constKey) on a static StructField.Tag or constant StructTag.
	if recv, mname, args, ok := logosReflectMethodCall(call, "StructTag"); ok && (mname == "Get" || mname == "Lookup") && len(args) == 1 {
		if key, keyInit, ok := logosConstStringWithInit(args[0]); ok {
			if tagStr, recvEffects, ok := logosResolveStructTag(recv, p.locals); ok && mname == "Get" {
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
		if f, effects, ok := logosResolveStructFieldExpr(recv, p.locals); ok && f.Sym != nil {
			var init ir.Nodes
			init.Append(call.Init()...)
			logosEmitEffects(&init, pos, effects, p.editStmt, editChild)
			return ir.InitExpr(init, logosTypedConst(pos, call.Type(), constant.MakeBool(types.IsExported(f.Sym.Name))))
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

	// Methods on reflect.Value (inline reflect.ValueOf(concrete) or tracked local).
	if recv, mname, args, ok := logosReflectMethodCall(call, "Value"); ok && len(args) == 0 {
		if repl := p.tryFoldReflectValueMethod(call, recv, mname, editChild); repl != nil {
			return repl
		}
	}

	return nil
}

func (p *logosReflectOptPass) evalReflectTypeQuery(t *types.Type, mname string, args []ir.Node) (constant.Value, []logosReflectEffect, bool) {
	t = logosFormalType(t)
	if t == nil || t.HasShape() {
		return nil, nil, false
	}
	if len(args) == 1 && mname == "Implements" {
		ut, argEffects, ok := logosResolveReflectTypeExpr(args[0], p.locals)
		if !ok || ut == nil || ut.HasShape() || !ut.IsInterface() {
			return nil, nil, false
		}
		if t.Underlying() == nil || ut.Underlying() == nil {
			return nil, nil, false
		}
		return constant.MakeBool(typecheck.Implements(t, ut)), argEffects, true
	}
	if len(args) != 0 {
		return nil, nil, false
	}
	switch mname {
	case "Kind":
		return constant.MakeUint64(uint64(reflectdata.ABIKindOfType(t))), nil, true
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
		t       *types.Type
		inner   ir.Node
		inlineV bool
		recvEff []logosReflectEffect
	)
	if ct, inExpr, ok := logosResolveConcreteValueOf(recv); ok {
		t = logosFormalType(ct)
		inner = inExpr
		inlineV = true
	} else if nm, ok := logosPeelConvNopEffects(recv, &recvEff).(*ir.Name); ok && p.locals[nm] != nil && p.locals[nm].isValue {
		t = logosFormalType(p.locals[nm].typ)
	}
	if t == nil || t.HasShape() {
		return nil
	}

	var init ir.Nodes
	init.Append(call.Init()...)
	logosEmitEffects(&init, pos, recvEff, p.editStmt, editChild)

	// Type-only metadata queries on reflect.Value (including interface-typed
	// struct fields reached via Value.Field/FieldByName).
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
	case "CanAddr", "CanSet":
		val = constant.MakeBool(false)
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
		if inlineV {
			logosAppendSideEffect(&init, pos, inner, editChild)
		}
		return ir.InitExpr(init, logosTypedConst(pos, call.Type(), val))
	}

	// Direct value extractions on inline reflect.ValueOf(x).<Method>().
	if !inlineV || inner == nil {
		return nil
	}
	if editChild != nil {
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
		if info := locals[e]; info != nil && !info.isValue && info.typ != nil && !info.typ.HasShape() {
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
			if f, sub, ok := logosResolveStructFieldDepth(e.X, locals, depth+1); ok && f.Type != nil && !f.Type.HasShape() {
				logosAppendStmtsEffects(&effects, e.Init())
				effects = append(effects, sub...)
				return logosFormalType(f.Type), effects, true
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
		if recv, mname, args, ok := logosReflectMethodCall(e, "Value"); ok && mname == "Type" && len(args) == 0 {
			if t, inner, ok := logosResolveConcreteValueOf(recv); ok {
				effects = append(effects, logosReflectEffect{expr: inner})
				return logosFormalType(t), effects, true
			}
			var recvEff []logosReflectEffect
			if nm, ok := logosPeelConvNopEffects(recv, &recvEff).(*ir.Name); ok && locals[nm] != nil && locals[nm].isValue {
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

func logosResolveStructFieldExpr(expr ir.Node, locals map[*ir.Name]*logosStaticReflectLocal) (*types.Field, []logosReflectEffect, bool) {
	return logosResolveStructFieldDepth(expr, locals, 0)
}

func logosResolveStructFieldDepth(expr ir.Node, locals map[*ir.Name]*logosStaticReflectLocal, depth int) (*types.Field, []logosReflectEffect, bool) {
	if expr == nil || depth > 8 {
		return nil, nil, false
	}
	var effects []logosReflectEffect
	call, ok := logosPeelConvNopEffects(expr, &effects).(*ir.CallExpr)
	if !ok {
		return nil, nil, false
	}
	recv, mname, args, ok := logosReflectTypeMethodCall(call)
	if !ok || mname != "Field" || len(args) != 1 {
		return nil, nil, false
	}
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
	return t.Field(int(idx)), effects, true
}

func logosResolveStructTag(expr ir.Node, locals map[*ir.Name]*logosStaticReflectLocal) (string, []logosReflectEffect, bool) {
	var effects []logosReflectEffect
	expr = logosPeelConvNopEffects(expr, &effects)
	if s, sInit, ok := logosConstStringWithInit(expr); ok {
		logosAppendStmtsEffects(&effects, sInit)
		return s, effects, true
	}
	if sel, ok := expr.(*ir.SelectorExpr); ok && sel.Op() == ir.ODOT && sel.Sel.Name == "Tag" {
		if f, fieldEffects, ok := logosResolveStructFieldExpr(sel.X, locals); ok {
			logosAppendStmtsEffects(&effects, sel.Init())
			effects = append(effects, fieldEffects...)
			return f.Note, effects, true
		}
	}
	return "", nil, false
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
