// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package walk

import (
	"go/constant"
	"strings"

	"cmd/compile/internal/base"
	"cmd/compile/internal/ir"
	"cmd/compile/internal/typecheck"
	"cmd/compile/internal/types"
	"cmd/internal/obj"
)

func isMethodsIteratorBody(fn *ir.Func) bool {
	if sym := fn.Sym(); sym != nil {
		name := obj.TrimInlineHash(types.ReflectSymName(sym))
		if strings.HasPrefix(name, "(*rtype).Methods.func") || strings.HasPrefix(name, "Value.Methods.func") {
			return true
		}
	}
	parent := fn.ClosureParent
	if parent == nil {
		return false
	}
	switch types.ReflectSymName(parent.Sym()) {
	case "(*rtype).Methods", "Value.Methods":
		return true
	}
	return false
}

func callsMethodsIterator(t *types.Type) bool {
	return t.Kind() == types.TFUNC && (isMethodsIterator(t) || t.NumResults() == 1 && isMethodsIterator(t.Result(0).Type))
}

func isMethodsIterator(t *types.Type) bool {
	p, ok := yieldParams(t)
	return ok && (len(p) == 1 || len(p) == 2 && isReflectType(p[1].Type, "Value")) && isReflectType(p[0].Type, "Method")
}

// yieldParams returns the parameters of yield when t has the form
// func(yield func(...) bool).
func yieldParams(t *types.Type) ([]*types.Field, bool) {
	if t.Kind() != types.TFUNC || t.NumParams() != 1 || t.NumResults() != 0 {
		return nil, false
	}
	yield := t.Param(0).Type
	if yield.Kind() != types.TFUNC || yield.NumResults() != 1 || yield.Result(0).Type.Kind() != types.TBOOL {
		return nil, false
	}
	return yield.Params(), true
}

// isReflectType reports whether t is the reflect type name or a generic
// shape that can stand for it in an instantiated body.
func isReflectType(t *types.Type, name string) bool {
	if !t.IsShape() {
		s := t.Sym()
		return s != nil && types.ReflectSymName(s) == name
	}
	if !t.IsStruct() {
		return false
	}
	switch name {
	case "Method":
		return t.NumFields() == 5 && isReflectType(t.Field(2).Type, "Type") && isReflectType(t.Field(3).Type, "Value")
	case "Value":
		if t.NumFields() != 3 {
			return false
		}
		s := t.Field(2).Type.Sym()
		return s != nil && types.ReflectSymName(s) == "flag"
	}
	return false
}

// reflectValueMethod returns the reflect.Value method, Call, Seq or Seq2,
// that invokes its receiver and has signature t once skip leading
// parameters are dropped, or "" if there is none.
func reflectValueMethod(t *types.Type, skip int) string {
	if t.Kind() != types.TFUNC || t.NumResults() != 1 {
		return ""
	}
	r := t.Result(0).Type
	switch t.NumParams() - skip {
	case 0:
		return valueIteratorMethod(r)
	case 1:
		if isValueSlice(t.Param(skip).Type) && isValueSlice(r) {
			return "Call"
		}
	}
	return ""
}

// valueIteratorMethod returns "Seq" or "Seq2" when t is the iterator
// type returned by the reflect.Value method of that name.
func valueIteratorMethod(t *types.Type) string {
	p, ok := yieldParams(t)
	if !ok {
		return ""
	}
	for _, f := range p {
		if !isReflectType(f.Type, "Value") {
			return ""
		}
	}
	switch len(p) {
	case 1:
		return "Seq"
	case 2:
		return "Seq2"
	}
	return ""
}

func isValueSlice(t *types.Type) bool {
	return t.Kind() == types.TSLICE && isReflectType(t.Elem(), "Value")
}

func isValueLookupExpr(t *types.Type) bool {
	if t.Kind() != types.TFUNC || t.NumParams() != 2 || t.NumResults() != 1 || !isReflectType(t.Result(0).Type, "Value") {
		return false
	}
	arg := t.Param(1).Type.Kind()
	if arg != types.TINT && arg != types.TSTRING {
		return false
	}
	recv := t.Param(0).Type
	if recv.IsPtr() {
		return recv.IsShape() || isReflectType(recv.Elem(), "Value")
	}
	return isReflectType(recv, "Value")
}

// isReflectInvoker reports whether a function of type t can be a
// reflect.Value Call, Seq or Seq2 method value or method expression,
// whose invocation runs a function held in a reflect.Value.
func isReflectInvoker(t *types.Type) bool {
	if reflectValueMethod(t, 0) != "" {
		return true
	}
	if t.Kind() != types.TFUNC || t.NumParams() == 0 {
		return false
	}
	recv := t.Param(0).Type
	if recv.IsPtr() {
		recv = recv.Elem()
	}
	return isReflectType(recv, "Value") && reflectValueMethod(t, 1) != ""
}

// markFuncValueCall marks the current function when it calls a Methods
// iterator directly, or calls a function value that may be a saved
// reflect.Value invoker. Static callees are compiled and marked on
// their own; reflect's own invokers are attributed to their callers.
func markFuncValueCall(n *ir.CallExpr) {
	t := n.Fun.Type()
	if isValueLookupExpr(t) {
		fn := ir.StaticCalleeName(n.Fun)
		if fn == nil {
			ir.CurFunc.LSym.Set(obj.AttrReflectMethod, true)
			return
		}
		switch types.ReflectSymName(fn.Sym()) {
		case "(*Value).Method", "(*Value).MethodByName", "Value.Method", "Value.MethodByName":
			ir.CurFunc.LSym.Set(obj.AttrReflectMethod, true)
			return
		}
	}
	if !isMethodsIterator(t) && (base.Ctxt.Pkgpath == "reflect" || ir.StaticCalleeName(n.Fun) != nil || !isReflectInvoker(t)) {
		return
	}
	ir.CurFunc.LSym.Set(obj.AttrReflectMethod, true)
}

func unrelatedMethodsLookup(call *ir.CallExpr, name string) bool {
	arg, _ := valueOfArgument(call.Args[0], call)
	typ := valueOfConcreteType(arg)
	if typ == nil || typ.IsInterface() || typ.HasShape() {
		return false
	}
	mt := types.ReceiverBaseType(typ)
	if mt == nil {
		return false
	}
	typecheck.CalcMethods(mt)
	for _, m := range mt.AllMethods() {
		if m.Sym == nil || !m.IsMethod() || !types.IsMethodApplicable(typ, m) {
			continue
		}
		if m.Sym.Name == name {
			switch name {
			case "Method", "MethodByName":
				return !isMethodLookup(name, m.Type)
			case "Methods":
				return !callsMethodsIterator(m.Type)
			}
			return reflectValueMethod(m.Type, 0) != name
		}
	}
	return false
}

func valueOfConcreteType(arg ir.Node) *types.Type {
	if arg == nil {
		return nil
	}
	switch arg.Op() {
	case ir.OCONVIFACE:
		return arg.(*ir.ConvExpr).X.Type()
	case ir.OMAKEFACE:
		addr, ok := arg.(*ir.BinaryExpr).X.(*ir.AddrExpr)
		if !ok {
			return nil
		}
		sym, ok := addr.X.(*ir.LinksymOffsetExpr)
		if !ok || sym.Linksym.TypeInfo() == nil {
			return nil
		}
		return sym.Linksym.TypeInfo().Type.(*types.Type)
	}
	return nil
}

// valueOfArgument returns the operand of the reflect.ValueOf call that
// produced expr and the node at which that operand was captured, so
// the operand's own definitions are resolved there rather than at at.
func valueOfArgument(expr, at ir.Node) (ir.Node, ir.Node) {
	for depth := 0; depth <= 4; depth++ {
		switch recv := expr.(type) {
		case *ir.CallExpr:
			if isValueOfCall(recv) && len(recv.Args) == 1 {
				return recv.Args[0], at
			}
			return nil, nil
		case *ir.Name:
			if recv.Class == ir.PAUTO && recv.Pos().IsKnown() {
				if arg, def := inlinedValueOfArgument(recv, at); arg != nil {
					return arg, def
				}
			}
			if !ir.IsAutoTmp(recv) {
				return nil, nil
			}
			expr, at = findAssignRHS(recv, at)
		default:
			return nil, nil
		}
	}
	return nil, nil
}

// inlinedValueOfArgument returns the operand stored in the formal of the
// inlined reflect.ValueOf call that produced recv, and the assignment
// that captured it. Walk replaces the formal's OAS2 definition, so the
// formal's reaching assignment is located in the current tree.
func inlinedValueOfArgument(recv *ir.Name, at ir.Node) (ir.Node, ir.Node) {
	pos := base.Ctxt.PosTable.Pos(recv.Pos())
	if pos.Base() == nil {
		return nil, nil
	}
	idx := pos.Base().InliningIndex()
	if idx < 0 || base.Ctxt.InlTree.InlinedFunction(idx).Name != "reflect.ValueOf" {
		return nil, nil
	}
	for _, param := range ir.CurFunc.Dcl {
		if !param.InlFormal() || !param.Type().IsEmptyInterface() || base.Ctxt.PosTable.Pos(param.Pos()).Base().InliningIndex() != idx {
			continue
		}
		return findAssignRHS(param, at)
	}
	return nil, nil
}

type recvClass int

const (
	recvUntraceable recvClass = iota
	recvIterator
	recvNonIterator
	recvLookup
)

// markReflectValueCall marks the current function when it calls
// reflect.Value's Call, Seq or Seq2, directly or through an interface,
// unless the receiver is known not to hold a Methods iterator.
func markReflectValueCall(n *ir.CallExpr) {
	if base.Ctxt.Pkgpath == "reflect" || isMethodsIteratorBody(ir.CurFunc) {
		return
	}
	dot, ok := n.Fun.(*ir.SelectorExpr)
	if !ok || dot.Selection == nil {
		return
	}
	name := reflectValueMethod(dot.Selection.Type, 0)
	if name == "" || name != dot.Sel.Name {
		return
	}
	if dot.Op() == ir.OMETHEXPR {
		recv := dot.X.Type()
		if recv.IsPtr() {
			recv = recv.Elem()
		}
		if !isReflectType(recv, "Value") {
			return
		}
		switch classifyCallReceiver(n.Args[0], n, 0) {
		case recvLookup, recvNonIterator:
			return
		}
	}
	ir.CurFunc.LSym.Set(obj.AttrReflectMethod, true)
}

// classifyCallReceiver classifies the reflect.Value expr as evaluated at
// at. A copied value is resolved at the node that captured it, so a
// later redefinition of its source does not change the result.
func classifyCallReceiver(expr ir.Node, at ir.Node, depth int) recvClass {
	if expr == nil || depth > 4 {
		return recvUntraceable
	}
	switch e := expr.(type) {
	case *ir.Name:
		if e.Class != ir.PAUTO || e.Addrtaken() || e.IsClosureVar() {
			return recvUntraceable
		}
		if rhs, assign := findAssignRHS(e, at); rhs != nil {
			return classifyCallReceiver(rhs, assign, depth+1)
		}
		if arg, def := valueOfArgument(e, at); arg != nil {
			return classifyValueOfArg(arg, def, depth+1)
		}
		return recvUntraceable
	case *ir.CallExpr:
		callee := e.Fun
		if dot, ok := callee.(*ir.SelectorExpr); ok && dot.Op() == ir.OMETHEXPR {
			callee = dot.FuncName()
		}
		if fn, ok := callee.(*ir.Name); ok && fn.Class == ir.PFUNC {
			switch types.ReflectSymName(fn.Sym()) {
			case "Value.Method":
				if logosFixedIndexedMethodLookup(e) {
					return recvLookup
				}
				return recvUntraceable
			case "Value.MethodByName":
				if fixedMethodLookup(e) {
					return recvLookup
				}
				return recvUntraceable
			default:
				if returnsFixedLookups(fn) {
					return recvLookup
				}
			}
		}
		if isValueOfCall(e) && len(e.Args) == 1 {
			return classifyValueOfArg(e.Args[0], at, depth+1)
		}
		return recvUntraceable
	case *ir.SelectorExpr:
		if e.Op() == ir.ODOT && e.Sel.Name == "Func" {
			if m, ok := e.X.(*ir.Name); ok {
				if _, ok := staticMethodName(m); ok {
					return recvLookup
				}
			}
			if logosDirectTypeIndexedMethodLookup(e.X, at) {
				return recvLookup
			}
		}
	case *ir.ConvExpr:
		return classifyCallReceiver(e.X, at, depth+1)
	}
	return recvUntraceable
}

func returnsFixedLookups(fn *ir.Name) bool {
	f := fn.Func
	if f == nil || f == ir.CurFunc || fn.Sym().Pkg != types.LocalPkg || len(f.Body) == 0 {
		return false
	}
	if f.Type().NumResults() != 1 || !isReflectType(f.Type().Result(0).Type, "Value") {
		return false
	}
	found := false
	// Receiver proofs must resolve temporaries in the helper, not its caller.
	var unknown bool
	ir.WithFunc(f, func() {
		unknown = ir.Any(f, func(n ir.Node) bool {
			switch n.Op() {
			case ir.ODEFER, ir.OTAILCALL:
				return true
			case ir.ORETURN:
				found = true
				return !fixedLookupReturn(f, n.(*ir.ReturnStmt).Results)
			}
			return false
		})
	})
	return found && !unknown
}

func fixedLookupReturn(f *ir.Func, results ir.Nodes) bool {
	if len(results) == 0 {
		return false
	}
	x := results[len(results)-1]
	if as, ok := x.(*ir.AssignStmt); ok {
		dst, ok := as.X.(*ir.Name)
		if !ok || dst.Class != ir.PPARAMOUT || dst.Addrtaken() {
			return false
		}
		x = as.Y
	}
	tmp, ok := x.(*ir.Name)
	if !ok || !ir.IsAutoTmp(tmp) || tmp.Addrtaken() {
		return fixedMethodLookup(x)
	}
	defined := false
	unknown := ir.Any(f, func(stmt ir.Node) bool {
		rhs, assigns := assignedValue(stmt, tmp)
		if !assigns {
			return false
		}
		defined = true
		return !fixedMethodLookup(rhs)
	})
	return defined && !unknown
}

func fixedMethodLookup(x ir.Node) bool {
	call, ok := x.(*ir.CallExpr)
	if !ok || len(call.Args) != 2 {
		return false
	}
	fn := ir.StaticCalleeName(call.Fun)
	if fn == nil || types.ReflectSymName(fn.Sym()) != "Value.MethodByName" {
		return false
	}
	var name string
	if ir.IsConst(call.Args[1], constant.String) {
		name = constant.StringVal(call.Args[1].Val())
	} else if name, ok = staticMethodName(call.Args[1]); !ok {
		return false
	}
	if isInvokingMethodName(name) {
		return unrelatedMethodsLookup(call, name)
	}
	return true
}

func isInvokingMethodName(name string) bool {
	switch name {
	case "Call", "Seq", "Seq2", "Methods", "Method", "MethodByName":
		return true
	}
	return false
}

func classifyValueOfArg(arg ir.Node, at ir.Node, depth int) recvClass {
	if arg == nil || depth > 4 {
		return recvUntraceable
	}
	if t := arg.Type(); !t.IsInterface() {
		return classifyDynamicType(t)
	}
	switch a := arg.(type) {
	case *ir.ConvExpr:
		return classifyValueOfArg(a.X, at, depth+1)
	case *ir.BinaryExpr:
		if ct := valueOfConcreteType(a); ct != nil {
			return classifyDynamicType(ct)
		}
	case *ir.Name:
		if a.Class != ir.PAUTO && a.Class != ir.PPARAM || a.Addrtaken() || a.IsClosureVar() {
			return recvUntraceable
		}
		if rhs, assign := findAssignRHS(a, at); rhs != nil {
			return classifyValueOfArg(rhs, assign, depth+1)
		}
		if inner, def := valueOfArgument(a, at); inner != nil {
			return classifyValueOfArg(inner, def, depth+1)
		}
	}
	return recvUntraceable
}

// classifyDynamicType classifies a reflect.Value receiver holding a
// value of concrete type t.
func classifyDynamicType(t *types.Type) recvClass {
	switch {
	case isMethodsIterator(t):
		return recvIterator
	case isReflectInvoker(t), isValueLookupExpr(t):
		return recvUntraceable
	}
	return recvNonIterator
}

func isValueOfCall(call *ir.CallExpr) bool {
	fn, ok := call.Fun.(*ir.Name)
	return ok && fn.Class == ir.PFUNC && types.ReflectSymName(fn.Sym()) == "ValueOf"
}

// visitExecOrder traverses root like ir.Any, except each node's Init list is
// visited before the node itself so pre-order Init statements appear before
// the expression or statement that consumes them.
func visitExecOrder(root ir.Node, cond func(ir.Node) bool) bool {
	if root == nil {
		return false
	}
	var visit func(ir.Node) bool
	visit = func(n ir.Node) bool {
		init := n.Init()
		for _, s := range init {
			if s != nil && visit(s) {
				return true
			}
		}
		if cond(n) {
			return true
		}
		initIdx := 0
		return ir.DoChildren(n, func(c ir.Node) bool {
			for initIdx < len(init) && init[initIdx] == nil {
				initIdx++
			}
			if initIdx < len(init) && c == init[initIdx] {
				initIdx++
				return false
			}
			return visit(c)
		})
	}
	return visit(root)
}

// findAssignRHS returns the value stored in recv by its reaching
// definition at before, and the assignment that stored it: the last
// assignment preceding before in traversal order, provided it
// dominates before and no later assignment reaches before. Order
// reuses temporaries across statements, so earlier assignments are
// killed rather than counted. When before is itself an assignment, its
// operands are evaluated before its stores, so it never defines recv
// at before.
func findAssignRHS(recv *ir.Name, before ir.Node) (ir.Node, ir.Node) {
	if ir.CurFunc == nil {
		return nil, nil
	}
	var rhs, assign ir.Node
	visitExecOrder(ir.CurFunc, func(n ir.Node) bool {
		if n == before {
			return true
		}
		if y, ok := assignedValue(n, recv); ok {
			rhs, assign = y, n
		}
		return false
	})
	if rhs == nil || !assignDominates(assign, before) || assignAfterTargetReaches(recv, before) {
		return nil, nil
	}
	return rhs, assign
}

// assignedValue reports whether n assigns recv and returns the
// assigned expression, or nil when recv is not assigned one expression.
func assignedValue(n ir.Node, recv *ir.Name) (ir.Node, bool) {
	switch as := n.(type) {
	case *ir.RangeStmt:
		if as.Key == recv || as.Value == recv {
			return nil, true
		}
	case *ir.AssignStmt:
		if as.X == recv {
			return as.Y, true
		}
	case *ir.AssignListStmt:
		var rhs ir.Node
		found := false
		for i, l := range as.Lhs {
			if l != recv {
				continue
			}
			rhs = nil
			if !found && len(as.Lhs) == len(as.Rhs) {
				rhs = as.Rhs[i]
			}
			found = true
		}
		return rhs, found
	}
	return nil, false
}

// assignDominates reports whether executing assign is guaranteed before
// every execution of target. A single syntactic assignment does not
// imply this: it may sit in a branch that target does not pass through.
func assignDominates(assign, target ir.Node) bool {
	if ir.CurFunc == nil {
		return false
	}
	return dominatesInList(ir.CurFunc.Body, assign, target) && !gotoEntersBetween(assign, target)
}

// gotoEntersBetween reports whether a goto outside the traversal range
// between assign and target jumps to a label inside it. A forward jump
// of that kind bypasses assign; a backward one carries a later
// definition back to target. Jumps whose goto and label lie on the same
// side, such as inlined return jumps, cannot change the reaching
// definition. A goto whose label is not found is treated as entering.
func gotoEntersBetween(assign, target ir.Node) bool {
	type jump struct {
		at    int
		label *types.Sym
	}
	var gotos []jump
	labels := make(map[*types.Sym]int)
	idx, ai, ti := 0, -1, -1
	visitExecOrder(ir.CurFunc, func(n ir.Node) bool {
		switch n {
		case assign:
			ai = idx
		case target:
			ti = idx
		}
		switch s := n.(type) {
		case *ir.LabelStmt:
			labels[s.Label] = idx
		case *ir.BranchStmt:
			if s.Op() == ir.OGOTO {
				gotos = append(gotos, jump{idx, s.Label})
			}
		}
		idx++
		return false
	})
	between := func(i int) bool { return ai < i && i < ti }
	for _, g := range gotos {
		l, ok := labels[g.label]
		if !ok || between(l) && !between(g.at) {
			return true
		}
	}
	return false
}

func dominatesInList(list ir.Nodes, assign, target ir.Node) bool {
	for i, stmt := range list {
		if !containsNode(stmt, target) {
			continue
		}
		if runsInList(list[:i], assign) {
			return true
		}
		return dominatesInNode(stmt, assign, target)
	}
	return false
}

// dominatesInNode reports whether assign runs before every execution of
// target inside n. A node's init list runs before the rest of the node.
func dominatesInNode(n ir.Node, assign, target ir.Node) bool {
	init := n.Init()
	if listContains(init, target) {
		return dominatesInList(init, assign, target)
	}
	if runsInList(init, assign) {
		return true
	}
	if n == target {
		return false
	}
	for _, list := range childStmtLists(n) {
		if listContains(list, target) {
			return dominatesInList(list, assign, target)
		}
	}
	dominates := false
	ir.DoChildren(n, func(c ir.Node) bool {
		if !containsNode(c, target) {
			return false
		}
		dominates = dominatesInNode(c, assign, target)
		return true
	})
	return dominates
}

// runsInList reports whether completing list executes assign: assign
// is one of its statements, or sits in the init list or block body
// that such a statement runs unconditionally.
func runsInList(list ir.Nodes, assign ir.Node) bool {
	for _, stmt := range list {
		if stmt == assign || runsInList(stmt.Init(), assign) {
			return true
		}
		if b, ok := stmt.(*ir.BlockStmt); ok && runsInList(b.List, assign) {
			return true
		}
	}
	return false
}

func listContains(list ir.Nodes, target ir.Node) bool {
	for _, n := range list {
		if containsNode(n, target) {
			return true
		}
	}
	return false
}

// assignAfterTargetReaches reports whether an assignment to recv after
// target in traversal order sits inside a loop body that also contains
// target. Such an assignment executes after target on one iteration
// and reaches it on the next, so the counted assignment is not the
// reaching definition. Assignments after target outside any shared
// loop do not reach it and are ignored.
func assignAfterTargetReaches(recv *ir.Name, target ir.Node) bool {
	if ir.CurFunc == nil {
		return false
	}
	targetLoops := make(map[ir.Node]bool)
	loopsContaining(ir.CurFunc, target, nil, targetLoops)
	if len(targetLoops) == 0 {
		return false
	}
	var postAssigns []ir.Node
	idx, targetIdx := 0, -1
	visitExecOrder(ir.CurFunc, func(n ir.Node) bool {
		if n == target {
			targetIdx = idx
		}
		if targetIdx >= 0 && idx > targetIdx {
			if _, ok := assignedValue(n, recv); ok {
				postAssigns = append(postAssigns, n)
			}
		}
		idx++
		return false
	})
	for _, pa := range postAssigns {
		loops := make(map[ir.Node]bool)
		loopsContaining(ir.CurFunc, pa, nil, loops)
		for l := range loops {
			if targetLoops[l] {
				return true
			}
		}
	}
	return false
}

// loopsContaining adds to out every loop enclosing target below n,
// including loops reached through init lists and expressions.
func loopsContaining(n, target ir.Node, stack []ir.Node, out map[ir.Node]bool) bool {
	if n == target {
		for _, l := range stack {
			out[l] = true
		}
		return true
	}
	if isLoopStmt(n) {
		stack = append(stack, n)
	}
	return ir.DoChildren(n, func(c ir.Node) bool {
		return loopsContaining(c, target, stack, out)
	})
}

func isLoopStmt(n ir.Node) bool {
	switch n.(type) {
	case *ir.ForStmt, *ir.RangeStmt:
		return true
	}
	return false
}

func childStmtLists(n ir.Node) []ir.Nodes {
	switch s := n.(type) {
	case *ir.BlockStmt:
		return []ir.Nodes{s.List}
	case *ir.IfStmt:
		return []ir.Nodes{s.Body, s.Else}
	case *ir.ForStmt:
		return []ir.Nodes{s.Body}
	case *ir.RangeStmt:
		return []ir.Nodes{s.Body}
	case *ir.CaseClause:
		return []ir.Nodes{s.Body}
	case *ir.CommClause:
		return []ir.Nodes{s.Body}
	case *ir.SwitchStmt:
		lists := []ir.Nodes{s.Compiled}
		for _, c := range s.Cases {
			lists = append(lists, c.Body)
		}
		return lists
	case *ir.SelectStmt:
		lists := []ir.Nodes{s.Compiled}
		for _, c := range s.Cases {
			lists = append(lists, c.Body)
		}
		return lists
	}
	return nil
}

func containsNode(n, target ir.Node) bool {
	if n == nil {
		return false
	}
	return ir.Any(n, func(x ir.Node) bool { return x == target })
}
