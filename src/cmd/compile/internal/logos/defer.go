// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package logos

import (
	"cmp"
	"fmt"
	"go/token"
	"internal/buildcfg"
	"slices"
	"strings"

	"cmd/compile/internal/base"
	"cmd/compile/internal/syntax"
	"cmd/compile/internal/types2"
)

type capturePiece struct {
	expr      syntax.Expr
	text      otext
	start     int
	end       int
	capture   bool
	single    string
	multi     []string
	takeAddr  bool
	takeDeref bool
	bindEarly bool
	nilCheck  bool
	typ       types2.Type // the captured value's type when expr is a synthetic selector
}

type callPlan struct {
	fun         capturePiece
	args        []capturePiece
	typeArgs    []capturePiece
	dots        bool
	end         int
	isMethod    bool
	recv        capturePiece
	method      string
	inferMethod bool
	early       []syntax.Stmt
	checkFault  syntax.Stmt
	// late is the dereferenced receiver copy bound after the arguments;
	// hasLate reports whether the split applies.
	late    capturePiece
	hasLate bool
}

type deferMode int

const (
	deferErrorChecked deferMode = iota
	deferScope
)

func typeFlagsOf(fl *fileLower, e syntax.Expr) (builtin, isType bool) {
	info := fl.pkg.info
	node := syntax.Unparen(e)
	if info.Types != nil {
		if tv, ok := info.Types[node]; ok {
			return tv.IsBuiltin(), tv.IsType()
		}
		if tv, ok := info.Types[e]; ok {
			return tv.IsBuiltin(), tv.IsType()
		}
		return false, false
	}
	flags := node.GetTypeInfo()
	return flags.IsBuiltin(), flags.IsType()
}

func isBuiltinExpr(fc *funcLower, e syntax.Expr) bool {
	builtin, _ := typeFlagsOf(fc.fl, e)
	return builtin
}

func (fc *funcLower) planCall(pos syntax.Pos, call *syntax.CallExpr, mode deferMode) (*callPlan, bool) {
	fl := fc.fl
	src := fl.src
	lparen := fl.off(call.Pos())
	split, ok := splitCall(src, lparen)
	if !ok {
		return nil, false
	}
	plan := &callPlan{dots: call.HasDots, end: split.end}
	fun := capturePiece{expr: call.Fun}
	fun.start = fl.exprStart(call.Fun)
	fun.end = lastTokenEnd(src, fun.start, lparen)
	if _, isType := typeFlagsOf(fl, call.Fun); isType {
		return nil, false
	}
	if len(split.args) != len(call.ArgList) {
		return nil, false
	}
	fun.text = fl.lazyText(span{start: fun.start, end: fun.end})
	plan.fun = fun
	if sel, s, ok := fc.methodSelection(call); ok {
		plan.isMethod = true
		plan.method = sel.Sel.Value
		if index, ok := syntax.Unparen(call.Fun).(*syntax.IndexExpr); ok {
			args := syntax.UnpackListExpr(index.Index)
			types, ok := splitCall(src, fl.off(index.Pos()))
			if !ok || len(types.args) != len(args) {
				return nil, false
			}
			names := fc.nextTemps(len(args))
			for i, arg := range args {
				part := types.args[i]
				// An earlier type lowering may insert a prefix at this
				// boundary. It belongs to the type moved into the alias.
				head := drainOwnedAt(fl.ownerOfInsertion(part.start), part.start, 0)
				plan.typeArgs = append(plan.typeArgs, capturePiece{
					expr: arg, text: cat(head, fl.lazyText(part)), start: part.start,
					end: part.end, single: names[i],
				})
			}
		}
		decision := fc.deferredReceiver(call, mode, nil, fun.end)
		if decision.refused {
			return nil, false
		}
		fc.planMethodRecv(pos, plan, call, sel, s, decision)
	} else {
		fun.capture = !isBuiltinExpr(fc, call.Fun) && !genericTarget(fc, call.Fun)
		if fun.capture {
			fun.single = fc.nextFun()
		}
		plan.fun = fun
	}
	fc.planArgs(plan, call, split.args)
	if plan.inferMethod {
		fc.bindInferredMethod(plan, call)
	}
	return plan, true
}

func (fc *funcLower) planArgs(plan *callPlan, call *syntax.CallExpr, args []span) {
	fl := fc.fl
	for i, raw := range call.ArgList {
		arg := capturePiece{expr: raw}
		trimmed := trimSpan(fl.src, args[i])
		arg.start = trimmed.start
		arg.end = trimmed.end
		arg.text = fl.lazyText(trimmed)
		switch argKind(fc, raw) {
		case argInline:
			arg.capture = false
		case argMulti:
			arg.capture = true
			arg.multi = fc.multiNames(raw)
		default:
			arg.capture = true
			arg.single = fc.nextArg()
		}
		plan.args = append(plan.args, arg)
	}
}

func (fc *funcLower) calleeFunc(fun syntax.Expr) (*types2.Func, bool) {
	var name *syntax.Name
	switch n := syntax.Unparen(fun).(type) {
	case *syntax.Name:
		name = n
	case *syntax.SelectorExpr:
		name = n.Sel
	default:
		return nil, false
	}
	fn, ok := fc.fl.pkg.info.ObjectOf(name).(*types2.Func)
	return fn, ok
}

func genericTarget(fc *funcLower, fun syntax.Expr) bool {
	// Both indexing and instantiation use IndexExpr. Only a generic
	// function can remain at the call for argument type inference.
	if index, ok := syntax.Unparen(fun).(*syntax.IndexExpr); ok {
		fun = index.X
	}
	fn, ok := fc.calleeFunc(fun)
	if !ok {
		return false
	}
	sig, ok := fn.Type().(*types2.Signature)
	return ok && sig.TypeParams() != nil && sig.TypeParams().Len() > 0
}

func (fc *funcLower) planScopeCall(pos syntax.Pos, call *syntax.CallExpr) (*callPlan, bool) {
	plan, ok := fc.planCall(pos, call, deferScope)
	if ok && !plan.isMethod && plan.fun.capture {
		_, static := fc.calleeFunc(plan.fun.expr)
		plan.fun.capture = !static
	}
	return plan, ok
}

func planFunBinding(plan *callPlan, tw *twin) ([]syntax.Expr, []syntax.Expr) {
	if !plan.isMethod || !plan.fun.capture {
		return nil, nil
	}
	return nameList(plan.fun), valList(plan.fun, tw)
}

// callCaptureNames returns the names the deferred call reads at exit.
// A materialized method value is called through its own name, so the
// receiver snapshot is not read again and must not be copied.
func callCaptureNames(plan *callPlan) []syntax.Expr {
	var out []syntax.Expr
	if !plan.isMethod || plan.fun.capture {
		out = nameList(plan.fun)
	} else if plan.hasLate {
		out = nameList(plan.late)
	} else {
		out = nameList(plan.recv)
	}
	for _, arg := range plan.args {
		out = append(out, nameList(arg)...)
	}
	return out
}

func (fc *funcLower) captureStmts(pos syntax.Pos, plan *callPlan, tw *twin, names, vals []syntax.Expr, bind func(syntax.Pos, []syntax.Expr, []syntax.Expr) *syntax.AssignStmt) []syntax.Stmt {
	var out []syntax.Stmt
	if len(names) > 0 {
		if plan.isMethod && plan.recv.bindEarly {
			out = append(out, bind(pos, names[:1], vals[:1]))
			out = append(out, plan.early...)
			names, vals = names[1:], vals[1:]
		}
		if len(names) > 0 {
			out = append(out, bind(pos, names, vals))
		}
	}
	if plan.hasLate {
		out = append(out, bind(pos, nameList(plan.late), valList(plan.late, tw)))
	}
	if plan.checkFault != nil {
		out = append(out, plan.checkFault)
	}
	if fn, fv := planFunBinding(plan, tw); len(fn) > 0 {
		out = append(out, bind(pos, fn, fv))
	}
	return out
}

func (fc *funcLower) bindRecv(recv *capturePiece, s *types2.Selection, x syntax.Expr) {
	effX, effText, effT := fc.recvTarget(s, x, recv.text)
	if effT == nil {
		return
	}
	recv.expr = effX
	recv.text = effText
	recv.typ = effT
	if _, isParam := stripTypeWrappers(effT).(*types2.TypeParam); !isParam {
		if _, ok := stripTypeWrappers(effT).Underlying().(*types2.Interface); ok {
			recv.nilCheck = true
			return
		}
	}
	meth, ok := s.Obj().(*types2.Func)
	if !ok {
		return
	}
	sig, ok := meth.Type().(*types2.Signature)
	if !ok || sig.Recv() == nil {
		return
	}
	_, wantPtr := types2.Unalias(sig.Recv().Type()).(*types2.Pointer)
	_, havePtr := stripTypeWrappers(effT).(*types2.Pointer)
	switch {
	case wantPtr && !havePtr:
		recv.takeAddr = true
	case !wantPtr && havePtr:
		recv.takeDeref = true
	}
}

func (fc *funcLower) recvTarget(s *types2.Selection, x syntax.Expr, text otext) (syntax.Expr, otext, types2.Type) {
	typ := s.Recv()
	if typ == nil {
		return x, text, nil
	}
	idx := s.Index()
	if len(idx) == 0 {
		return x, text, typ
	}
	expr := x
	for _, fi := range idx[:len(idx)-1] {
		st := stripTypeWrappers(typ)
		if ptr, ok := st.(*types2.Pointer); ok {
			st = stripTypeWrappers(ptr.Elem())
		}
		strct, ok := structUnderlying(st).(*types2.Struct)
		if !ok || fi < 0 || fi >= strct.NumFields() {
			return x, text, nil
		}
		fld := strct.Field(fi)
		expr = selOf(x.Pos(), expr, fld.Name())
		text = cat(text, gen("."+fld.Name()))
		typ = fld.Type()
	}
	return expr, text, typ
}

type argClass int

const (
	argCapture argClass = iota
	argInline
	argMulti
)

func argKind(fc *funcLower, raw syntax.Expr) argClass {
	node := syntax.Unparen(raw)
	if _, expanded := node.(*syntax.ListExpr); expanded {
		return argInline
	}
	if fc.fl.isOptionNil(node) {
		return argInline
	}
	if _, ok := typeConst(fc.fl.pkg.info, node); ok {
		return argInline
	}
	if _, ok := typeConst(fc.fl.pkg.info, raw); ok {
		return argInline
	}
	typ := cmp.Or(fc.fl.pkg.info.TypeOf(raw), fc.fl.pkg.info.TypeOf(node))
	if tup, ok := typ.(*types2.Tuple); ok && tup.Len() > 1 {
		return argMulti
	}
	return argCapture
}

func (fc *funcLower) multiNames(raw syntax.Expr) []string {
	typ := fc.fl.pkg.info.TypeOf(raw)
	tup, _ := typ.(*types2.Tuple)
	names := make([]string, tup.Len())
	for i := range names {
		names[i] = fc.nextArg()
	}
	return names
}

// Bind explicit type arguments where the call was registered. Each original
// type subtree moves into one alias; later calls use fresh names, including
// inside scope-exit stanzas that may shadow the source's type names.
func planTypeDecls(plan *callPlan, tw *twin) []syntax.Stmt {
	var decls []syntax.Stmt
	for _, arg := range plan.typeArgs {
		pos := arg.expr.Pos()
		typ := arg.expr
		if tw != nil {
			typ = tw.mark(pos, arg.text)
		}
		decl := at(&syntax.TypeDecl{Name: nameOf(pos, arg.single), Alias: true, Type: typ}, pos)
		decls = append(decls, at(&syntax.DeclStmt{DeclList: []syntax.Decl{decl}}, pos))
	}
	return decls
}

func (fc *funcLower) checkPair(plan *callPlan, cpos syntax.Pos, n int) ([]syntax.Stmt, []syntax.Stmt, *twin) {
	fc.fl.needRT = true
	tw := &twin{}
	funN, argN, _, _ := fc.planUses(plan, nil)
	funT, argT, _, _ := fc.planUses(plan, tw)
	checked := func(fun syntax.Expr, args []syntax.Expr) syntax.Stmt {
		call := callOf(cpos, fun, args)
		call.HasDots = plan.dots
		const inner = "_logos_e"
		return errCheckInitOf(cpos, blankNames(cpos, n), call, nameOf(cpos, inner), joinAssign(cpos, fc.errName, inner))
	}
	native, text := planTypeDecls(plan, nil), planTypeDecls(plan, tw)
	native = append(native, fc.definePieces(plan, nil, cpos)...)
	text = append(text, fc.definePieces(plan, tw, cpos)...)
	return append(native, checked(funN, argN)), append(text, checked(funT, argT)), tw
}

// definePieces binds the captured operands so the ejected evaluation
// order matches the native single-assignment spill: calls and early
// interface copies first in use order, plain reads last. An argument
// call runs before a plain function variable is read, and a composite
// literal boxed into an interface is copied before a later call mutates
// the fields it reads. A multi-result argument keeps its own declaration,
// since combining it with another value rejects programs the language
// accepts.
func (fc *funcLower) definePieces(plan *callPlan, tw *twin, cpos syntax.Pos) []syntax.Stmt {
	var pieces []capturePiece
	if plan.isMethod {
		pieces = append(pieces, plan.recv)
	} else if plan.fun.capture {
		pieces = append(pieces, plan.fun)
	}
	for _, arg := range plan.args {
		pieces = append(pieces, arg)
	}
	out := fc.defineOperands(plan, pieces, fc.callSignature(plan), tw, cpos)
	// The late dereferenced copy binds after the arguments and
	// before the method value.
	if plan.hasLate {
		out = append(out, defineOf(cpos, nameList(plan.late), valList(plan.late, tw)))
	}
	if plan.checkFault != nil {
		out = append(out, plan.checkFault)
	}
	if fn, fv := planFunBinding(plan, tw); len(fn) > 0 {
		out = append(out, defineOf(cpos, fn, fv))
	}
	return out
}

func (fc *funcLower) defineOperands(plan *callPlan, pieces []capturePiece, sig *types2.Signature, tw *twin, cpos syntax.Pos) []syntax.Stmt {
	const (
		piecePure = iota
		pieceCall
		pieceAlone
	)
	argStart := len(pieces) - len(plan.args)
	if argStart < 0 {
		argStart = 0
	}
	kind := make([]int, len(pieces))
	boxed := make([]bool, len(pieces))
	for j, piece := range pieces {
		if !piece.capture {
			continue
		}
		if len(piece.multi) > 0 {
			kind[j] = pieceAlone
			continue
		}
		var param types2.Type
		if i := j - argStart; i >= 0 {
			param = sigParamType(sig, i, len(plan.args), plan.dots)
		}
		if fc.ifaceLitCopy(piece.expr, param) {
			kind[j] = pieceCall
			boxed[j] = !fc.ifaceLitExplicit(piece.expr)
			continue
		}
		if fc.groupHasCall(piece.expr) || fc.groupHasRecv(piece.expr) || fc.groupHasGetter(piece.expr) {
			kind[j] = pieceCall
			continue
		}
	}
	// Only an unsplit early-binding receiver (a call-bearing promoted
	// interface) takes its own statement before the arguments.
	if argStart != 0 && plan.isMethod && plan.recv.bindEarly && len(kind) > 0 {
		kind[0] = pieceAlone
	}
	var out []syntax.Stmt
	var names, vals []syntax.Expr
	flush := func() {
		if len(names) > 0 {
			out = append(out, defineOf(cpos, names, vals))
			names, vals = nil, nil
		}
	}
	for j, piece := range pieces {
		if !piece.capture || kind[j] == piecePure {
			continue
		}
		if kind[j] == pieceAlone {
			flush()
			out = append(out, defineOf(cpos, nameList(piece), valList(piece, tw)))
			if j == 0 && argStart != 0 {
				out = append(out, plan.early...)
			}
			continue
		}
		val := valList(piece, tw)
		if boxed[j] {
			fc.fl.needRT = true
			val = []syntax.Expr{callOf(cpos, rtSel(cpos, "CopyArg"), val)}
		}
		names = append(names, nameList(piece)...)
		vals = append(vals, val...)
	}
	flush()
	var pnames, pvals []syntax.Expr
	for j, piece := range pieces {
		if !piece.capture || kind[j] != piecePure {
			continue
		}
		pnames = append(pnames, nameList(piece)...)
		pvals = append(pvals, valList(piece, tw)...)
	}
	if len(pnames) > 0 {
		out = append(out, defineOf(cpos, pnames, pvals))
	}
	return out
}

// callSignature returns the callee signature for a planned call, or nil
// when the callee is not statically known.
func (fc *funcLower) callSignature(plan *callPlan) *types2.Signature {
	// The materialized selector is synthetic and has no checker entry, so
	// its signature comes from the recorded method value type; implicit
	// interface boxing of the arguments depends on it.
	if plan.isMethod && plan.fun.capture {
		if sig, ok := types2.Unalias(plan.fun.typ).(*types2.Signature); ok {
			return sig
		}
		return nil
	}
	if isBuiltinExpr(fc, plan.fun.expr) {
		return nil
	}
	if fn, ok := fc.calleeFunc(plan.fun.expr); ok {
		if sig, ok := fn.Type().(*types2.Signature); ok {
			return sig
		}
	}
	if sig, ok := types2.Unalias(fc.fl.pkg.info.TypeOf(plan.fun.expr)).(*types2.Signature); ok {
		return sig
	}
	return nil
}

// sigParamType returns the parameter type for argument i, or nil when the
// signature is unknown or the argument is a variadic spread.
func sigParamType(sig *types2.Signature, i, nargs int, dots bool) types2.Type {
	if sig == nil || sig.Params() == nil || sig.Params().Len() == 0 {
		return nil
	}
	params := sig.Params()
	if dots && i == nargs-1 {
		return nil
	}
	last := params.Len() - 1
	if sig.Variadic() && i >= last {
		if s, ok := params.At(last).Type().(*types2.Slice); ok {
			return s.Elem()
		}
		return nil
	}
	if i >= params.Len() {
		return nil
	}
	return params.At(i).Type()
}

func (fc *funcLower) ifaceLitExplicit(raw syntax.Expr) bool {
	call, ok := syntax.Unparen(raw).(*syntax.CallExpr)
	if !ok || len(call.ArgList) != 1 {
		return false
	}
	if _, isType := typeFlagsOf(fc.fl, call.Fun); !isType {
		return false
	}
	t := fc.fl.pkg.info.TypeOf(raw)
	if t == nil {
		return false
	}
	_, isI := types2.Unalias(t).Underlying().(*types2.Interface)
	return isI
}

// ifaceLitCopy reports whether raw captures a composite literal through
// an interface conversion that order.go copies before later calls. The
// param argument covers implicit boxing, where the parameter supplies
// the interface type; pass nil when the raw form already converts.
func (fc *funcLower) ifaceLitCopy(raw syntax.Expr, param types2.Type) bool {
	info := fc.fl.pkg.info
	node := syntax.Unparen(raw)
	if call, ok := node.(*syntax.CallExpr); ok && len(call.ArgList) == 1 {
		if tv, ok := info.Types[syntax.Unparen(call.Fun)]; ok && tv.IsType() {
			if t := info.TypeOf(raw); t != nil {
				if _, isI := types2.Unalias(t).Underlying().(*types2.Interface); isI {
					node = syntax.Unparen(call.ArgList[0])
				}
			}
		}
	}
	if _, ok := node.(*syntax.CompositeLit); !ok {
		return false
	}
	var (
		ot types2.Type
		pt = param
	)
	if node == syntax.Unparen(raw) {
		if pt == nil {
			return false
		}
		if _, isTP := types2.Unalias(pt).(*types2.TypeParam); isTP {
			return false
		}
		if _, isI := types2.Unalias(pt).Underlying().(*types2.Interface); !isI {
			return false
		}
		ot = cmp.Or(info.TypeOf(raw), info.TypeOf(node))
	} else {
		ot = info.TypeOf(node)
	}
	if ot == nil || ot == types2.Typ[types2.Invalid] || !fixedLayout(ot) {
		return false
	}
	sizes := types2.SizesFor("gc", buildcfg.GOARCH)
	if _, ok := types2.Unalias(ot).Underlying().(*types2.Interface); ok {
		return false
	}
	if sc := soleIfaceComponent(ot); sc != nil {
		if b, ok := sc.Underlying().(*types2.Basic); ok && b.Info()&types2.IsString != 0 {
			return false
		}
		if _, ok := sc.Underlying().(*types2.Slice); ok {
			return false
		}
	}
	sz := sizes.Sizeof(ot)
	al := sizes.Alignof(ot)
	u64 := sizes.Alignof(types2.Typ[types2.Uint64])
	hasptr := types2.LogosHasPointers(ot)
	switch {
	case sz == 2 && al == 2:
		return false
	case sz == 4 && al == 4 && !hasptr:
		return false
	case sz == 8 && al == u64 && !hasptr:
		return false
	}
	return true
}

// fixedLayout reports whether t has a target-independent layout, so the
// boxing path order.go picks cannot depend on instantiation. A type
// parameter nested inside a composite literal makes its size and
// alignment variable until the generic call is instantiated, and the
// size helpers assert on it; such literals stay on the general capture
// path instead of being classified by a layout they cannot answer.
func fixedLayout(t types2.Type) bool {
	if _, isTP := types2.Unalias(t).(*types2.TypeParam); isTP {
		return false
	}
	switch u := types2.Unalias(t).Underlying().(type) {
	case *types2.Struct:
		for i := range u.NumFields() {
			if !fixedLayout(u.Field(i).Type()) {
				return false
			}
		}
	case *types2.Array:
		return fixedLayout(u.Elem())
	}
	return true
}

func (fc *funcLower) groupHasGetter(e syntax.Expr) bool {
	found := false
	syntax.Inspect(e, func(n syntax.Node) bool {
		if _, literal := n.(*syntax.FuncLit); literal || found {
			return false
		}
		if sel, ok := n.(*syntax.SelectorExpr); ok {
			_, _, _, found = fc.fl.propSelOf(sel)
		}
		return !found
	})
	return found
}

func (fc *funcLower) groupHasRecv(e syntax.Expr) bool {
	found := false
	syntax.Inspect(e, func(n syntax.Node) bool {
		switch n := n.(type) {
		case *syntax.FuncLit:
			return false
		case syntax.Expr:
			if _, ok := groupRecvOp(n); ok {
				found = true
			}
		}
		return !found
	})
	return found
}

// soleIfaceComponent returns the only primitive component in t, or nil.
func soleIfaceComponent(t types2.Type) types2.Type {
	u := types2.Unalias(t)
	if u == nil {
		return nil
	}
	switch u := u.Underlying().(type) {
	case *types2.Struct:
		if u.NumFields() != 1 {
			return nil
		}
		return soleIfaceComponent(u.Field(0).Type())
	case *types2.Array:
		if u.Len() != 1 {
			return nil
		}
		return soleIfaceComponent(u.Elem())
	default:
		return u
	}
}

func (fc *funcLower) planUses(plan *callPlan, tw *twin) (syntax.Expr, []syntax.Expr, []syntax.Expr, []syntax.Expr) {
	use := func(piece capturePiece, names []string) syntax.Expr {
		if !piece.capture {
			if tw == nil {
				return piece.expr
			}
			return tw.mark(piece.expr.Pos(), piece.text)
		}
		if len(names) > 0 {
			out := make([]syntax.Expr, len(names))
			for i, spelling := range names {
				out[i] = nameOf(piece.expr.Pos(), spelling)
			}
			return listOf(piece.expr.Pos(), out)
		}
		return nameOf(piece.expr.Pos(), piece.single)
	}
	var fun syntax.Expr
	var args, names, vals []syntax.Expr
	if plan.isMethod {
		if plan.fun.capture {
			fun = use(plan.fun, nil)
		} else {
			recv := plan.recv
			recvNames := pieceNames(plan.recv)
			if plan.hasLate {
				recv = plan.late
				recvNames = nil
			}
			fun = selOf(plan.fun.expr.Pos(), use(recv, recvNames), plan.method)
			if len(plan.typeArgs) > 0 {
				pos := syntax.Unparen(plan.fun.expr).Pos()
				args := make([]syntax.Expr, len(plan.typeArgs))
				for i, arg := range plan.typeArgs {
					args[i] = nameOf(arg.expr.Pos(), arg.single)
				}
				fun = at(&syntax.IndexExpr{X: fun, Index: listOf(pos, args)}, pos)
			}
		}
		names = append(names, nameList(plan.recv)...)
		vals = append(vals, valList(plan.recv, tw)...)
	} else {
		fun = use(plan.fun, pieceNames(plan.fun))
		names = append(names, nameList(plan.fun)...)
		vals = append(vals, valList(plan.fun, tw)...)
	}
	for _, piece := range plan.args {
		var argNames []string
		if piece.capture {
			argNames = pieceNames(piece)
		}
		args = append(args, syntax.UnpackListExpr(use(piece, argNames))...)
		names = append(names, nameList(piece)...)
		vals = append(vals, valList(piece, tw)...)
	}
	return fun, args, names, vals
}

func wrapRecv(piece capturePiece) syntax.Expr {
	switch {
	case piece.takeAddr:
		return at(&syntax.Operation{Op: syntax.And, X: piece.expr}, piece.expr.Pos())
	case piece.takeDeref:
		return at(&syntax.Operation{Op: syntax.Mul, X: piece.expr}, piece.expr.Pos())
	default:
		return piece.expr
	}
}

func ifaceNilCheckStmt(pos syntax.Pos, recvTemp, method string) syntax.Stmt {
	cond := at(&syntax.Operation{Op: syntax.Eql, X: nameOf(pos, recvTemp), Y: nilOf(pos)}, pos)
	discard := assignOf(pos, []syntax.Expr{nameOf(pos, "_")}, []syntax.Expr{selOf(pos, nameOf(pos, recvTemp), method)})
	return ifOf(pos, nil, cond, []syntax.Stmt{discard})
}

func spliceRecvCheck(stmts []syntax.Stmt, chk syntax.Stmt) []syntax.Stmt {
	if chk == nil || len(stmts) == 0 {
		return stmts
	}
	out := make([]syntax.Stmt, 0, len(stmts)+1)
	out = append(out, stmts[:len(stmts)-1]...)
	out = append(out, chk)
	return append(out, stmts[len(stmts)-1])
}

func pieceNames(piece capturePiece) []string {
	if len(piece.multi) > 0 {
		return piece.multi
	}
	return []string{piece.single}
}

func nameList(piece capturePiece) []syntax.Expr {
	if !piece.capture {
		return nil
	}
	names := pieceNames(piece)
	out := make([]syntax.Expr, len(names))
	for i, spelling := range names {
		out[i] = nameOf(piece.expr.Pos(), spelling)
	}
	return out
}

func valList(piece capturePiece, tw *twin) []syntax.Expr {
	if !piece.capture {
		return nil
	}
	if tw == nil {
		return []syntax.Expr{wrapRecv(piece)}
	}
	text := piece.text
	switch {
	case piece.takeAddr:
		text = cat(gen("&"), text)
	case piece.takeDeref:
		text = cat(gen("*"), text)
	}
	return []syntax.Expr{tw.mark(piece.expr.Pos(), text)}
}

func closureDefer(pos syntax.Pos, body []syntax.Stmt) syntax.Stmt {
	return deferOf(pos, callOf(pos, deferClosure(pos, body), nil))
}

// The unspellable, zero-sized capture identifies a checked tuple wrapper
// in unified IR before its body is available to typecheck.
func checkedTupleDefer(pos syntax.Pos, body []syntax.Stmt) syntax.Stmt {
	if base.LogosEject != "" {
		return closureDefer(pos, body)
	}
	const marker = "·logosCheckedTuple"
	decl := typedVarDecl(pos, nameOf(pos, marker), at(&syntax.StructType{}, pos))
	use := assignOf(pos, []syntax.Expr{nameOf(pos, "_")}, []syntax.Expr{nameOf(pos, marker)})
	deferred := closureDefer(pos, append([]syntax.Stmt{use}, body...))
	return blockOf(pos, []syntax.Stmt{decl, deferred})
}

func (fc *funcLower) lowerDeferTry(s *syntax.CallStmt, t *syntax.TryExpr, call *syntax.CallExpr) []syntax.Stmt {
	fl := fc.fl
	fc.fl.needRT = true
	cpos := syntax.StartPos(s)
	stmtOff := fl.off(cpos)
	spanEnd := skipCloseParens(fl.src, fl.off(t.Pos())+1)
	if w, ok := fl.optDeferGoPend[call]; ok {
		return fc.lowerOptionalCleanup(call, w, s, "", stmtOff, gen(""))
	}
	plan, ok := fc.planCall(cpos, call, deferErrorChecked)
	if !ok {
		return []syntax.Stmt{s}
	}
	n := fc.callResults(call)
	native, textStmts, tw := fc.checkPair(plan, cpos, n)
	// Capture operands now, but run the checked call only at function exit.
	delayed := func(stmts []syntax.Stmt, wrap func(syntax.Pos, []syntax.Stmt) syntax.Stmt) []syntax.Stmt {
		last := len(stmts) - 1
		stmts[last] = wrap(cpos, []syntax.Stmt{stmts[last]})
		if plan.isMethod && plan.recv.nilCheck {
			stmts = spliceRecvCheck(stmts, ifaceNilCheckStmt(cpos, plan.recv.single, plan.method))
		}
		return stmts
	}
	headT := delayed(textStmts, closureDefer)
	var headN []syntax.Stmt
	if n == 0 {
		headN = []syntax.Stmt{deferOf(cpos, callOf(cpos, rtSel(cpos, "DeferTry"), []syntax.Expr{addrOf(cpos, nameOf(cpos, fc.errName)), call}))}
	} else {
		headN = delayed(native, checkedTupleDefer)
	}
	fc.spliceCall(stmtOff, spanEnd, plan, scoped(cpos, headT), tw)
	return scoped(cpos, headN)
}

func (fc *funcLower) optBindAfterArgs(w optDeferGoWork) bool {
	outer := optElemBase(w.ox.Elem)
	obj, _, _ := types2.LookupFieldOrMethod(outer, true, fc.fl.pkg.tpkg, w.osel.Sel.Value)
	fn, ok := obj.(*types2.Func)
	if !ok {
		return false
	}
	sig, ok := fn.Type().(*types2.Signature)
	if !ok || sig.Recv() == nil {
		return false
	}
	return !isPtrType(sig.Recv().Type()) && isPtrType(outer)
}

func (fc *funcLower) captureGuardedMethod(g *optCallGuard, w optDeferGoWork) syntax.Expr {
	sel, ok := g.fun.(*syntax.SelectorExpr)
	if !ok || len(g.pre) != 0 || base.LogosEject != "" {
		return nil
	}
	outer := optElemBase(w.ox.Elem)
	obj, index, _ := types2.LookupFieldOrMethod(outer, true, fc.fl.pkg.tpkg, w.osel.Sel.Value)
	fn, ok := obj.(*types2.Func)
	if !ok || len(index) != 1 {
		return nil
	}
	if _, iface := outer.Underlying().(*types2.Interface); iface {
		return nil
	}
	return optReceiverValue(sel.X, outer, fn)
}

func (fc *funcLower) groupCleanupOperand(top groupFrame, pos syntax.Pos, operand *syntax.Expr) *groupHoist {
	h := fc.newGroupHoist(top, fc.fl.off(pos))
	h.pos = pos
	mark := fc.hoistSubMark()
	*operand = h.expr(*operand)
	fc.hoistSubEmit(fc.hoistSubTake(mark))
	return h
}

func (fc *funcLower) lowerOptDeferTryGuarded(call *syntax.CallExpr, w optDeferGoWork, pos syntax.Pos, whole span, leading otext, receive *groupHoist) []syntax.Stmt {
	fl := fc.fl
	g := fl.optGuard(call, w.osel, w.ox, w.lv)
	n := fc.callResults(call)
	var receiver syntax.Expr
	if n > 0 {
		receiver = fc.captureGuardedMethod(&g, w)
	}
	g.captureCallee(fl)
	bindText := g.text
	bindAfterArgs := fc.optBindAfterArgs(w)
	if receive != nil {
		g.pre = append(g.pre, receive.native...)
		g.text = cat(g.text, receive.render())
	}
	g.splitTuple(fl, call, fl.moveOptReceiver, nil)
	call.Fun = g.fun
	if receiver != nil {
		g.pre[0].(*syntax.AssignStmt).Rhs = receiver
		call.Fun = selOf(w.osel.Pos(), g.fun, w.osel.Sel.Value)
	}
	define, recv, captured := w.bindReceiver(fl, func(r span, _ string) otext { return fl.lazyText(r) }, "")
	pre, declarations := fc.captureOptArgs(call, g.argsBound)
	g.pre = append(g.pre, pre...)
	if bindAfterArgs && len(g.pre) > 0 {
		bind := g.pre[0]
		g.pre = append(slices.Clone(g.pre[1:]), bind)
	}
	lparen, rparen := fl.findCallParens(fl.off(call.Pos()))
	args := span{lparen, rparen + 1}
	prefix := cat(leading, leftoverComments(fl, whole, []span{recv, args}))
	tw := &twin{}
	invoke := tw.mark(pos, cat(gen(g.callee), fl.lazyText(args)))
	checked := func(expr syntax.Expr) []syntax.Stmt {
		err := "_logos_e"
		check := errCheckInitOf(pos, blankNames(pos, n), expr, nameOf(pos, err), joinAssign(pos, fc.errName, err))
		return []syntax.Stmt{check}
	}
	head := cat(g.text, gen(declarations))
	if bindAfterArgs {
		head = cat(g.text.slice(len(bindText.s), len(g.text.s)), gen(declarations), bindText)
	}
	fl.addT(whole.start, whole.end, cat(prefix, gen("if "+w.lv+" := "), captured, gen("; "+g.test+" { "), head,
		renderText([]syntax.Stmt{closureDefer(pos, checked(invoke))}, tw.subs), gen(" }")))
	var deferred syntax.Stmt
	if n == 0 {
		deferred = deferOf(pos, callOf(pos, rtSel(pos, "DeferTry"), []syntax.Expr{addrOf(pos, nameOf(pos, fc.errName)), call}))
	} else {
		deferred = checkedTupleDefer(pos, checked(call))
	}
	return []syntax.Stmt{ifOf(pos, define, g.cond, append(g.pre, deferred))}
}

func (fc *funcLower) lowerOptionalCleanup(call *syntax.CallExpr, w optDeferGoWork, stmt syntax.Stmt, slot string, stmtOff int, prefix otext) []syntax.Stmt {
	fl := fc.fl
	cpos := stmt.Pos()
	mode := deferErrorChecked
	if slot != "" {
		mode = deferScope
	}
	d := fc.deferredReceiver(call, mode, w.ox, fl.off(w.osel.Sel.Pos())+len(w.osel.Sel.Value))
	if d.refused {
		return nil
	}
	delete(fl.optDeferGoPend, call)
	var before []syntax.Stmt
	var receives []*groupHoist
	if top, ok := fc.groupChanTop(); ok {
		if fl.groupNodesHaveRecv(w.nx) {
			h := fc.groupCleanupOperand(top, cpos, &w.nx)
			w.osel.X = w.nx
			before = h.native
			prefix = cat(prefix, h.render())
		}
		for i, arg := range call.ArgList {
			if fl.groupNodesHaveRecv(arg) {
				if receives == nil {
					receives = make([]*groupHoist, len(call.ArgList))
				}
				receives[i] = fc.groupCleanupOperand(top, cpos, &call.ArgList[i])
			}
		}
	}
	errStmt, conditional := stmt.(*syntax.ErrdeferStmt)
	if cs, ok := stmt.(*syntax.CallStmt); ok && w.isTry && !conditional && slot == "" && !d.promoted && (!d.generic || base.LogosEject != "") && len(receives) <= 1 {
		fl.needRT = true
		var receive *groupHoist
		if len(receives) == 1 {
			receive = receives[0]
		}
		whole := span{stmtOff, skipCloseParens(fl.src, fl.off(syntax.Unparen(cs.Call).(*syntax.TryExpr).Pos())+1)}
		return append(before, fc.lowerOptDeferTryGuarded(call, w, syntax.StartPos(cs), whole, prefix, receive)...)
	}
	parts, valid := splitCall(fl.src, fl.off(call.Pos()))
	if !valid || len(parts.args) != len(call.ArgList) {
		return []syntax.Stmt{stmt}
	}
	spanEnd := skipCloseParens(fl.src, parts.end)
	if w.isTry {
		fl.needRT = true
		var expr syntax.Expr
		if conditional {
			expr = errStmt.Call
		} else {
			expr = stmt.(*syntax.CallStmt).Call
		}
		spanEnd = skipCloseParens(fl.src, fl.off(syntax.Unparen(expr).(*syntax.TryExpr).Pos())+1)
	}
	pos := w.osel.Pos()
	method := w.osel.Sel.Value
	xStart := fl.off(w.rpos)
	xEnd := lastTokenEnd(fl.src, xStart, fl.off(pos))
	recvText := fl.lazyText(span{start: xStart, end: xEnd})
	recvName := nameOf(pos, w.lv)
	var cond, calleeN syntax.Expr
	var condT, accSuffix string
	if types2.LogosOptionIsBare(w.ox.Elem) {
		cond, condT = notNil(pos, nameOf(pos, w.lv)), w.lv+" != nil"
		calleeN, accSuffix = fl.selectAccessBare(recvName, w.osel)
	} else {
		cond, condT = selOf(pos, nameOf(pos, w.lv), "Present"), w.lv+".Present"
		calleeN, accSuffix = fl.selectAccessPresent(recvName, w.osel)
	}
	if fl.pkg.info != nil {
		if field, ok := fl.pkg.info.Uses[w.osel.Sel].(*types2.Var); ok && field != nil {
			if inner := fl.asOption(field.Type()); inner != nil {
				if types2.LogosOptionIsBare(inner.Elem) {
					cond = at(&syntax.Operation{Op: syntax.AndAnd, X: cond, Y: notNil(pos, calleeN)}, pos)
					condT += " && " + w.lv + accSuffix + " != nil"
				} else {
					cond = at(&syntax.Operation{Op: syntax.AndAnd, X: cond, Y: selOf(pos, calleeN, "Present")}, pos)
					condT += " && " + w.lv + accSuffix + ".Present"
					calleeN = selOf(pos, calleeN, "Value")
					accSuffix += ".Value"
				}
			}
		}
	}
	selEnd := fl.off(w.osel.Sel.Pos()) + len(method)
	plan := &callPlan{dots: call.HasDots, end: spanEnd, isMethod: true, method: method}
	plan.fun = capturePiece{expr: call.Fun, start: xStart, end: selEnd}
	plan.recv = capturePiece{expr: w.nx, capture: true, single: w.lv, start: xStart, end: xEnd, text: recvText}
	plan.recv.takeAddr = fl.optReceiverAddress(w.osel)
	fc.planArgs(plan, call, parts.args)
	tw := &twin{}
	_, argN, _, _ := fc.planUses(plan, nil)
	_, argT, _, _ := fc.planUses(plan, tw)
	sig := fl.optCallSig(w.osel)
	var boxedN, boxedT []syntax.Stmt
	if len(plan.args) == 1 && len(plan.args[0].multi) > 0 {
		piece := plan.args[0]
		tuple := fl.pkg.info.TypeOf(piece.expr).(*types2.Tuple)
		for i, raw := range piece.multi {
			target := fl.paramTarget(sig.Params(), sig.Variadic(), plan.dots, tuple.Len(), i)
			value, head, tail := fl.wrapParts(argN[i], tuple.At(i).Type(), target, piece.expr.Pos())
			if value == argN[i] {
				continue
			}
			name := fc.nextArg()
			boxedN = append(boxedN, defineOf(cpos, []syntax.Expr{nameOf(cpos, name)}, []syntax.Expr{value}))
			boxedT = append(boxedT, defineOf(cpos, []syntax.Expr{nameOf(cpos, name)}, []syntax.Expr{tw.mark(cpos, gen(head+raw+tail))}))
			argN[i], argT[i] = nameOf(cpos, name), nameOf(cpos, name)
		}
	}
	calleeT := cat(gen(w.lv), gen(accSuffix))
	projected := d.earlyInterface && len(call.ArgList) != 0
	if d.embeddedPtr && !projected {
		if sel, ok := calleeN.(*syntax.SelectorExpr); ok {
			plan.early = append(plan.early, fc.pointerPathCheck(cpos, sel.X, d))
		}
	}
	if projected {
		base := calleeN.(*syntax.SelectorExpr).X
		if d.accessible {
			tmp := fc.nextFun()
			plan.early = []syntax.Stmt{defineOf(pos, []syntax.Expr{nameOf(pos, tmp)}, []syntax.Expr{d.projectInterface(base)})}
			calleeN, calleeT = selOf(pos, nameOf(pos, tmp), method), gen(tmp+"."+method)
		} else {
			plan.fun.capture, plan.fun.typ = true, fl.optCallSig(w.osel)
			if !types2.LogosOptionIsBare(w.ox.Elem) {
				plan.recv.single = fc.nextFun()
				plan.early = []syntax.Stmt{defineOf(pos, nameList(plan.recv), []syntax.Expr{addrOf(pos, base)})}
			}
			fc.projectPrivateInterface(cpos, plan, d)
			calleeN, calleeT = plan.fun.expr, plan.fun.text
			plan.recv.single = w.lv
		}
	}
	_, isSelector := calleeN.(*syntax.SelectorExpr)
	instantiated := (d.promoted || d.generic) && isSelector
	var typePieces []capturePiece
	if instantiated {
		if index, ok := syntax.Unparen(call.Fun).(*syntax.IndexExpr); ok {
			args := syntax.UnpackListExpr(index.Index)
			types, ok := splitCall(fl.src, fl.off(index.Pos()))
			if !ok || len(types.args) != len(args) {
				instantiated = false
			} else {
				names := fc.nextTemps(len(args))
				for i, arg := range args {
					part := types.args[i]
					// An earlier type lowering may insert a prefix at this
					// boundary. It belongs to the type moved into the alias.
					head := drainOwnedAt(fl.ownerOfInsertion(part.start), part.start, 0)
					typePieces = append(typePieces, capturePiece{
						expr: arg, text: cat(head, fl.lazyText(part)), start: part.start,
						end: part.end, single: names[i],
					})
				}
			}
		}
	}
	if instantiated {
		typePieces = append(typePieces, d.suffix...)
	}
	instantiated = len(typePieces) > 0
	if instantiated {
		args := make([]syntax.Expr, len(typePieces))
		names := make([]string, len(typePieces))
		for i, piece := range typePieces {
			args[i] = nameOf(pos, piece.single)
			names[i] = piece.single
		}
		calleeN = at(&syntax.IndexExpr{X: calleeN, Index: listOf(pos, args)}, pos)
		calleeT = cat(calleeT, gen("["+strings.Join(names, ", ")+"]"))
	}
	directGeneric := d.generic && !d.promoted && !instantiated
	copyTemp := ""
	if directGeneric && fl.pkg.info != nil && types2.LogosOptionIsBare(w.ox.Elem) {
		if _, isPtr := stripTypeWrappers(w.ox.Elem).(*types2.Pointer); isPtr {
			if selInfo := fl.pkg.info.Selections[(*syntax.SelectorExpr)(w.osel)]; selInfo != nil {
				if meth, ok := selInfo.Obj().(*types2.Func); ok {
					if msig, ok := meth.Type().(*types2.Signature); ok && msig.Recv() != nil {
						if _, recvPtr := stripTypeWrappers(msig.Recv().Type()).(*types2.Pointer); !recvPtr {
							if selExpr, ok := calleeN.(*syntax.SelectorExpr); ok {
								copyTemp = fc.nextFun()
								selExpr.X = nameOf(pos, copyTemp)
								calleeT = cat(gen(copyTemp), gen(accSuffix))
							}
						}
					}
				}
			}
		}
	}
	if d.infer && !directGeneric {
		plan.fun.expr, plan.fun.text = calleeN, calleeT
		plan.fun.capture, plan.fun.typ = true, fl.optCallSig(w.osel)
		fc.bindInferredMethod(plan, call)
		calleeN, calleeT = plan.fun.expr, plan.fun.text
	}
	bindAfterArgs := d.promoted || (d.infer && !directGeneric) || fc.optBindAfterArgs(w)
	fTmp := fc.nextFun()
	inGuard := func(callee syntax.Expr, args []syntax.Expr, tw *twin) []syntax.Stmt {
		body := slices.Clone(plan.early)
		bind := defineOf(cpos, []syntax.Expr{nameOf(cpos, fTmp)}, []syntax.Expr{callee})
		if instantiated {
			declPlan := *plan
			declPlan.typeArgs = typePieces
			body = append(body, planTypeDecls(&declPlan, tw)...)
		}
		if !bindAfterArgs && !directGeneric {
			body = append(body, bind)
		}
		if receives == nil {
			body = append(body, fc.defineOperands(plan, plan.args, sig, tw, cpos)...)
		} else {
			for i, arg := range plan.args {
				if h := receives[i]; h != nil {
					if tw == nil {
						body = append(body, h.native...)
					} else {
						body = append(body, exprStmtOf(cpos, tw.mark(cpos, h.render())))
					}
				}
				if arg.capture {
					body = append(body, defineOf(cpos, nameList(arg), valList(arg, tw)))
				}
			}
		}
		if tw == nil {
			body = append(body, boxedN...)
		} else {
			body = append(body, boxedT...)
		}
		if plan.checkFault != nil {
			body = append(body, plan.checkFault)
		}
		if bindAfterArgs && !directGeneric {
			body = append(body, bind)
		}
		if copyTemp != "" {
			body = append(body, defineOf(cpos, []syntax.Expr{nameOf(cpos, copyTemp)}, []syntax.Expr{at(&syntax.Operation{Op: syntax.Mul, X: nameOf(cpos, w.lv)}, cpos)}))
		}
		invokeFun := syntax.Expr(nameOf(cpos, fTmp))
		if directGeneric {
			invokeFun = callee
		}
		invoke := callOf(cpos, invokeFun, args)
		invoke.HasDots = call.HasDots
		action := syntax.Stmt(exprStmtOf(cpos, invoke))
		if w.isTry {
			inner := "_logos_e"
			action = errCheckInitOf(cpos, blankNames(cpos, fc.callResults(call)), invoke, nameOf(cpos, inner), joinAssign(cpos, fc.errName, inner))
		}
		if conditional {
			return fc.guardedDefer(cpos, []syntax.Stmt{action}, body)
		}
		if tw == nil && slot == "" && w.isTry && fc.callResults(call) > 0 {
			return append(body, checkedTupleDefer(cpos, []syntax.Stmt{action}))
		}
		closure := deferClosure(cpos, []syntax.Stmt{action})
		if slot != "" {
			return append(body, assignOf(cpos, []syntax.Expr{nameOf(cpos, slot)}, []syntax.Expr{closure}))
		}
		return append(body, deferOf(cpos, callOf(cpos, closure, nil)))
	}
	recvDefN := defineOf(cpos, nameList(plan.recv), valList(plan.recv, nil))
	recvDefT := defineOf(cpos, nameList(plan.recv), valList(plan.recv, tw))
	inGuardN := inGuard(calleeN, argN, nil)
	inGuardT := inGuard(tw.mark(pos, calleeT), argT, tw)
	kept := leftoverComments(fl, span{start: stmtOff, end: spanEnd}, planSpans(plan))
	fl.addT(stmtOff, spanEnd, cat(prefix, kept, gen("{ "), renderText([]syntax.Stmt{recvDefT}, tw.subs), gen("if "+condT+" { "), renderText(inGuardT, tw.subs), gen(" } }")))
	return append(before, scoped(cpos, []syntax.Stmt{recvDefN, ifOf(cpos, nil, cond, inGuardN)})...)
}

func (fc *funcLower) lowerErrdefer(s *syntax.ErrdeferStmt) []syntax.Stmt {
	fl := fc.fl
	cpos := syntax.StartPos(s)
	stmtOff := fl.off(cpos)
	inner := syntax.Unparen(s.Call)
	if t, ok := inner.(*syntax.TryExpr); ok {
		return fc.lowerErrdeferTry(s, t, cpos, stmtOff)
	}
	call, ok := inner.(*syntax.CallExpr)
	if !ok {
		return []syntax.Stmt{s}
	}
	if w, ok := fl.optDeferGoPend[call]; ok {
		return fc.lowerOptionalCleanup(call, w, s, "", stmtOff, gen(""))
	}
	plan, planned := fc.planCall(cpos, call, deferErrorChecked)
	if !planned {
		return []syntax.Stmt{s}
	}
	tw := &twin{}
	build := func(tw *twin) []syntax.Stmt {
		fun, args, names, vals := fc.planUses(plan, tw)
		invoke := callOf(cpos, fun, args)
		invoke.HasDots = plan.dots
		body := []syntax.Stmt{exprStmtOf(cpos, invoke)}
		head := planTypeDecls(plan, tw)
		var binds []syntax.Stmt
		// A tuple must be the only RHS of its declaration. Keep calls
		// and plain reads in the same order as the try form.
		if len(plan.args) == 1 && len(plan.args[0].multi) > 0 {
			binds = fc.definePieces(plan, tw, cpos)
		} else {
			binds = fc.captureStmts(cpos, plan, tw, names, vals, defineOf)
		}
		head = append(head, fc.guardedDefer(cpos, body, binds)...)
		if plan.isMethod && plan.recv.nilCheck {
			head = spliceRecvCheck(head, ifaceNilCheckStmt(cpos, plan.recv.single, plan.method))
		}
		return head
	}
	native, text := build(nil), build(tw)
	spanEnd := skipCloseParens(fl.src, plan.end)
	fc.spliceCall(stmtOff, spanEnd, plan, scoped(cpos, text), tw)
	return scoped(cpos, native)
}

func (fc *funcLower) lowerErrdeferTry(s *syntax.ErrdeferStmt, t *syntax.TryExpr, cpos syntax.Pos, stmtOff int) []syntax.Stmt {
	fl := fc.fl
	call, ok := syntax.Unparen(t.X).(*syntax.CallExpr)
	if !ok {
		return []syntax.Stmt{s}
	}
	if w, ok := fl.optDeferGoPend[call]; ok {
		return fc.lowerOptionalCleanup(call, w, s, "", stmtOff, gen(""))
	}
	plan, planned := fc.planCall(cpos, call, deferErrorChecked)
	if !planned {
		return []syntax.Stmt{s}
	}
	spanEnd := skipCloseParens(fl.src, fl.off(t.Pos())+1)
	native, textStmts, tw := fc.checkPair(plan, cpos, fc.callResults(call))
	bodyN := []syntax.Stmt{native[len(native)-1]}
	bodyT := []syntax.Stmt{textStmts[len(textStmts)-1]}
	headN := append(slices.Clone(native[:len(native)-1]), fc.guardedDefer(cpos, bodyN, nil)[0])
	headT := append(slices.Clone(textStmts[:len(textStmts)-1]), fc.guardedDefer(cpos, bodyT, nil)[0])
	if plan.isMethod && plan.recv.nilCheck {
		headN = spliceRecvCheck(headN, ifaceNilCheckStmt(cpos, plan.recv.single, plan.method))
		headT = spliceRecvCheck(headT, ifaceNilCheckStmt(cpos, plan.recv.single, plan.method))
	}
	fc.spliceCall(stmtOff, spanEnd, plan, scoped(cpos, headT), tw)
	return scoped(cpos, headN)
}

func (fc *funcLower) guardedDefer(cpos syntax.Pos, body []syntax.Stmt, binds []syntax.Stmt) []syntax.Stmt {
	guarded := guardedJoin(cpos, fc.okName, fc.errName, body)
	closure := deferClosure(cpos, []syntax.Stmt{guarded})
	deferStmt := deferOf(cpos, callOf(cpos, closure, nil))
	return append(slices.Clone(binds), deferStmt)
}

func scoped(pos syntax.Pos, stmts []syntax.Stmt) []syntax.Stmt {
	return []syntax.Stmt{blockOf(pos, stmts)}
}

func planSpans(plan *callPlan) []span {
	spans := []span{{start: plan.fun.start, end: plan.fun.end}}
	if len(plan.typeArgs) > 0 {
		spans[0] = span{start: plan.recv.start, end: plan.recv.end}
		for _, arg := range plan.typeArgs {
			spans = append(spans, span{start: arg.start, end: arg.end})
		}
	}
	for _, arg := range plan.args {
		spans = append(spans, span{start: arg.start, end: arg.end})
	}
	return spans
}

func leftoverComments(fl *fileLower, whole span, pieces []span) otext {
	var parts []otext
	for _, c := range commentsIn(fl.src, whole.start, whole.end) {
		if insideAny(c, pieces) {
			continue
		}
		if inlineLineComment(fl.src, c) {
			parts = append(parts, gen("\t"))
		}
		parts = append(parts, fl.srcUser(c.start, c.end), gen("\n"))
	}
	return cat(parts...)
}

func (fc *funcLower) spliceCall(stmtOff, spanEnd int, plan *callPlan, text []syntax.Stmt, tw *twin) {
	prefix := leftoverComments(fc.fl, span{start: stmtOff, end: spanEnd}, planSpans(plan))
	fc.fl.addT(stmtOff, spanEnd, cat(prefix, renderText(text, tw.subs)))
}

func (fc *funcLower) lowerReturn(s *syntax.ReturnStmt) []syntax.Stmt {
	fl := fc.fl
	scanForLiterals(fl, s.Results)
	retPos := s.Pos()
	retOff := fl.off(retPos)
	if s.Results == nil {
		fl.add(retOff, retOff, fc.okName+" = true; ")
		return []syntax.Stmt{assignOf(retPos, []syntax.Expr{nameOf(retPos, fc.okName)}, []syntax.Expr{nameOf(retPos, "true")}), s}
	}
	if len(fc.specs) == 0 || !returnKeywordAt(fl.src, retOff) {
		return []syntax.Stmt{s}
	}
	end := stmtEnd(fl.src, retOff)
	results := syntax.UnpackListExpr(s.Results)
	temps := fc.nextTemps(len(fc.specs))
	build := func(rhs []syntax.Expr) []syntax.Stmt {
		return scoped(retPos, fc.returnValues(retPos, temps, rhs, nil))
	}
	native := build(slices.Clone(results))
	const operandsMark = "_logos_return_operands"
	text := renderText(build([]syntax.Expr{nameOf(retPos, operandsMark)}), nil)
	cut := strings.Index(text.s, operandsMark)
	fl.addT(retOff, retOff+len("return"), text.slice(0, cut))
	fl.addAfterExpression(end, text.s[cut+len(operandsMark):])
	return native
}

func returnKeywordAt(src []byte, off int) bool {
	end := off + len("return")
	return end <= len(src) && string(src[off:end]) == "return" && (end == len(src) || !isIdentChar(src[end]))
}

func (fc *funcLower) returnValues(pos syntax.Pos, temps []string, rhs []syntax.Expr, mid []syntax.Stmt) []syntax.Stmt {
	out := make([]syntax.Stmt, 0, len(temps)+len(mid)+3)
	for i, spelling := range temps {
		out = append(out, typedVarDecl(pos, nameOf(pos, spelling), mustCloneType(fc.specs[i].typeExpr, pos)))
	}
	out = append(out, assignOf(pos, tempNodes(pos, temps), rhs))
	out = append(out, mid...)
	if fc.hasErrdefer {
		out = append(out, assignOf(pos, []syntax.Expr{nameOf(pos, fc.okName)}, []syntax.Expr{nameOf(pos, "true")}))
	}
	return append(out, returnOf(pos, tempNodes(pos, temps)))
}

func (fc *funcLower) nextTemps(n int) []string {
	temps := make([]string, n)
	for i := range temps {
		temps[i] = fmt.Sprintf("_logos_v%d", fc.tmpSeq)
		fc.tmpSeq++
	}
	return temps
}

func tempNodes(pos syntax.Pos, spellings []string) []syntax.Expr {
	nodes := make([]syntax.Expr, len(spellings))
	for i, spelling := range spellings {
		nodes[i] = nameOf(pos, spelling)
	}
	return nodes
}

func skipCloseParens(src []byte, from int) int {
	end := from
	scanSegment(src, from, len(src), func(t tok) bool {
		if t.comment || t.auto {
			return true
		}
		if t.kind == token.RPAREN {
			end = t.end
			return true
		}
		return false
	})
	return end
}

func (fc *funcLower) prepareCleanupSyntax() {
	fc.detectCleanups()
	groups := fc.collectScopeSyntax()
	if !fc.hasDeferTry && !fc.hasErrdefer && !fc.hasScopeDefer && !groups {
		return
	}
	names := make(map[types2.Object]string)
	for i := range fc.specs {
		sp := &fc.specs[i]
		spelling := fc.fl.cswName("ctresult")
		if sp.name == nil {
			sp.name = nameOf(sp.field.Pos(), spelling)
			sp.field.Name = sp.name
		} else {
			if obj := fc.fl.pkg.info.Defs[sp.name]; obj != nil && sp.name.Value != "_" {
				names[obj] = spelling
			}
			sp.name.Value = spelling
		}
	}
	if len(names) != 0 {
		syntax.Inspect(fc.body, func(n syntax.Node) bool {
			if id, ok := n.(*syntax.Name); ok {
				if spelling := names[fc.fl.pkg.info.Uses[id]]; spelling != "" {
					id.Value = spelling
				}
			}
			return true
		})
	}
	if len(fc.specs) != 0 {
		fc.errName = fc.specs[len(fc.specs)-1].name.Value
	}
	if fc.hasErrdefer {
		pos := fc.body.Pos()
		fc.okName = fc.fl.cswName("ctreturned")
		fc.hoistTemp(fc.okName, fc.fl.ctBuiltin(pos, "bool"), "")
		fc.armDeferredLiterals()
	}
}

func (fc *funcLower) finishCleanupSyntax() {
	if len(fc.hoisted) == 0 {
		return
	}
	pos := fc.body.Pos()
	list := make([]syntax.Stmt, 0, len(fc.hoisted)+len(fc.body.List))
	for _, slot := range fc.hoisted {
		list = append(list, typedVarDecl(pos, nameOf(pos, slot.name), slot.native))
	}
	fc.body.List = append(list, fc.body.List...)
}

func (fc *funcLower) cleanupReturned(pos syntax.Pos) []syntax.Stmt {
	if !fc.hasErrdefer {
		return nil
	}
	return []syntax.Stmt{assignOf(pos, []syntax.Expr{nameOf(pos, fc.okName)}, []syntax.Expr{fc.fl.ctBuiltin(pos, "true")})}
}

// unwindHeld names the copy of the frame's return flag that an armed
// deferred literal keeps while it runs.
const unwindHeld = "_logos_held"

// armDeferredLiterals arms each deferred function literal of an errdefer
// frame that has no results and defers no call of its own. An armed literal
// clears the frame's return flag while it runs and puts it back at each
// normal exit, so a panic or Goexit that starts in it after a successful
// return still runs errdefer [T-104.2]. The literal stays the deferred
// function, so recover() in it keeps its Go meaning. Without a deferred call
// of its own, no recover can end its panic and let it return normally.
func (fc *funcLower) armDeferredLiterals() {
	syntax.Inspect(fc.body, func(n syntax.Node) bool {
		switch n := n.(type) {
		case *syntax.FuncLit:
			return n.Body == fc.body
		case *syntax.GroupChild:
			return n.Body == fc.body
		case *syntax.LambdaExpr:
			return false
		case *syntax.CallStmt:
			if lit := armableLiteral(n); lit != nil {
				if fc.fl.unwindFlags == nil {
					fc.fl.unwindFlags = make(map[*syntax.BlockStmt]string)
				}
				fc.fl.unwindFlags[lit.Body] = fc.okName
			}
		}
		return true
	})
}

func armableLiteral(s *syntax.CallStmt) *syntax.FuncLit {
	if s.Tok != syntax.Defer {
		return nil
	}
	call, ok := syntax.Unparen(s.Call).(*syntax.CallExpr)
	if !ok {
		return nil
	}
	lit, ok := syntax.Unparen(call.Fun).(*syntax.FuncLit)
	if !ok || len(lit.Type.ResultList) != 0 || defersIn(lit.Body) {
		return nil
	}
	return lit
}

// defersIn reports whether body defers a call in its own frame.
func defersIn(body *syntax.BlockStmt) bool {
	found := false
	syntax.Inspect(body, func(n syntax.Node) bool {
		switch n := n.(type) {
		case *syntax.FuncLit:
			return n.Body == body
		case *syntax.GroupChild:
			return n.Body == body
		case *syntax.LambdaExpr:
			return false
		case *syntax.CallStmt:
			found = found || n.Tok == syntax.Defer
		case *syntax.ErrdeferStmt, *syntax.ScopeDeferStmt:
			found = true
		}
		return !found
	})
	return found
}

func endsInReturn(list []syntax.Stmt) bool {
	if len(list) == 0 {
		return false
	}
	_, ok := list[len(list)-1].(*syntax.ReturnStmt)
	return ok
}

// armUnwindTree wraps the lowered body of an armed literal: it keeps the
// frame's return flag and clears it on entry, and puts it back at the end
// unless the body already ends in a return.
func (fc *funcLower) armUnwindTree(clear syntax.Expr, exits bool) {
	pos := fc.body.Pos()
	head := []syntax.Stmt{
		defineOf(pos, []syntax.Expr{nameOf(pos, unwindHeld)}, []syntax.Expr{nameOf(pos, fc.unwindFlag)}),
		assignOf(pos, []syntax.Expr{nameOf(pos, fc.unwindFlag)}, []syntax.Expr{clear}),
	}
	fc.body.List = append(head, fc.body.List...)
	if !exits {
		fc.body.List = append(fc.body.List, fc.unwindRestore(fc.body.Rbrace))
	}
}

func (fc *funcLower) armUnwindText(exits bool) {
	if fc.unwindFlag == "" {
		return
	}
	fl := fc.fl
	open := fl.off(fc.body.Pos()) + 1
	fl.add(open, open, " "+unwindHeld+" := "+fc.unwindFlag+"; "+fc.unwindFlag+" = false;")
	if !exits {
		end := fl.off(fc.body.Rbrace)
		fl.add(end, end, "; "+fc.unwindFlag+" = "+unwindHeld+"; ")
	}
	fc.armUnwindTree(nameOf(fc.body.Pos(), "false"), exits)
}

func (w ctWalker) armUnwindSyntax(exits bool) {
	if w.unwindFlag == "" {
		return
	}
	w.armUnwindTree(w.fl.ctBuiltin(w.body.Pos(), "false"), exits)
}

func (fc *funcLower) unwindRestore(pos syntax.Pos) syntax.Stmt {
	return assignOf(pos, []syntax.Expr{nameOf(pos, fc.unwindFlag)}, []syntax.Expr{nameOf(pos, unwindHeld)})
}

// unwindReturn puts the frame's return flag back before a return of an armed
// literal.
func (fc *funcLower) unwindReturn(s *syntax.ReturnStmt) []syntax.Stmt {
	if fc.unwindFlag == "" {
		return []syntax.Stmt{s}
	}
	off := fc.fl.off(s.Pos())
	fc.fl.add(off, off, fc.unwindFlag+" = "+unwindHeld+"; ")
	return []syntax.Stmt{fc.unwindRestore(s.Pos()), s}
}

func (w ctWalker) lowerCleanupCallSyntax(stmt syntax.Stmt, lower func(syntax.Expr) (syntax.Expr, []syntax.Stmt)) []syntax.Stmt {
	pos := stmt.Pos()
	var expr syntax.Expr
	var conditional bool
	switch s := stmt.(type) {
	case *syntax.CallStmt:
		expr = s.Call
	case *syntax.ErrdeferStmt:
		expr, conditional = s.Call, true
	}
	try, propagates := syntax.Unparen(expr).(*syntax.TryExpr)
	if propagates {
		expr = try.X
	}
	call := syntax.Unparen(expr).(*syntax.CallExpr)
	d := w.deferredReceiver(call, deferErrorChecked, nil, 0)
	if d.refused {
		return nil
	}
	n := 0
	if propagates {
		n = w.tryValueCount(try, call)
	}
	lowerCall := func(call *syntax.CallExpr) []syntax.Stmt {
		return w.cleanupDeferSyntax(stmt, call, n, conditional, propagates, lower, d)
	}
	if out, ok := w.ctOptionCleanup(call, lowerCall); ok {
		return []syntax.Stmt{blockEndingAt(pos, syntax.EndPos(stmt), out)}
	}
	return []syntax.Stmt{blockEndingAt(pos, syntax.EndPos(stmt), lowerCall(call))}
}

func (w ctWalker) cleanupDeferSyntax(stmt syntax.Stmt, call *syntax.CallExpr, n int, conditional, propagates bool, lower func(syntax.Expr) (syntax.Expr, []syntax.Stmt), d receiverDecision) []syntax.Stmt {
	pos := stmt.Pos()
	rt := func(name string) syntax.Expr { return w.fl.ctPkgSelector(pos, rtImportPath, name) }
	target := func() syntax.Expr { return addrOf(pos, nameOf(pos, w.errName)) }
	capture := w.cleanupCapture
	if propagates && !conditional && n > 0 && base.LogosEject == "" {
		try := syntax.Unparen(stmt.(*syntax.CallStmt).Call).(*syntax.TryExpr)
		if _, optional := syntax.Unparen(syntax.Unparen(try.X).(*syntax.CallExpr).Fun).(*syntax.OptSelectExpr); optional {
			capture = w.checkedTupleCapture
		}
	}
	pre := capture(pos, call, lower, d)
	if propagates && !conditional && n == 0 && base.LogosEject == "" {
		deferred := deferOf(pos, callOf(pos, rt("DeferTry"), []syntax.Expr{target(), call}))
		deferred.DeferAt = stmt.(*syntax.CallStmt).DeferAt
		return append(pre, deferred)
	}
	var body []syntax.Stmt
	if propagates {
		err := w.nextErr()
		takeErr := errDefineOf(pos, blankNames(pos, n), call, nameOf(pos, err))
		join := callOf(pos, rt("DeferTry"), []syntax.Expr{target(), nameOf(pos, err)})
		body = []syntax.Stmt{takeErr, exprStmtOf(pos, join)}
	} else {
		body = []syntax.Stmt{exprStmtOf(pos, call)}
	}
	if conditional {
		aborted := at(&syntax.Operation{Op: syntax.Not, X: nameOf(pos, w.okName)}, pos)
		failed := at(&syntax.Operation{Op: syntax.Neq, X: nameOf(pos, w.errName), Y: w.fl.ctBuiltin(pos, "nil")}, pos)
		guard := at(&syntax.Operation{Op: syntax.OrOr, X: aborted, Y: failed}, pos)
		body = []syntax.Stmt{ifOf(pos, nil, guard, body)}
	}
	if propagates && !conditional && n > 0 && stmt.(*syntax.CallStmt).DeferAt == nil {
		return append(pre, checkedTupleDefer(pos, body))
	}
	deferred := deferOf(pos, callOf(pos, deferClosure(pos, body), nil))
	if s, ok := stmt.(*syntax.CallStmt); ok {
		deferred.DeferAt = s.DeferAt
	}
	return append(pre, deferred)
}

func (w ctWalker) deferredChainSyntax() chainSyntaxLower {
	lower := w.chain()
	lower.capture = true
	return lower
}

func (w ctWalker) checkedTupleCapture(pos syntax.Pos, call *syntax.CallExpr, lower func(syntax.Expr) (syntax.Expr, []syntax.Stmt), d receiverDecision) []syntax.Stmt {
	sel, ok := call.Fun.(*syntax.SelectorExpr)
	if !ok || d.promoted || w.fl.optDeferGoPend[call].argsBound || w.fl.ctChainCall(call) {
		return w.cleanupCapture(pos, call, lower, d)
	}
	s := w.fl.pkg.info.Selections[sel]
	if s == nil || s.Kind() != types2.MethodVal || len(s.Index()) != 1 {
		return w.cleanupCapture(pos, call, lower, d)
	}
	fn := s.Obj().(*types2.Func)
	if _, iface := s.Recv().Underlying().(*types2.Interface); iface || w.fl.directOptMethod(sel, fn) {
		return w.cleanupCapture(pos, call, lower, d)
	}
	signature := *call
	recv, pre := lower(sel.X)
	recv = optReceiverValue(recv, s.Recv(), fn)
	pre = append(pre, w.funcLower.cleanupBind(&recv))
	call.Fun = selOf(sel.Pos(), recv, sel.Sel.Value)
	return w.captureCleanupArgs(call, &signature, pre)
}

func (w ctWalker) cleanupCapture(pos syntax.Pos, call *syntax.CallExpr, lower func(syntax.Expr) (syntax.Expr, []syntax.Stmt), d receiverDecision) []syntax.Stmt {
	if w.fl.optDeferGoPend[call].argsBound {
		return nil
	}
	if w.fl.ctChainCall(call) {
		invoke, pre := w.fl.lowerCtChain(call, w.deferredChainSyntax())
		if deferred, ok := invoke.(*syntax.CallExpr); ok {
			*call = *deferred
			return pre
		}
		w.reject(call, "deferred chain did not retain its invocation")
		return pre
	}
	if invoke, pre, handled := w.ctPropertyCall(call); handled {
		*call = *invoke.(*syntax.CallExpr)
		return w.captureCleanupArgs(call, nil, pre)
	}
	fc := w.funcLower
	signature := *call
	sel := w.cleanupMethodValue(signature.Fun)
	fun, pre := lower(signature.Fun)
	call.Fun = fun
	if sel != nil {
		bound, bind, _ := w.fl.bindOptCallee(sel, call.ArgList, nil)
		if bind != nil {
			if bound != sel {
				call.Fun = bound
			}
			pre = append(pre, bind)
		} else {
			if d.promoted {
				return w.capturePromoted(pos, call, &signature, pre, d)
			}
			pre = append(pre, fc.cleanupBind(&call.Fun))
		}
	} else if !isBuiltinExpr(fc, signature.Fun) && !cleanupStaticFunction(fc, signature.Fun) {
		pre = append(pre, fc.cleanupBind(&call.Fun))
	}
	return w.captureCleanupArgs(call, &signature, pre)
}

func (w ctWalker) captureCleanupArgs(call, signature *syntax.CallExpr, pre []syntax.Stmt) []syntax.Stmt {
	fc := w.funcLower
	if len(call.ArgList) == 0 {
		return pre
	}
	captured := make([]syntax.Expr, 0, len(call.ArgList))
	for i, arg := range call.ArgList {
		kind := argKind(fc, arg)
		value := arg
		var target types2.Type
		if signature != nil {
			var head []syntax.Stmt
			target = w.ctOptionTarget(signature, arg, i)
			value, head = w.expr(arg)
			pre = append(pre, head...)
		}
		switch kind {
		case argInline:
			got := w.ctOptionValue(arg, value, target)
			if got != value {
				pre = append(pre, fc.cleanupBind(&got))
			}
			captured = append(captured, syntax.UnpackListExpr(got)...)
		case argMulti:
			names := fc.multiNames(arg)
			pos := arg.Pos()
			pre = append(pre, defineOf(pos, tempNodes(pos, names), []syntax.Expr{value}))
			tup := w.fl.pkg.info.TypeOf(arg).(*types2.Tuple)
			for index, name := range names {
				var ref syntax.Expr = nameOf(pos, name)
				got := ref
				if signature != nil {
					got = w.ctOptionValueFrom(ref, tup.At(index).Type(), w.ctOptionTarget(signature, arg, index))
				}
				if got != ref {
					pre = append(pre, fc.cleanupBind(&got))
				}
				captured = append(captured, got)
			}
		default:
			got := w.ctOptionValue(arg, value, target)
			if got == arg {
				if typ := fc.groupDeclaredType(arg); typ != nil {
					pos := arg.Pos()
					name := fc.nextArg()
					d := at(&syntax.VarDecl{
						NameList: []*syntax.Name{nameOf(pos, name)},
						Type:     w.fl.ctTypeExpr(pos, typ),
						Values:   value,
					}, pos)
					pre = append(pre, at(&syntax.DeclStmt{DeclList: []syntax.Decl{d}}, pos))
					captured = append(captured, nameOf(pos, name))
					continue
				}
			}
			pre = append(pre, fc.cleanupBind(&got))
			captured = append(captured, got)
		}
	}
	call.ArgList = captured
	return pre
}

func (fc *funcLower) cleanupBind(dst *syntax.Expr) syntax.Stmt {
	value := *dst
	pos := value.Pos()
	name := fc.nextArg()
	*dst = nameOf(pos, name)
	return defineOf(pos, []syntax.Expr{nameOf(pos, name)}, []syntax.Expr{value})
}

func cleanupStaticFunction(fc *funcLower, fun syntax.Expr) bool {
	if index, ok := syntax.Unparen(fun).(*syntax.IndexExpr); ok && genericTarget(fc, fun) {
		fun = index.X
	}
	_, static := fc.calleeFunc(fun)
	return static
}

func (w ctWalker) cleanupMethodValue(fun syntax.Expr) *syntax.SelectorExpr {
	sel, _, ok := propCallSel(fun)
	if !ok {
		return nil
	}
	if selection := w.fl.pkg.info.Selections[sel]; selection != nil && selection.Kind() == types2.MethodVal {
		return sel
	}
	return nil
}
