// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package walk

import (
	"go/constant"
	"strings"

	"cmd/compile/internal/base"
	"cmd/compile/internal/ir"
	"cmd/compile/internal/types"
)

// staticMethodName looks up arg in the pre-walk staticMethodNames map.
func staticMethodName(arg ir.Node) (string, bool) {
	if arg == nil || staticMethodNames == nil {
		return "", false
	}
	name, ok := staticMethodNames[arg]
	return name, ok
}

// recordFixedMethodVars adds to names each local reflect.Method that only
// holds results of reflect.Type.MethodByName or statically indexed
// reflect.Type.Method with proven, non-invoking names, so that calling its
// Func field cannot invoke a method lookup, and caches proven indexed Method
// call sites before walk mutates their receiver expressions.
func recordFixedMethodVars(fn *ir.Func, p *staticNameProver, names map[ir.Node]string) {
	fixed := make(map[*ir.Name]string)
	unknown := make(map[*ir.Name]bool)
	record := func(m *ir.Name, name string) {
		if _, exists := fixed[m]; !exists {
			fixed[m] = name
		}
	}
	reject := func(x ir.Node) {
		if dot, ok := x.(*ir.SelectorExpr); ok && dot.Op() == ir.ODOT && dot.Sel.Name == "Func" {
			x = dot.X
		}
		if m, ok := x.(*ir.Name); ok {
			unknown[m] = true
		}
	}
	ir.Visit(fn, func(n ir.Node) {
		switch n := n.(type) {
		case *ir.CallExpr:
			if name, ok := logosIndexedMethodName(n); ok {
				names[n] = name
			}
		case *ir.AssignStmt:
			if n.Y != nil {
				if m, name, ok := logosSingleMethodLookupResult(n); ok {
					record(m, name)
				} else {
					reject(n.X)
				}
			}
		case *ir.AssignListStmt:
			lhs := n.Lhs
			if m, name, ok := lookupResult(n, p); ok {
				record(m, name)
				lhs = lhs[1:]
			}
			for _, x := range lhs {
				reject(x)
			}
		case *ir.RangeStmt:
			reject(n.Key)
			reject(n.Value)
		case *ir.ClosureExpr:
			for _, v := range n.Func.ClosureVars {
				reject(v.Canonical())
			}
		}
	})
	for m, name := range fixed {
		if !unknown[m] {
			names[m] = name
		}
	}
}

// lookupResult returns the reflect.Method local that as copies from the result
// temporaries of a reflect.Type.MethodByName call with a proven, non-invoking
// name. Unified IR assigns every tuple result through such temporaries.
func lookupResult(as *ir.AssignListStmt, p *staticNameProver) (*ir.Name, string, bool) {
	if as.Op() != ir.OAS2 || len(as.Lhs) == 0 || len(as.Rhs) == 0 {
		return nil, "", false
	}
	m, ok := as.Lhs[0].(*ir.Name)
	if !ok || m.Class != ir.PAUTO || m.Addrtaken() || !isReflectType(m.Type(), "Method") {
		return nil, "", false
	}
	name, ok := typeLookupName(as.Rhs[0], p)
	if !ok || isInvokingMethodName(name) {
		return nil, "", false
	}
	return m, name, true
}

// typeLookupName returns the proven name when x is the first result temporary
// of a reflect.Type.MethodByName call.
func typeLookupName(x ir.Node, p *staticNameProver) (string, bool) {
	for x.Op() == ir.OCONVNOP {
		x = x.(*ir.ConvExpr).X
	}
	tmp, ok := x.(*ir.Name)
	if !ok || !ir.IsAutoTmp(tmp) {
		return "", false
	}
	tuple, ok := tmp.Defn.(*ir.AssignListStmt)
	if !ok || tuple.Op() != ir.OAS2FUNC || len(tuple.Lhs) == 0 || len(tuple.Rhs) == 0 || tuple.Lhs[0] != tmp {
		return "", false
	}
	call, ok := tuple.Rhs[0].(*ir.CallExpr)
	if !ok {
		return "", false
	}
	switch call.Op() {
	case ir.OCALLINTER:
		if len(call.Args) != 1 {
			return "", false
		}
		dot, ok := call.Fun.(*ir.SelectorExpr)
		if !ok || dot.Sel.Name != "MethodByName" || !isReflectType(dot.X.Type(), "Type") {
			return "", false
		}
		if !standardReflectType(dot.X, dot, 0) {
			return "", false
		}
		return staticMethodNamePreWalk(call.Args[0], p)
	case ir.OCALLFUNC:
		if len(call.Args) != 2 {
			return "", false
		}
		callee := call.Fun
		if dot, ok := callee.(*ir.SelectorExpr); ok && dot.Op() == ir.OMETHEXPR {
			callee = dot.FuncName()
		}
		fn := ir.StaticCalleeName(callee)
		if fn == nil || fn.Sym() == nil || fn.Sym().Pkg == nil || fn.Sym().Pkg.Path != "reflect" {
			return "", false
		}
		if !strings.HasSuffix(fn.Sym().Name, ").MethodByName") {
			return "", false
		}
		return staticMethodNamePreWalk(call.Args[1], p)
	default:
		return "", false
	}
}

// standardReflectType reports whether x is known to hold reflect's own Type
// implementation. A custom implementation can override MethodByName even when
// its static type is the reflect.Type interface, so interface receivers and
// parameters remain unproven unless their reaching value is one of reflect's
// constructors or the concrete Value.Type method.
func standardReflectType(x, at ir.Node, depth int) bool {
	if x == nil || depth > 8 {
		return false
	}
	for x.Op() == ir.OCONVNOP {
		x = x.(*ir.ConvExpr).X
	}
	switch e := x.(type) {
	case *ir.ConvExpr:
		if e.Op() == ir.OCONVIFACE && isStandardReflectConcreteType(e.X.Type()) {
			return true
		}
	case *ir.InlinedCallExpr:
		if len(e.ReturnVars) == 1 {
			return standardReflectType(e.SingleResult(), at, depth+1)
		}
	case *ir.CallExpr:
		if fn := ir.StaticCalleeName(e.Fun); fn != nil {
			symName, _, _ := strings.Cut(types.ReflectSymName(fn.Sym()), "[")
			switch symName {
			case "TypeOf", "TypeFor", "PtrTo", "PointerTo", "SliceOf", "ArrayOf", "MapOf", "ChanOf", "FuncOf", "StructOf":
				return true
			}
		}
		dot, ok := e.Fun.(*ir.SelectorExpr)
		if !ok {
			return false
		}
		recv := dot.X.Type()
		if recv.IsPtr() {
			recv = recv.Elem()
		}
		if dot.Sel.Name == "Type" {
			return isReflectType(recv, "Value")
		}
		switch dot.Sel.Name {
		case "Elem", "Key", "In", "Out":
			return isReflectType(dot.X.Type(), "Type") && standardReflectType(dot.X, dot, depth+1)
		}
	case *ir.Name:
		if standardReflectTypeResult(e) {
			return true
		}
		if e.Class != ir.PAUTO || e.Addrtaken() || e.IsClosureVar() {
			return false
		}
		if ir.IsAutoTmp(e) {
			if as, ok := e.Defn.(*ir.AssignStmt); ok && as.X == e {
				return standardReflectType(as.Y, as, depth+1)
			}
		}
		if rhs, assign := findAssignRHS(e, at); rhs != nil {
			return standardReflectType(rhs, assign, depth+1)
		}
	}
	return false
}

// standardReflectTypeResult reports whether recv is the result temporary of
// an inlined reflect constructor whose dynamic Type implementation is known.
// In particular, inlining concrete Value.Type leaves its result as an
// InlFormal rather than a call expression.
func standardReflectTypeResult(recv *ir.Name) bool {
	if !recv.InlFormal() || !isReflectType(recv.Type(), "Type") {
		return false
	}
	pos := base.Ctxt.PosTable.Pos(recv.Pos())
	if pos.Base() == nil {
		return false
	}
	idx := pos.Base().InliningIndex()
	if idx < 0 {
		return false
	}
	inlName, _, _ := strings.Cut(base.Ctxt.InlTree.InlinedFunction(idx).Name, "[")
	switch inlName {
	case "reflect.Value.Type", "reflect.TypeOf", "reflect.TypeFor", "reflect.PtrTo", "reflect.PointerTo",
		"reflect.SliceOf", "reflect.ArrayOf", "reflect.MapOf", "reflect.ChanOf", "reflect.FuncOf", "reflect.StructOf":
		return true
	}
	return false
}

func isStandardReflectConcreteType(t *types.Type) bool {
	if t == nil || t.IsInterface() {
		return false
	}
	if t.IsPtr() {
		t = t.Elem()
	}
	return t.Sym() != nil && t.Sym().Pkg != nil && t.Sym().Pkg.Path == "reflect"
}

// staticNameProver memoizes proofs that a name is statically defined by a
// string constant during a single analyzePreWalk traversal.
//
// Cache lifetime: a prover is created in analyzePreWalk, used for that
// traversal, and discarded on return. It is never package-level, so it is
// not shared across concurrently compiled functions. Caching is sound
// because cached answers are pure functions of the pre-walk Defn links and
// the ReassignOracle Init snapshot, which do not change during the
// read-only analyzePreWalk traversal. The prover is discarded on return;
// only the final strings in staticMethodNames outlive it.
type staticNameProver struct {
	ro       *ir.ReassignOracle
	cache    map[*ir.Name]staticNameAnswer
	visiting map[*ir.Name]bool
	steps    int64
}

// staticNameAnswer is the result of proving a name. end is the terminal
// node reached by following qualifying Defn links, and ok reports whether
// that chain proves the name statically equal to a string-constant end:
// end is a string constant and no name on the chain from the proved name
// to end was reassigned.
type staticNameAnswer struct {
	end ir.Node
	ok  bool
}

// newStaticNameProver returns a prover backed by ro. The caller owns the
// prover's lifetime: it should be created in analyzePreWalk and discarded
// when that traversal returns (see staticNameProver).
func newStaticNameProver(ro *ir.ReassignOracle) *staticNameProver {
	return &staticNameProver{
		ro:       ro,
		cache:    make(map[*ir.Name]staticNameAnswer),
		visiting: make(map[*ir.Name]bool),
	}
}

// staticMethodNamePreWalk runs only in analyzePreWalk, before walk mutates
// fn. It reports whether arg is statically a string constant, using p to
// prove names.
func staticMethodNamePreWalk(arg ir.Node, p *staticNameProver) (string, bool) {
	if arg == nil {
		return "", false
	}
	if ir.IsConst(arg, constant.String) {
		return constant.StringVal(arg.Val()), true
	}
	name, ok := arg.(*ir.Name)
	if !ok {
		return "", false
	}
	ans := p.proof(name)
	if !ans.ok || ans.end == nil || !ir.IsConst(ans.end, constant.String) {
		return "", false
	}
	return constant.StringVal(ans.end.Val()), true
}

// proof returns the answer for start by iteratively following qualifying
// Defn links from start until it reaches a terminal node, a cached name,
// or a name already being visited (a cycle).
func (p *staticNameProver) proof(start *ir.Name) staticNameAnswer {
	if ans, cached := p.cache[start]; cached {
		return ans
	}

	var path []*ir.Name
	cur := ir.Node(start)
	var end ir.Node
	var ok bool

loop:
	for {
		name, isName := cur.(*ir.Name)
		if !isName {
			end = cur
			ok = cur != nil && ir.IsConst(cur, constant.String)
			break loop
		}
		if ans, cached := p.cache[name]; cached {
			end = ans.end
			ok = ans.ok
			break loop
		}
		if p.visiting[name] {
			end = cur
			ok = false
			break loop
		}
		if name.Class != ir.PAUTO || name.Curfn != ir.CurFunc {
			end = cur
			ok = false
			break loop
		}
		if name.IsClosureVar() || name.Byval() || name.Addrtaken() {
			end = cur
			ok = false
			break loop
		}
		def, isAssign := name.Defn.(*ir.AssignStmt)
		if !isAssign || def.Op() != ir.OAS || !def.Def || def.X != name {
			end = cur
			ok = false
			break loop
		}
		p.visiting[name] = true
		path = append(path, name)
		cur = def.Y
	}

	for i := len(path) - 1; i >= 0; i-- {
		delete(p.visiting, path[i])
		if ok {
			p.steps++
			if p.ro.Reassigned(path[i]) {
				ok = false
			}
		}
		p.cache[path[i]] = staticNameAnswer{end: end, ok: ok}
	}
	return staticNameAnswer{end: end, ok: ok}
}
