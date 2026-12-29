// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package logos

import (
	"fmt"
	"slices"

	"cmd/compile/internal/base"
	"cmd/compile/internal/syntax"
	"cmd/compile/internal/types2"
)

type ctReceiver struct {
	pos     syntax.Pos
	display string
	typ     types2.Type
}

type ctReceiverSurvey struct {
	pkg         *packageLower
	diagnostics []string
	binders     map[types2.Object]types2.Type
}

func (pkg *packageLower) checkEjectPromotions() {
	s := ctReceiverSurvey{pkg: pkg}
	for _, file := range pkg.files {
		s.inspect(pkg.info, file)
	}
	for _, inst := range pkg.info.LogosCtInst {
		s.emittedType(inst.Decl.Pos(), inst.Sig)
		clear(s.binders)
		if len(inst.Decl.TParamList) != 0 {
			scope := types2.NewFunc(inst.Decl.Pos(), inst.Pkg, inst.Sym, inst.Sig).Scope()
			if s.binders == nil {
				s.binders = make(map[types2.Object]types2.Type)
			}
			for _, param := range inst.Decl.TParamList {
				if binder := scope.Lookup(param.Name.Value); binder != nil {
					s.binders[binder] = binder.Type()
				}
			}
		}
		s.inspect(inst.Info, inst.Decl.Body)
	}
	s.report()
}

func (s *ctReceiverSurvey) report() {
	slices.Sort(s.diagnostics)
	for _, msg := range slices.Compact(s.diagnostics) {
		base.Errorf("%s", msg)
	}
}

func (s *ctReceiverSurvey) inspect(info *types2.Info, root syntax.Node) {
	var declared *syntax.StructType
	syntax.Inspect(root, func(n syntax.Node) bool {
		switch n := n.(type) {
		case *syntax.FuncDecl:
			if def := s.pkg.ctExp.byDecl[n]; def != nil {
				if n.Recv == nil && def.obj.Exported() {
					for _, field := range n.TParamList {
						s.inspect(info, field)
					}
					s.inspect(info, n.Type)
				}
				return false
			}
		case syntax.Stmt:
			return s.liveStatement(info, n)
		case *syntax.TypeDecl:
			switch rhs := syntax.Unparen(n.Type).(type) {
			case *syntax.StructType:
				declared = rhs
			case *syntax.AssertedStruct:
				declared = rhs.Struct
			}
			if recv := ctEmbeddingReceiver(info.Defs[n.Name]); recv != nil {
				s.add(ctReceiver{recv.Pos(), recv.Name(), recv.Type()})
			}
		case *syntax.StructType:
			if n != declared {
				st, _ := info.TypeOf(n).(*types2.Struct)
				s.anonymous(n.Pos(), st)
			}
		case *syntax.Name:
			if t := s.binders[info.Uses[n]]; t != nil {
				s.emittedType(n.Pos(), t)
			}
		case *syntax.SelectorExpr:
			name, ok := n.X.(*syntax.Name)
			if tv := info.Types[n]; ok && tv.IsType() {
				if _, field := info.Uses[name].(*types2.Var); field {
					s.emittedType(n.Pos(), tv.Type)
					return false
				}
			}
		case *syntax.CallExpr:
			if info.LogosCtSilentError[n] || info.LogosTagGet[n].Value != nil {
				return false
			}
			switch cfComptimeCall(n, info) {
			case "TypeOf", "Fields":
				return false
			case "IsStruct", "IsArray", "IsInterface", "IsPointer", "IsSlice", "IsMap",
				"IsChan", "IsFunc", "IsBasic",
				"Len", "SizeOf", "AlignOf", "HasPointers", "HasUnexported",
				"TypeName", "TypeString", "PkgPath", "KindString",
				"Comparable", "NumField", "Bits",
				"Implements", "AssignableTo", "ConvertibleTo":
				_, folded := typeConst(info, n)
				return !folded
			}
		case *syntax.IndexExpr:
			if cfComptimeElem(n, info) {
				s.emittedType(n.Pos(), info.TypeOf(n))
				return false
			}
			var site *syntax.Name
			switch x := syntax.Unparen(n.X).(type) {
			case *syntax.Name:
				site = x
			case *syntax.SelectorExpr:
				site = x.Sel
			case *syntax.OptSelectExpr:
				site = x.Sel
			}
			if id := info.LogosCtSiteKeys[site]; id != "" && s.pkg.ctEjectNames()[id] != "" {
				s.inspect(info, n.X)
				return false
			}
		}
		return true
	})
}

func (s *ctReceiverSurvey) liveStatement(info *types2.Info, stmt syntax.Stmt) bool {
	if info.LogosConstIfDead[stmt] {
		return false
	}
	switch n := stmt.(type) {
	case *syntax.ConstIfStmt:
		if live, _ := cfLiveBranch(n, info); live != nil {
			s.inspect(info, live)
		}
	case *syntax.ConstSwitchStmt:
		sel, static := types2.LogosConstSelectedCase(info, n)
		if !static {
			return true
		}
		if sel != nil {
			for _, child := range sel.Body {
				s.inspect(info, child)
			}
		}
	case *syntax.ConstForStmt:
		if loop := info.LogosConstFor[n]; loop != nil {
			for _, iter := range loop.Iterations {
				if iter != nil {
					s.inspect(iter, n.Body)
				}
			}
		}
	default:
		return true
	}
	return false
}

func (s *ctReceiverSurvey) emittedType(pos syntax.Pos, typ types2.Type) {
	switch t := typ.(type) {
	case *types2.Signature:
		s.emittedType(pos, t.Params())
		s.emittedType(pos, t.Results())
	case *types2.Tuple:
		for i := range t.Len() {
			v := t.At(i)
			s.emittedType(v.Pos(), v.Type())
		}
	case *types2.Struct:
		s.anonymous(pos, t)
		for i := range t.NumFields() {
			f := t.Field(i)
			s.emittedType(f.Pos(), f.Type())
		}
	case *types2.Interface:
		for i := range t.NumExplicitMethods() {
			m := t.ExplicitMethod(i)
			s.emittedType(m.Pos(), m.Type())
		}
		for i := range t.NumEmbeddeds() {
			s.emittedType(pos, t.EmbeddedType(i))
		}
	case interface{ TypeArgs() *types2.TypeList }:
		args := t.TypeArgs()
		for i := range args.Len() {
			s.emittedType(pos, args.At(i))
		}
	case *types2.Map:
		s.emittedType(pos, t.Key())
		s.emittedType(pos, t.Elem())
	case interface{ Elem() types2.Type }:
		s.emittedType(pos, t.Elem())
	case *types2.Option:
		s.emittedType(pos, t.Elem)
	case *types2.ConstView:
		s.emittedType(pos, t.Elem)
	case *types2.ReadonlyDescendants:
		s.emittedType(pos, t.Elem)
	case *types2.LogosTuple:
		for i := range t.Len() {
			s.emittedType(pos, t.Elem(i))
		}
	}
}

func (s *ctReceiverSurvey) anonymous(pos syntax.Pos, st *types2.Struct) {
	if st == nil || !ctHasEmbeddedField(st) {
		return
	}
	name := types2.TypeString(st, types2.RelativeTo(s.pkg.tpkg))
	s.add(ctReceiver{pos, name, st})
}

func (s *ctReceiverSurvey) add(recv ctReceiver) {
	s.diagnostics = s.pkg.checkEjectReceiver(recv, s.diagnostics)
}

func ctEmbeddingReceiver(obj types2.Object) *types2.TypeName {
	recv, ok := obj.(*types2.TypeName)
	if !ok || recv.Name() == "_" {
		return nil
	}
	t := types2.Unalias(recv.Type())
	if named, ok := t.(*types2.Named); ok && named.Obj() != recv {
		return nil
	}
	st, ok := structUnderlying(t).(*types2.Struct)
	if !ok {
		return nil
	}
	if ctHasEmbeddedField(st) {
		return recv
	}
	return nil
}

func ctHasEmbeddedField(st *types2.Struct) bool {
	for i := range st.NumFields() {
		if st.Field(i).Embedded() {
			return true
		}
	}
	return false
}

type ctPromotionPath struct {
	viaPointer    bool
	multiplePaths bool
}

type ctPromotionLevel map[types2.Type]ctPromotionPath

func (next ctPromotionLevel) embed(t types2.Type, path ctPromotionPath) {
	t = types2.Unalias(t)
	if ptr, ok := t.(*types2.Pointer); ok {
		path.viaPointer = true
		t = types2.Unalias(ptr.Elem())
	}
	if named, ok := t.(*types2.Named); ok {
		t = named.Origin()
	}
	if _, duplicate := next[t]; duplicate {
		path.multiplePaths = true
	}
	next[t] = path
}

type ctPromotionWinner struct {
	depth      int
	method     *types2.Func
	viaPointer bool
}

type ctPromotionSearch struct {
	pkg         *packageLower
	depth       int
	surviving   map[string]ctPromotionWinner
	erasedDepth map[string]int
}

func (s *ctPromotionSearch) retain(obj types2.Object, path ctPromotionPath) {
	id := obj.Id()
	prev, found := s.surviving[id]
	if found && prev.depth < s.depth {
		return
	}
	var uniqueMethod *types2.Func
	if !found && !path.multiplePaths {
		uniqueMethod, _ = obj.(*types2.Func)
	}
	s.surviving[id] = ctPromotionWinner{s.depth, uniqueMethod, path.viaPointer}
}

func (pkg *packageLower) ctErasedMethod(m *types2.Func) bool {
	if m.Pkg() == pkg.tpkg {
		return pkg.ctExp.byObj[m] != nil
	}
	if imported := pkg.info.LogosCtImport; imported != nil && m.Signature().RecvTypeParams().Len() != 0 {
		generic, ok := imported(m)
		return ok && generic.Decl != nil
	}
	return false
}

func (s *ctPromotionSearch) declaredMethods(named *types2.Named, path ctPromotionPath) {
	for i := range named.NumMethods() {
		m := named.Method(i)
		if m.Name() == "_" || m.Signature().TypeParams().Len() != 0 {
			continue
		}
		if !s.pkg.ctErasedMethod(m) {
			s.retain(m, path)
			continue
		}
		id := m.Id()
		if _, known := s.erasedDepth[id]; !known {
			s.erasedDepth[id] = s.depth
		}
	}
}

func (s *ctPromotionSearch) collect(t types2.Type, path ctPromotionPath, next ctPromotionLevel) {
	if named, ok := t.(*types2.Named); ok {
		s.declaredMethods(named, path)
	}
	switch u := t.Underlying().(type) {
	case *types2.Struct:
		for i := range u.NumFields() {
			f := u.Field(i)
			s.retain(f, path)
			if f.Embedded() {
				next.embed(f.Type(), path)
			}
		}
	case *types2.Interface:
		for i := range u.NumMethods() {
			s.retain(u.Method(i), path)
		}
	}
}

func (pkg *packageLower) checkEjectReceiver(recv ctReceiver, diagnostics []string) []string {
	s := ctPromotionSearch{
		pkg:         pkg,
		surviving:   make(map[string]ctPromotionWinner),
		erasedDepth: make(map[string]int),
	}
	level := ctPromotionLevel{types2.Unalias(recv.typ): {}}
	next := make(ctPromotionLevel)
	seen := make(map[types2.Type]bool)
	for ; len(level) != 0; s.depth++ {
		for t, path := range level {
			if !seen[t] {
				seen[t] = true
				s.collect(t, path, next)
			}
		}
		clear(level)
		level, next = next, level
	}
	for id, depth := range s.erasedDepth {
		w := s.surviving[id]
		if w.method == nil || w.depth < depth {
			continue
		}
		where := "the value and its pointer"
		if _, ptr := types2.Unalias(w.method.Signature().Recv().Type()).(*types2.Pointer); ptr && !w.viaPointer {
			where = "the pointer only"
		}
		diagnostics = append(diagnostics, fmt.Sprintf("%s: [portability::eject_method_promotion] removing a comptime method would expose %s.%s as a promoted runtime method on %s", recv.pos, recv.display, w.method.Name(), where))
	}
	return diagnostics
}
