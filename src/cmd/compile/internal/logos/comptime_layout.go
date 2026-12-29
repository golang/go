// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package logos

import (
	"go/constant"
	"go/token"
	"strconv"

	"cmd/compile/internal/base"
	"cmd/compile/internal/syntax"
	"cmd/compile/internal/types2"
)

func cfCallSpan(ctx cfCtx, call *syntax.CallExpr) (int, int) {
	start := offAt(ctx.starts, syntax.StartPos(call))
	end := cfExactEnd(ctx, call.Fun)
	depth := 0
	scanSegment(ctx.buf.b, end, len(ctx.buf.b), func(t tok) bool {
		switch t.kind {
		case token.LPAREN:
			depth++
		case token.RPAREN:
			depth--
			if depth < 0 {
				return false
			}
			if depth == 0 {
				end = t.end
				return false
			}
		case token.COMMENT:
		default:
			return depth > 0
		}
		return true
	})
	return start, end
}

func isComptimeFoldableCallName(name string) bool {
	switch name {
	case "IsStruct", "IsArray", "IsInterface", "IsPointer", "IsSlice", "IsMap",
		"IsChan", "IsFunc", "IsBasic",
		"Len", "SizeOf", "AlignOf", "HasPointers", "HasUnexported",
		"TypeName", "TypeString", "PkgPath", "KindString",
		"Comparable", "NumField", "Bits",
		"Implements", "AssignableTo", "ConvertibleTo":
		return true
	}
	return false
}

func isComptimeMetaCallName(name string) bool {
	switch name {
	case "TypeName", "TypeString", "PkgPath", "KindString",
		"Comparable", "NumField", "Bits",
		"Implements", "AssignableTo", "ConvertibleTo":
		return true
	}
	return false
}

// comptimeCallConst extracts the pre-conversion untyped constant value for a
// compile-time intrinsic call, recovering exact integer counts for NumField,
// Bits, and layout constants even when contextual assignment converted
// Info.Types[call] to float or complex.
func comptimeCallConst(call *syntax.CallExpr, info *types2.Info) (constant.Value, bool) {
	if call == nil || info == nil {
		return nil, false
	}
	switch cfComptimeCall(call, info) {
	case "NumField":
		if idx, ok := syntax.Unparen(call.Fun).(*syntax.IndexExpr); ok {
			if targs := syntax.UnpackListExpr(idx.Index); len(targs) == 1 {
				if n, ok := types2.LogosComptimeNumField(info.TypeOf(targs[0])); ok {
					return constant.MakeInt64(n), true
				}
			}
		}
	case "Bits":
		if idx, ok := syntax.Unparen(call.Fun).(*syntax.IndexExpr); ok {
			if targs := syntax.UnpackListExpr(idx.Index); len(targs) == 1 {
				if n, ok := types2.LogosComptimeFixedBits(info.TypeOf(targs[0])); ok {
					return constant.MakeInt64(n), true
				}
			}
		}
	}
	v, ok := typeConst(info, call)
	if !ok || v == nil || v.Kind() == constant.Unknown {
		return nil, false
	}
	if v.Kind() == constant.Float || v.Kind() == constant.Complex {
		if iv := constant.ToInt(v); iv.Kind() == constant.Int {
			return iv, true
		}
	}
	return v, true
}

func (fl *fileLower) cfConstExprAndSpelling(pos syntax.Pos, v constant.Value) (syntax.Expr, string) {
	if v.Kind() == constant.Float || v.Kind() == constant.Complex {
		if iv := constant.ToInt(v); iv.Kind() == constant.Int {
			v = iv
		}
	}
	switch v.Kind() {
	case constant.Int:
		s := v.ExactString()
		return litOf(pos, s, syntax.IntLit), s
	case constant.String:
		s := strconv.Quote(constant.StringVal(v))
		return litOf(pos, s, syntax.StringLit), s
	case constant.Bool:
		// Always emit parenthesized untyped boolean comparisons so shadowing of
		// predeclared true/false (including inside a single const-for iteration)
		// can never rebind the lowered constant to a local variable.
		b := constant.BoolVal(v)
		op := syntax.Neq
		text := "(0 != 0)"
		if b {
			op = syntax.Eql
			text = "(0 == 0)"
		}
		zero := litOf(pos, "0", syntax.IntLit)
		return at(&syntax.ParenExpr{X: at(&syntax.Operation{Op: op, X: zero, Y: litOf(pos, "0", syntax.IntLit)}, pos)}, pos), text
	default:
		base.Fatalf("logos: unexpected comptime constant %v at %s", v, pos)
		return nil, ""
	}
}

// lowerComptimeMeta lowers concrete compile-time metadata calls
// (TypeName, TypeString, PkgPath, KindString, Comparable, NumField, Bits,
// Implements, AssignableTo, ConvertibleTo) in non-generic declarations and
// expressions to plain Go constant literals and records their eject splices.
func (fl *fileLower) lowerComptimeMeta() {
	info := fl.pkg.info
	ctx := cfCtx{buf: fl.srcMap, starts: fl.start}
	var done map[*syntax.Name]bool
	var visit func(syntax.Node) bool
	visit = func(n syntax.Node) bool {
		if n == nil {
			return false
		}
		if st, ok := n.(syntax.Stmt); ok && info.LogosConstIfDead[st] {
			return false
		}
		switch n := n.(type) {
		case *syntax.FuncDecl:
			if fl.pkg.ctExp != nil {
				if def := fl.pkg.ctExp.byDecl[n]; def != nil && !def.forward {
					return false
				}
			}
		case *syntax.ConstIfStmt:
			if live, ok := cfLiveBranch(n, info); ok {
				if live != nil {
					syntax.Inspect(live, visit)
				}
				return false
			}
		case *syntax.CallExpr:
			name := cfComptimeCall(n, info)
			if !isComptimeMetaCallName(name) {
				return true
			}
			v, ok := comptimeCallConst(n, info)
			if !ok {
				return true
			}
			repl, text := fl.cfConstExprAndSpelling(n.Pos(), v)
			fl.stageReplacement(n, repl)
			s, e := cfCallSpan(ctx, n)
			fl.add(s, e, keepComments(fl.src, s, e, text))
			fun := syntax.Unparen(n.Fun)
			if idx, ok := fun.(*syntax.IndexExpr); ok {
				fun = idx.X
			}
			if sel, ok := fun.(*syntax.SelectorExpr); ok {
				if qn, ok := sel.X.(*syntax.Name); ok {
					if done == nil {
						done = make(map[*syntax.Name]bool)
					}
					done[qn] = true
				}
			}
			return false
		}
		return true
	}
	syntax.Inspect(fl.file, visit)
	if len(fl.stagedReplacements) > 0 {
		fl.flushOuterFirst()
		fl.dropComptimeImport(done)
	}
}
