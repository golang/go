// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package walk

import (
	"go/constant"
	"testing"

	"cmd/compile/internal/ir"
	"cmd/compile/internal/typecheck"
	"cmd/compile/internal/types"
	"cmd/internal/src"
)

func TestReflectOptRetainsFoldedIndexEffects(t *testing.T) {
	fn := regionTestFn()
	defer func() { ir.CurFunc = nil }()

	intType := types.Types[types.TINT]
	strType := types.Types[types.TSTRING]
	structTyp := eqPinStruct(t)

	step1 := typecheck.TempAt(src.NoXPos, fn, intType)
	step2 := typecheck.TempAt(src.NoXPos, fn, intType)
	stmt1 := typecheck.Stmt(ir.NewAssignStmt(src.NoXPos, step1, logosTypedConst(src.NoXPos, intType, constant.MakeInt64(11))))
	stmt2 := typecheck.Stmt(ir.NewAssignStmt(src.NoXPos, step2, logosTypedConst(src.NoXPos, intType, constant.MakeInt64(22))))

	foldedIdx := ir.InitExpr(ir.Nodes{stmt1}, logosTypedConst(src.NoXPos, intType, constant.MakeInt64(0)))
	foldedIdx2 := ir.InitExpr(ir.Nodes{stmt2}, foldedIdx)
	val, idxInit, ok := logosConstIntWithInit(foldedIdx2)
	if !ok || val != 0 || len(idxInit) != 2 || idxInit[0] != stmt2 || idxInit[1] != stmt1 {
		t.Fatalf("logosConstIntWithInit = (%d, %v, %v), want (0, [stmt2, stmt1], true)", val, idxInit, ok)
	}

	foldedKey := ir.InitExpr(ir.Nodes{stmt1}, logosTypedConst(src.NoXPos, strType, constant.MakeString("ID")))
	sval, keyInit, ok := logosConstStringWithInit(foldedKey)
	if !ok || sval != "ID" || len(keyInit) != 1 || keyInit[0] != stmt1 {
		t.Fatalf("logosConstStringWithInit = (%q, %v, %v), want (\"ID\", [stmt1], true)", sval, keyInit, ok)
	}

	recvTmp := typecheck.TempAt(src.NoXPos, fn, structTyp)
	impureRecv := ir.InitExpr(ir.Nodes{stmt1}, recvTmp)
	wrappedSel, ok := logosWrapValueStep(src.NoXPos, nil, impureRecv, types.LocalPkg.Lookup("ID"), ir.Nodes{stmt2})
	if !ok || len(wrappedSel.Init()) != 2 || wrappedSel.Init()[1] != stmt2 {
		t.Fatalf("logosWrapValueStep init = %v (ok=%v), want receiver eval followed by stmt2", wrappedSel.Init(), ok)
	}
	firstAs, ok := wrappedSel.Init()[0].(*ir.AssignStmt)
	if !ok || firstAs.Y != impureRecv {
		t.Fatalf("logosWrapValueStep init[0] = %v, want receiver temp assignment before index init", wrappedSel.Init()[0])
	}

	pureSel, ok := logosWrapValueStep(src.NoXPos, nil, recvTmp, types.LocalPkg.Lookup("ID"), ir.Nodes{stmt2})
	if !ok || len(pureSel.Init()) != 2 || pureSel.Init()[1] != stmt2 {
		t.Fatalf("logosWrapValueStep pure init = %v (ok=%v), want receiver snapshot followed by stmt2", pureSel.Init(), ok)
	}
	pureAs, ok := pureSel.Init()[0].(*ir.AssignStmt)
	if !ok || pureAs.Y != recvTmp {
		t.Fatalf("logosWrapValueStep pure init[0] = %v, want receiver snapshot before index init", pureSel.Init()[0])
	}

	var emitted ir.Nodes
	logosEmitEffects(&emitted, src.NoXPos, []logosReflectEffect{
		{expr: recvTmp},
		{expr: impureRecv},
		{stmt: stmt2},
	}, nil, nil)
	if len(emitted) != 2 || emitted[1] != stmt2 {
		t.Fatalf("logosEmitEffects = %v, want [blankAssign(impureRecv), stmt2]", emitted)
	}
}
