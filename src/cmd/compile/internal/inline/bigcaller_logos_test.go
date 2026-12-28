// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package inline

import (
	"testing"

	"cmd/compile/internal/base"
	"cmd/compile/internal/ir"
)

func TestLogosBigCallerScaling(t *testing.T) {
	isolateRecursiveState(t)
	oldO2, oldOpt := base.Debug.LogosO2, base.Debug.LogosOpt
	oldBudget, oldRec := base.Debug.InlBudget, base.Debug.InlRecursiveBudget
	oldRuntime := base.Flag.CompilingRuntime
	t.Cleanup(func() {
		base.Debug.LogosO2 = oldO2
		base.Debug.LogosOpt = oldOpt
		base.Debug.InlBudget = oldBudget
		base.Debug.InlRecursiveBudget = oldRec
		base.Flag.CompilingRuntime = oldRuntime
	})

	caller, callee := new(ir.Func), new(ir.Func)
	nosplitFn := new(ir.Func)
	nosplitFn.Pragma |= ir.Nosplit
	recFn := new(ir.Func)
	logosNoteSCC([]*ir.Func{recFn})

	// O1 baseline
	base.Debug.LogosO2, base.Debug.LogosOpt, base.Debug.InlBudget = 0, 0, 0
	base.Flag.CompilingRuntime = false
	if got := logosBigFunctionNodes(caller, inlineBigFunctionNodes); got != 5000 {
		t.Fatalf("O1 nodes = %d, want 5000", got)
	}
	if got := logosBigCallerMaxCost(caller, callee, inlineBigFunctionMaxCost); got != 20 {
		t.Fatalf("O1 maxCost = %d, want 20", got)
	}

	// O2 tier
	base.Debug.LogosO2, base.Debug.LogosOpt, base.Debug.InlBudget = 1, 0, 120
	if got := logosBigFunctionNodes(caller, inlineBigFunctionNodes); got != 6500 {
		t.Fatalf("O2 nodes = %d, want 6500", got)
	}
	if got := logosBigCallerMaxCost(caller, callee, inlineBigFunctionMaxCost); got != 40 {
		t.Fatalf("O2 maxCost = %d, want 40", got)
	}

	// O3 tier
	base.Debug.LogosO2, base.Debug.LogosOpt, base.Debug.InlBudget, base.Debug.InlRecursiveBudget = 0, 1, 400, 80
	if got := logosBigFunctionNodes(caller, inlineBigFunctionNodes); got != 10000 {
		t.Fatalf("O3 nodes = %d, want 10000", got)
	}
	if got := logosBigCallerMaxCost(caller, callee, inlineBigFunctionMaxCost); got != 80 {
		t.Fatalf("O3 maxCost = %d, want 80", got)
	}

	// Explicit low budget caps big-caller ceiling
	base.Debug.InlBudget = 15
	if got := logosBigCallerMaxCost(caller, callee, inlineBigFunctionMaxCost); got != 15 {
		t.Fatalf("capped maxCost = %d, want 15", got)
	}
	base.Debug.InlBudget = 400

	// Safety exclusions: nosplit, recursive SCC, and CompilingRuntime
	if got := logosBigFunctionNodes(nosplitFn, inlineBigFunctionNodes); got != 5000 {
		t.Fatalf("nosplit nodes = %d, want 5000", got)
	}
	if got := logosBigCallerMaxCost(nosplitFn, callee, inlineBigFunctionMaxCost); got != 20 {
		t.Fatalf("nosplit caller maxCost = %d, want 20", got)
	}
	if got := logosBigCallerMaxCost(caller, nosplitFn, inlineBigFunctionMaxCost); got != 20 {
		t.Fatalf("nosplit callee maxCost = %d, want 20", got)
	}
	if got := logosBigFunctionNodes(recFn, inlineBigFunctionNodes); got != 5000 {
		t.Fatalf("recursive nodes = %d, want 5000", got)
	}
	if got := logosBigCallerMaxCost(recFn, callee, inlineBigFunctionMaxCost); got != 20 {
		t.Fatalf("recursive caller maxCost = %d, want 20", got)
	}
	if got := logosBigCallerMaxCost(caller, recFn, inlineBigFunctionMaxCost); got != 20 {
		t.Fatalf("recursive callee maxCost = %d, want 20", got)
	}
	base.Flag.CompilingRuntime = true
	if got := logosBigFunctionNodes(caller, inlineBigFunctionNodes); got != 5000 {
		t.Fatalf("runtime nodes = %d, want 5000", got)
	}
	if got := logosBigCallerMaxCost(caller, callee, inlineBigFunctionMaxCost); got != 20 {
		t.Fatalf("runtime maxCost = %d, want 20", got)
	}
}
