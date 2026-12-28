// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package inline

import (
	"cmd/compile/internal/base"
	"cmd/compile/internal/ir"
)

var logosRecursiveMarks = make(map[*ir.Func]bool)

func logosNoteSCC(funcs []*ir.Func) {
	for _, fn := range funcs {
		logosRecursiveMarks[fn] = true
	}
}

func logosBudgetFor(fn *ir.Func, def int32) int32 {
	if base.Debug.InlBudget == 0 {
		return def
	}
	if base.Flag.CompilingRuntime {
		return def
	}
	if fn != nil && fn.Pragma&ir.Nosplit != 0 {
		// A raised budget can inline a multi-call tree that pushes a
		// nosplit function past the 792-byte StackNosplit chain limit.
		return def
	}
	if base.Debug.InlRecursiveBudget != 0 && logosRecursiveMarks[fn] {
		return int32(base.Debug.InlRecursiveBudget)
	}
	return int32(base.Debug.InlBudget)
}

func logosConservativeBudget(fn *ir.Func) int32 {
	if base.Debug.InlBudget == 0 || base.Flag.CompilingRuntime || fn == nil {
		return 0
	}
	if fn.Pragma&ir.Nosplit != 0 {
		return 0
	}
	return int32(inlineMaxBudget)
}

func logosConservativeCallCost(calleeCost, extraCost int32) int32 {
	if calleeCost > extraCost {
		return extraCost
	}
	return calleeCost
}

func logosBigFunctionNodes(fn *ir.Func, def int) int {
	if base.Flag.CompilingRuntime {
		return def
	}
	if fn != nil && (fn.Pragma&ir.Nosplit != 0 || logosRecursiveMarks[fn]) {
		return def
	}
	if base.Debug.LogosOpt > 0 {
		return 10000
	}
	if base.Debug.LogosO2 > 0 {
		return 6500
	}
	return def
}

func logosBigCallerMaxCost(caller, callee *ir.Func, def int32) int32 {
	if base.Flag.CompilingRuntime {
		return def
	}
	if caller != nil && (caller.Pragma&ir.Nosplit != 0 || logosRecursiveMarks[caller]) {
		return def
	}
	if callee != nil && (callee.Pragma&ir.Nosplit != 0 || logosRecursiveMarks[callee]) {
		return def
	}
	var capCost int32
	switch {
	case base.Debug.LogosOpt > 0:
		capCost = 80
	case base.Debug.LogosO2 > 0:
		capCost = 40
	default:
		return def
	}
	return min(capCost, logosBudgetFor(callee, int32(inlineMaxBudget)))
}
