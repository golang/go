// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ssa

import (
	"cmd/internal/obj"
	"strings"
)

// logosIsCPUFeatureBranch reports whether b branches directly on a runtime or
// internal/cpu hardware-capability flag, which must never be speculatively fused.
func logosIsCPUFeatureBranch(b *Block) bool {
	if b.Kind != BlockIf || len(b.Controls) == 0 {
		return false
	}
	c := b.Controls[0]
	if c.Op == OpNot {
		c = c.Args[0]
	}
	if c.Op == OpHasCPUFeature {
		return true
	}
	if c.Op != OpLoad || len(c.Args) == 0 {
		return false
	}
	p := c.Args[0]
	if p.Op == OpOffPtr && len(p.Args) > 0 {
		p = p.Args[0]
	}
	if p.Op != OpAddr {
		return false
	}
	sym, ok := p.Aux.(*obj.LSym)
	if !ok || sym == nil {
		return false
	}
	return strings.HasPrefix(sym.Name, "internal/cpu.") ||
		strings.HasPrefix(sym.Name, "runtime.x86Has") ||
		strings.HasPrefix(sym.Name, "runtime.arm") ||
		strings.HasPrefix(sym.Name, "runtime.loong64Has") ||
		strings.HasPrefix(sym.Name, "runtime.riscv64Has")
}

// logosBranchElimValueCount counts real speculative instructions in b,
// excluding zero-code inline markers and SSA copies at O2 and O3.
func logosBranchElimValueCount(b *Block) int {
	if !logosO2Enabled() {
		return len(b.Values)
	}
	n := 0
	for _, v := range b.Values {
		if v.Op == OpInlMark || v.Op == OpCopy {
			continue
		}
		n++
	}
	return n
}

func logosBranchElimMaxFuseInsts() int {
	if logosO3Enabled() {
		return 4
	}
	if logosO2Enabled() {
		return 3
	}
	return 2
}

func logosBranchElimMaxElseInsts() int {
	if logosO3Enabled() {
		return 2
	}
	return 1
}

func logosBranchElimAMD64MaxCost() int {
	if logosO3Enabled() {
		return 4
	}
	if logosO2Enabled() {
		return 3
	}
	return 2
}
