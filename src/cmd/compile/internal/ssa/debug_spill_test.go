// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ssa

import (
	"internal/testenv"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"cmd/compile/internal/ssa/ssabase"
	"cmd/compile/internal/ssa/ssaop"
)

// TestProcessValueStoreReg checks that OpStoreReg updates only slots currently
// in the spilled register and does not stop early at an absent slot.
func TestProcessValueStoreReg(t *testing.T) {
	t.Parallel()

	srcReg := &ssabase.Register{Num: 11}
	otherReg := &ssabase.Register{Num: 10}
	src := &Value{ID: 1, Op: ssaop.OpArgIntReg}
	spill := &Value{ID: 2, Op: ssaop.OpStoreReg, Args: []*Value{src}}

	f := &Func{
		RegAlloc: []Location{
			1: srcReg,
			2: LocalSlot{Off: 72},
		},
	}

	const (
		slotAbsent SlotID = iota
		slotStackOnly
		slotOtherReg
		slotSpilled
	)
	stackOff := func(off int32) StackOffset { return StackOffset(off<<1 | 1) }

	state := DebugState{
		F:            f,
		Slots:        make([]LocalSlot, 4),
		SlotVars:     []VarID{0, 1, 2, 3},
		StackOffset:  func(s LocalSlot) int32 { return int32(s.Off) },
		changedVars:  NewSparseSet(4),
		changedSlots: NewSparseSet(4),
		currentState: StateAtPC{
			slots: []VarLoc{
				slotAbsent:    {},
				slotStackOnly: {StackOffset: stackOff(8)},
				slotOtherReg:  {Registers: RegisterSet{}.AddReg(ssaop.Register(otherReg.Num)), StackOffset: stackOff(-168)},
				slotSpilled:   {Registers: RegisterSet{}.AddReg(ssaop.Register(srcReg.Num))},
			},
			registers: make([][]SlotID, 12),
		},
	}

	vSlots := []SlotID{slotStackOnly, slotOtherReg, slotAbsent, slotSpilled}
	if !state.processValue(spill, vSlots, nil) {
		t.Fatal("processValue returned changed=false, want true")
	}

	want := []VarLoc{
		slotAbsent:    {},
		slotStackOnly: {StackOffset: stackOff(8)},
		slotOtherReg:  {Registers: RegisterSet{}.AddReg(ssaop.Register(otherReg.Num)), StackOffset: stackOff(-168)},
		slotSpilled:   {Registers: RegisterSet{}.AddReg(ssaop.Register(srcReg.Num)), StackOffset: stackOff(72)},
	}
	for i, w := range want {
		if got := state.currentState.slots[i]; got != w {
			t.Errorf("slot %d = %+v, want %+v", i, got, w)
		}
	}
}

// TestStoreRegSpillLocationList checks that spilling a register parameter does
// not overwrite the stack location of another parameter that shares its value
// only on a later branch.
func TestStoreRegSpillLocationList(t *testing.T) {
	testenv.MustHaveGoBuild(t)
	t.Parallel()

	const src = `package p

//go:noinline
func sink(x int) int { return x + 1 }

//go:noinline
func f(p1, p2, p3, p4, p5, p6, p7, p8, a, b int) int {
	if p1 == 0 {
		return 0
	}
	r := sink(p1 + p2 + p3 + p4 + p5 + p6 + p7 + p8)
	if r == b {
		return sink(b) + a
	}
	b = a
	return sink(b)
}
`
	dir := t.TempDir()
	srcFile := filepath.Join(dir, "p.go")
	if err := os.WriteFile(srcFile, []byte(src), 0o666); err != nil {
		t.Fatal(err)
	}

	cmd := testenv.Command(t, testenv.GoToolPath(t), "tool", "compile", "-d=locationlists=2", "-o", filepath.Join(dir, "p.o"), srcFile)
	cmd.Dir = dir
	cmd.Env = append(os.Environ(), "GOOS=linux", "GOARCH=amd64", "GOSSAFUNC=f")
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("compile failed: %v\n%s", err, out)
	}

	var aSpilled bool
	for line := range strings.SplitSeq(string(out), "\n") {
		if strings.Contains(line, "a[int] spilled to stack location a[int]@") {
			aSpilled = true
		}
		if strings.Contains(line, "b[int] spilled to stack location a[int]@") {
			t.Errorf("unexpected spill of a attributed to b: %s", line)
		}
	}
	if !aSpilled {
		t.Fatalf("expected register parameter a to spill in test function:\n%s", out)
	}
}
