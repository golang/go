// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ssadebug

import (
	"slices"
	"testing"

	"cmd/compile/internal/ir"
	"cmd/compile/internal/ssa"
	"cmd/compile/internal/types"
)

func TestCoalesceVarLocs(t *testing.T) {
	t.Parallel()

	v1 := &ssa.Value{ID: 1}
	v2 := &ssa.Value{ID: 2}
	v3 := &ssa.Value{ID: 3}
	t8 := types.TypeMask
	t16 := types.TypeInt128

	type piece struct {
		typ  *types.Type
		vals []*ssa.Value
	}

	state := &ssa.DebugState{
		VarParts: make(map[*ir.Name][]ssa.SlotID),
	}
	f := &ssa.Func{
		NamedValues: make(map[ssa.LocalSlot][]*ssa.Value),
	}
	var varDefs []*ir.Name

	addVar := func(hasVarDef bool, pieces ...piece) int32 {
		n := new(ir.Name)
		varID := int32(len(state.Vars))
		state.Vars = append(state.Vars, n)
		var slots []ssa.SlotID
		for i, p := range pieces {
			slot := ssa.LocalSlot{N: n, Type: p.typ, Off: int64(i) * 8}
			slotID := ssa.SlotID(len(state.Slots))
			state.Slots = append(state.Slots, slot)
			state.SlotVars = append(state.SlotVars, ssa.VarID(varID))
			slots = append(slots, slotID)
			if p.vals != nil {
				f.NamedValues[slot] = p.vals
			}
		}
		state.VarParts[n] = slots
		state.VarSlots = append(state.VarSlots, slots)
		if hasVarDef {
			varDefs = append(varDefs, n)
		}
		return varID
	}

	// Single-piece copies and OpVarDef variables sharing the same value.
	vVarDefFirst := addVar(true, piece{t8, []*ssa.Value{v1}})
	vPtr := addVar(false, piece{t8, []*ssa.Value{v1}})
	addVar(false, piece{t8, []*ssa.Value{v1}})
	vVarDefLater := addVar(true, piece{t8, []*ssa.Value{v1}})

	// Different piece size with the same naming value must not coalesce.
	vWide := addVar(false, piece{t16, []*ssa.Value{v1}})

	// Multi-piece variables after vPtr shares piece 0 (unsafe.Slice pattern).
	vSlice1 := addVar(false, piece{t8, []*ssa.Value{v1}}, piece{t8, []*ssa.Value{v2}})
	addVar(false, piece{t8, []*ssa.Value{v1}}, piece{t8, []*ssa.Value{v2}})
	vSliceDiff := addVar(false, piece{t8, []*ssa.Value{v1}}, piece{t8, []*ssa.Value{v3}})

	// Multi-value slots coalesce only on identical value order.
	vMulti1 := addVar(false, piece{t8, []*ssa.Value{v1, v2}})
	addVar(false, piece{t8, []*ssa.Value{v1, v2}})
	vMultiRev := addVar(false, piece{t8, []*ssa.Value{v2, v1}})

	// Unnamed variables never coalesce.
	vEmpty1 := addVar(false, piece{t8, nil})
	vEmpty2 := addVar(false, piece{t8, nil})

	want := []int32{
		vVarDefFirst, // has OpVarDef
		vPtr,         // tracked
		vPtr,         // uses vPtr's location
		vVarDefLater, // has OpVarDef
		vWide,        // different piece size
		vSlice1,      // tracked (not blocked by vPtr on piece 0)
		vSlice1,      // uses vSlice1's location
		vSliceDiff,   // different second piece
		vMulti1,      // tracked
		vMulti1,      // uses vMulti1's location
		vMultiRev,    // different value order
		vEmpty1,      // unnamed
		vEmpty2,      // unnamed
	}

	buf := make([]int32, 3*len(state.Vars)+1)
	locFor := buf[:len(state.Vars)]
	coalesceVarLocs(state, f, varDefs, locFor, buf[len(state.Vars):])
	if !slices.Equal(locFor, want) {
		t.Fatalf("locFor = %v, want %v", locFor, want)
	}
	// Also check with a minimal table (len(Vars)+1) to exercise linear probing wraparound.
	small := make([]int32, len(state.Vars)+1)
	coalesceVarLocs(state, f, varDefs, locFor, small)
	if !slices.Equal(locFor, want) {
		t.Fatalf("small table locFor = %v, want %v", locFor, want)
	}
}
