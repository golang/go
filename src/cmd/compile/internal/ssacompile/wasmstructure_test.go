// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ssacompile

import (
	"fmt"
	"math/rand"
	"slices"
	"testing"

	"cmd/compile/internal/ssa"
	"cmd/compile/internal/ssa/block"
	"cmd/compile/internal/ssa/ssaop"
	"cmd/compile/internal/types"
)

func deferCtrl(normal, recovered string) ctrl {
	return ctrl{block.BlockDefer, "mem", []string{normal, recovered}}
}

func wasmEntry(succ ctrl) bloc {
	return Bloc("entry",
		Valu("mem", ssaop.OpInitMem, types.TypeMem, 0, nil),
		Valu("p", ssaop.OpConstBool, types.Types[types.TBOOL], 1, nil),
		succ)
}

func TestWasmStructure(t *testing.T) {
	c := testConfig(t)
	tests := []struct {
		name  string
		blocs []bloc
	}{
		{"straight", []bloc{
			wasmEntry(Goto("a")),
			Bloc("a", Goto("exit")),
			Bloc("exit", Exit("mem")),
		}},
		{"diamond", []bloc{
			wasmEntry(If("p", "a", "b")),
			Bloc("a", Goto("m")),
			Bloc("b", Goto("m")),
			Bloc("m", Exit("mem")),
		}},
		{"if-then", []bloc{
			wasmEntry(If("p", "a", "m")),
			Bloc("a", Goto("m")),
			Bloc("m", Exit("mem")),
		}},
		{"two-merges", []bloc{ // Ramsey (ICFP 2022), Fig. 4: e's code goes inside f's block.
			wasmEntry(If("p", "b", "c")),
			Bloc("b", If("p", "d", "e")),
			Bloc("c", Goto("f")),
			Bloc("d", Goto("e")),
			Bloc("e", Goto("f")),
			Bloc("f", Exit("mem")),
		}},
		{"while", []bloc{
			wasmEntry(Goto("h")),
			Bloc("h", If("p", "body", "exit")),
			Bloc("body", Goto("h")),
			Bloc("exit", Exit("mem")),
		}},
		{"do-while", []bloc{
			wasmEntry(Goto("body")),
			Bloc("body", If("p", "body", "exit")),
			Bloc("exit", Exit("mem")),
		}},
		{"nested-loops-break-continue", []bloc{
			wasmEntry(Goto("h1")),
			Bloc("h1", If("p", "h2", "out")),
			Bloc("h2", If("p", "b", "latch")),
			Bloc("b", If("p", "h2", "c")),
			Bloc("c", If("p", "out", "h1")),
			Bloc("latch", Goto("h1")),
			Bloc("out", Exit("mem")),
		}},
		{"two-back-edges", []bloc{
			wasmEntry(Goto("h")),
			Bloc("h", If("p", "a", "exit")),
			Bloc("a", If("p", "h", "b")),
			Bloc("b", Goto("h")),
			Bloc("exit", Ret("mem")),
		}},
		{"loop-exits-to-merge", []bloc{
			wasmEntry(If("p", "h", "m")),
			Bloc("h", If("p", "h", "m")),
			Bloc("m", Exit("mem")),
		}},
		{"same-successor", []bloc{
			wasmEntry(If("p", "m", "m")),
			Bloc("m", Exit("mem")),
		}},
		{"defer-detached", []bloc{
			wasmEntry(deferCtrl("n", "r")),
			Bloc("n", Ret("mem")),
			Bloc("r", Ret("mem")),
		}},
		{"defer-merge", []bloc{
			wasmEntry(deferCtrl("n", "r")),
			Bloc("n", If("p", "r", "x")),
			Bloc("r", Ret("mem")),
			Bloc("x", Exit("mem")),
		}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			fun := c.Fun("entry", tt.blocs...)
			ws, order := structureWasm(fun.f)
			if ws == nil {
				t.Fatalf("not structured")
			}
			checkWasmStructure(t, fun.f, ws, order)
		})
	}
}

// TestWasmStructureNever checks a BlockDefer whose recovery successor is
// neither a merge node nor detached (it branches to a merge node it doesn't
// dominate), so its code goes under an if that is never taken.
func TestWasmStructureNever(t *testing.T) {
	c := testConfig(t)
	fun := c.Fun("entry",
		wasmEntry(deferCtrl("n", "r")),
		Bloc("n", Goto("x")),
		Bloc("r", Goto("x")),
		Bloc("x", Exit("mem")))
	ws, order := structureWasm(fun.f)
	if ws == nil {
		t.Fatalf("not structured")
	}
	checkWasmStructure(t, fun.f, ws, order)
	if !slices.ContainsFunc(ws.After[fun.blocks["entry"].ID], func(in ssa.WasmInsn) bool {
		return in.Op == ssa.WasmIf && in.Never
	}) {
		t.Errorf("entry: no if that is never taken: %v", ws.After[fun.blocks["entry"].ID])
	}
}

func TestWasmStructureIrreducible(t *testing.T) {
	c := testConfig(t)
	fun := c.Fun("entry",
		wasmEntry(If("p", "a", "b")),
		Bloc("a", If("p", "b", "exit")),
		Bloc("b", If("p", "a", "exit")),
		Bloc("exit", Exit("mem")))
	if ws, _ := structureWasm(fun.f); ws != nil {
		t.Fatalf("irreducible graph was structured")
	}
}

func TestWasmStructureJumpTable(t *testing.T) {
	c := testConfig(t)
	fun := c.Fun("entry",
		wasmEntry(Goto("loop")),
		Bloc("loop",
			Valu("idx", ssaop.OpArg, c.config.Types.Int64, 0, nil),
			Goto("sw")),
		Bloc("sw", Exit("mem")),
		Bloc("a", Goto("merge")),
		Bloc("b", Goto("merge")),
		Bloc("merge", Exit("mem")))
	sw := fun.blocks["sw"]
	sw.Kind = block.BlockJumpTable
	sw.SetControl(fun.values["idx"])
	// Mix inline arms (a, b), a merge arm (merge), and a back edge (loop).
	sw.AddEdgeTo(fun.blocks["a"])
	sw.AddEdgeTo(fun.blocks["b"])
	sw.AddEdgeTo(fun.blocks["merge"])
	sw.AddEdgeTo(fun.blocks["loop"])
	sw.AddEdgeTo(fun.blocks["merge"])

	ws, order := structureWasm(fun.f)
	if ws == nil {
		t.Fatalf("jump table graph was not structured")
	}
	checkWasmStructure(t, fun.f, ws, order)
	if len(ws.Tables) != 1 || len(ws.Tables[0]) != 5 {
		t.Fatalf("got %d tables (%v), want 1 table of length 5", len(ws.Tables), ws.Tables)
	}
}

// TestWasmStructureRandom structures random control-flow graphs and checks
// that every normal edge (skipping BlockDefer.Succs[1]) of every reducible
// one is translated correctly.
func TestWasmStructureRandom(t *testing.T) {
	c := testConfig(t)
	r := rand.New(rand.NewSource(1))
	structured := 0
	for i := 0; i < 3000; i++ {
		size := 2 + r.Intn(30)
		if i%10 == 0 {
			size = 2 + r.Intn(150)
		}
		blocs := randomWasmCFG(r, size)
		fun := c.Fun("entry", blocs...)
		ws, order := structureWasm(fun.f)
		if ws == nil {
			if reducible(fun.f) {
				t.Fatalf("graph %d is reducible but was not structured", i)
			}
			continue
		}
		structured++
		checkWasmStructure(t, fun.f, ws, order)
		if t.Failed() {
			t.Fatalf("graph %d failed", i)
		}
	}
	if structured < 1000 {
		t.Errorf("only %d of the random graphs were structured", structured)
	}
}

// randomWasmCFG returns a random control-flow graph of at most n blocks, all
// reachable from the entry.
func randomWasmCFG(r *rand.Rand, n int) []bloc {
	type node struct {
		kind  int // 0 plain, 1 if, 2 exit, 3 return, 4 defer
		succs []int
	}
	nodes := make([]node, n)
	for i := range nodes {
		switch k := r.Intn(20); {
		case k < 8 || i == 0:
			nodes[i] = node{0, []int{r.Intn(n)}}
		case k < 16:
			nodes[i] = node{1, []int{r.Intn(n), r.Intn(n)}}
		case k < 17:
			nodes[i] = node{2, nil}
		case k < 18:
			nodes[i] = node{3, nil}
		default:
			nodes[i] = node{4, []int{r.Intn(n), r.Intn(n)}}
		}
		// Bias toward forward edges, as in compiled code.
		for j, s := range nodes[i].succs {
			if r.Intn(3) != 0 && i+1 < n {
				nodes[i].succs[j] = i + 1 + r.Intn(n-i-1)
			} else {
				nodes[i].succs[j] = s
			}
		}
	}
	// Keep only the blocks reachable from the entry.
	reach := make([]bool, n)
	var visit func(int)
	visit = func(i int) {
		if reach[i] {
			return
		}
		reach[i] = true
		for _, s := range nodes[i].succs {
			visit(s)
		}
	}
	visit(0)
	name := func(i int) string {
		if i == 0 {
			return "entry"
		}
		return fmt.Sprintf("b%d", i)
	}
	ctrlOf := func(nd node) ctrl {
		switch nd.kind {
		case 0:
			return Goto(name(nd.succs[0]))
		case 1:
			return If("p", name(nd.succs[0]), name(nd.succs[1]))
		case 3:
			return Ret("mem")
		case 4:
			return deferCtrl(name(nd.succs[0]), name(nd.succs[1]))
		}
		return Exit("mem")
	}
	blocs := []bloc{wasmEntry(ctrlOf(nodes[0]))}
	for i := 1; i < n; i++ {
		if reach[i] {
			blocs = append(blocs, Bloc(name(i), ctrlOf(nodes[i])))
		}
	}
	return blocs
}

// checkWasmStructure checks that ws is well formed and that, for every block
// and every outcome of its condition, executing the structured code that
// follows the block's values reaches the block's successor (skipping
// BlockDefer.Succs[1]).
func checkWasmStructure(t *testing.T, f *ssa.Func, ws *ssa.WasmStructure, order []*ssa.Block) {
	t.Helper()

	// Flatten into one instruction stream, with a marker (blk != nil)
	// where each block's values go.
	type item struct {
		in  ssa.WasmInsn
		blk *ssa.Block
	}
	var stream []item
	for _, in := range ws.Prologue {
		stream = append(stream, item{in: in})
	}
	start := map[*ssa.Block]int{}
	for _, b := range order {
		if _, dup := start[b]; dup {
			t.Fatalf("b%d emitted twice", b.ID)
		}
		start[b] = len(stream) + 1
		stream = append(stream, item{blk: b})
		for _, in := range ws.After[b.ID] {
			stream = append(stream, item{in: in})
		}
	}
	if len(start) != len(f.Blocks) {
		t.Fatalf("%d blocks emitted, want %d", len(start), len(f.Blocks))
	}
	if order[0] != f.Entry {
		t.Fatalf("first block is b%d, not the entry", order[0].ID)
	}

	// Match block, loop, and if with else and end, and record the static
	// nesting at each position.
	end := map[int]int{}
	els := map[int]int{}
	nest := make([][]int, len(stream)+1)
	var stack []int
	for i, it := range stream {
		nest[i] = append([]int(nil), stack...)
		if it.blk != nil {
			continue
		}
		switch it.in.Op {
		case ssa.WasmBlock, ssa.WasmLoop, ssa.WasmIf:
			stack = append(stack, i)
		case ssa.WasmElse:
			if len(stack) == 0 || stream[stack[len(stack)-1]].in.Op != ssa.WasmIf {
				t.Fatalf("else outside if at %d", i)
			}
			els[stack[len(stack)-1]] = i
		case ssa.WasmEnd:
			if len(stack) == 0 {
				t.Fatalf("unbalanced end at %d", i)
			}
			end[stack[len(stack)-1]] = i
			stack = stack[:len(stack)-1]
		case ssa.WasmBr, ssa.WasmBrIf:
			if d := int(it.in.Depth); d < 0 || d >= len(stack) {
				t.Fatalf("br %d at %d with %d enclosing forms", d, i, len(stack))
			} else if stream[stack[len(stack)-1-d]].in.Op == ssa.WasmIf {
				t.Fatalf("br %d at %d targets an if", d, i)
			}
		case ssa.WasmBrTable:
			ti := int(it.in.Depth)
			if ti < 0 || ti >= len(ws.Tables) || len(ws.Tables[ti]) == 0 {
				t.Fatalf("br_table %d at %d out of range (%d tables)", ti, i, len(ws.Tables))
			}
			for _, td := range ws.Tables[ti] {
				if d := int(td); d < 0 || d >= len(stack) {
					t.Fatalf("br_table target %d at %d with %d enclosing forms", d, i, len(stack))
				} else if stream[stack[len(stack)-1-d]].in.Op == ssa.WasmIf {
					t.Fatalf("br_table target %d at %d targets an if", d, i)
				}
			}
		}
	}
	nest[len(stream)] = stack
	if len(stack) != 0 {
		t.Fatalf("%d unclosed forms", len(stack))
	}

	// run executes from position i, using cond (or arm for BlockJumpTable)
	// as the outcome of the preceding block, until it reaches a block's
	// values or falls off the end of the function (returning nil).
	run := func(i int, cond bool, arm int) *ssa.Block {
		stack := append([]int(nil), nest[i]...)
		br := func(d int) int {
			target := stack[len(stack)-1-d]
			if stream[target].in.Op == ssa.WasmLoop {
				stack = stack[:len(stack)-d]
				return target + 1
			}
			stack = stack[:len(stack)-1-d]
			return end[target] + 1
		}
		for steps := 0; i < len(stream); steps++ {
			if steps > 10*len(stream) {
				t.Fatalf("no progress")
			}
			it := stream[i]
			if it.blk != nil {
				return it.blk
			}
			switch in := it.in; in.Op {
			case ssa.WasmBlock, ssa.WasmLoop:
				stack = append(stack, i)
				i++
			case ssa.WasmIf:
				if !in.Never && cond != in.Negate {
					stack = append(stack, i)
					i++
				} else if e, ok := els[i]; ok {
					stack = append(stack, i)
					i = e + 1
				} else {
					i = end[i] + 1
				}
			case ssa.WasmElse:
				top := stack[len(stack)-1]
				stack = stack[:len(stack)-1]
				i = end[top] + 1
			case ssa.WasmEnd:
				stack = stack[:len(stack)-1]
				i++
			case ssa.WasmBr:
				i = br(int(in.Depth))
			case ssa.WasmBrIf:
				if cond != in.Negate {
					i = br(int(in.Depth))
				} else {
					i++
				}
			case ssa.WasmBrTable:
				targets := ws.Tables[in.Depth]
				idx := min(arm, len(targets)-1)
				i = br(int(targets[idx]))
			}
		}
		return nil
	}

	for _, b := range order {
		i := start[b]
		switch b.Kind {
		case block.BlockPlain:
			if got, want := run(i, false, 0), b.Succs[0].Block(); got != want {
				t.Errorf("b%d: reached %v, want b%d", b.ID, got, want.ID)
			}
		case block.BlockDefer:
			if got, want := run(i, false, 0), b.Succs[0].Block(); got != want {
				t.Errorf("b%d (defer): reached %v, want b%d", b.ID, got, want.ID)
			}
		case block.BlockIf:
			for k, cond := range []bool{true, false} {
				if got, want := run(i, cond, 0), b.Succs[k].Block(); got != want {
					t.Errorf("b%d if %v: reached %v, want b%d", b.ID, cond, got, want.ID)
				}
			}
		case block.BlockJumpTable:
			for k, e := range b.Succs {
				if got, want := run(i, false, k), e.Block(); got != want {
					t.Errorf("b%d jump table arm %d: reached %v, want b%d", b.ID, k, got, want.ID)
				}
			}
		}
	}
}

// reducible reports whether f's control-flow graph is reducible, by T1-T2
// reduction (Hecht and Ullman): repeatedly delete self-loops (T1), and merge
// a non-entry node with a single predecessor into that predecessor (T2). The
// graph is reducible if it reduces to a single node. This is independent of
// the dominator-based test in structureWasm.
func reducible(f *ssa.Func) bool {
	succs := map[ssa.ID]map[ssa.ID]bool{}
	preds := map[ssa.ID]map[ssa.ID]bool{}
	for _, b := range f.Blocks {
		succs[b.ID] = map[ssa.ID]bool{}
		preds[b.ID] = map[ssa.ID]bool{}
	}
	for _, b := range f.Blocks {
		for _, e := range b.Succs {
			succs[b.ID][e.Block().ID] = true
			preds[e.Block().ID][b.ID] = true
		}
	}
	for changed := true; changed; {
		changed = false
		for x := range succs {
			if succs[x][x] { // T1
				delete(succs[x], x)
				delete(preds[x], x)
				changed = true
			}
			if x == f.Entry.ID || len(preds[x]) != 1 {
				continue
			}
			var p ssa.ID // T2: merge x into its only predecessor p
			for p = range preds[x] {
			}
			delete(succs[p], x)
			for s := range succs[x] {
				delete(preds[s], x)
				succs[p][s] = true
				preds[s][p] = true
			}
			delete(succs, x)
			delete(preds, x)
			changed = true
		}
	}
	return len(succs) == 1
}
