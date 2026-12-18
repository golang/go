// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ssacompile

import (
	"internal/buildcfg"
	"slices"

	"cmd/compile/internal/ssa"
	"cmd/compile/internal/ssa/block"
)

// wasmStructure is the last SSA pass for GOARCH=wasm with
// GOWASM=stackswitch. It translates the function's control-flow graph into
// Wasm structured control flow (block, loop, if, else, end, br, and br_if),
// so that the code generator can emit it in place of the dispatch loop
// (entryPointLoop, PC_B, and br_table) that cmd/internal/obj/wasm otherwise
// builds from the jumps between blocks.
//
// It implements Norman Ramsey, "Beyond Relooper: Recursive Translation of
// Unstructured Control Flow to Structured Control Flow" (ICFP 2022). It
// walks the dominator tree, and it neither duplicates code nor adds
// variables:
//   - a block with a back edge into it (a loop header) is wrapped in a loop;
//   - a block with two or more forward edges into it (a merge node) is placed
//     after a Wasm block that encloses its immediate dominator's code, nested
//     by reverse postorder number;
//   - every other block is placed inline, at the branch from its only
//     forward predecessor, which is its immediate dominator.
//
// The translation needs a reducible graph. Irreducible graphs (which only
// goto can produce), unreachable blocks, and unsupported block kinds fall
// back to the dispatch loop.
//
// Dropping the dispatch loop requires that functions be entered only at
// the start, which GOWASM=stackswitch guarantees. The pass is optional, so
// -N and -d=ssa/wasm_structure/off skip it and keep the dispatch loop.
func wasmStructure(f *ssa.Func) {
	if f.Config.Arch != "wasm" || !buildcfg.GOWASM.StackSwitch {
		return
	}
	// TODO(#81963): once every function can be structured, make the pass
	// Required, so that -N runs it too, and drop the dispatch loop from
	// cmd/internal/obj/wasm under GOWASM=stackswitch.
	if ws, order := structureWasm(f); ws != nil {
		f.Blocks = order
		f.WasmStructure = ws
	}
}

// structureWasm returns the structured control flow of f and the order of
// its blocks, or nil if f's control flow cannot be structured.
func structureWasm(f *ssa.Func) (*ssa.WasmStructure, []*ssa.Block) {
	for _, b := range f.Blocks {
		switch b.Kind {
		case block.BlockPlain, block.BlockIf, block.BlockDefer,
			block.BlockRet, block.BlockRetJmp, block.BlockExit,
			block.BlockJumpTable:
		default:
			return nil, nil
		}
	}

	po := f.Postorder()
	if len(po) != len(f.Blocks) {
		return nil, nil // unreachable blocks
	}
	n := f.NumBlocks()
	s := &wasmStructurer{
		rpo:      f.Cache.AllocInt32Slice(n),
		merge:    f.Cache.AllocBoolSlice(n),
		header:   f.Cache.AllocBoolSlice(n),
		detached: f.Cache.AllocBoolSlice(n),
		children: make([][]*ssa.Block, n),
		pos:      f.Cache.AllocInt32Slice(n),
	}
	defer f.Cache.FreeInt32Slice(s.rpo)
	defer f.Cache.FreeBoolSlice(s.merge)
	defer f.Cache.FreeBoolSlice(s.header)
	defer f.Cache.FreeBoolSlice(s.detached)
	defer f.Cache.FreeInt32Slice(s.pos)
	for i, b := range po {
		s.rpo[b.ID] = int32(len(po) - 1 - i)
	}

	// Classify edges. A branch is backward if its target's reverse
	// postorder number is not greater than its source's (a self-edge is
	// backward). The graph is reducible if every backward branch goes to a
	// block that dominates its source.
	idom := f.Idom()
	sdom := f.Sdom()
	forwardIn := f.Cache.AllocInt32Slice(n)
	defer f.Cache.FreeInt32Slice(forwardIn)
	normalIn := f.Cache.AllocInt32Slice(n) // in-edges other than never edges
	defer f.Cache.FreeInt32Slice(normalIn)
	for _, b := range f.Blocks {
		for i, e := range b.Succs {
			t := e.Block()
			if !never(b, i) {
				normalIn[t.ID]++
			}
			if s.rpo[t.ID] <= s.rpo[b.ID] {
				if !sdom.IsAncestorEq(t, b) {
					// TODO(#81963): structure irreducible graphs too
					// (for example by splitting nodes), so that no
					// function needs the dispatch loop.
					return nil, nil // irreducible
				}
				s.header[t.ID] = true
			} else {
				forwardIn[t.ID]++
			}
		}
	}

	// A block entered only by never edges, together with the blocks it
	// dominates, is code that no branch reaches: it runs only as the
	// unwind handler's copy. If no block in that subtree branches out of
	// it, emit it after the rest of the function instead of under a
	// never-taken if or after a merge block.
	var detached []*ssa.Block
	for _, b := range po {
		if b != f.Entry && normalIn[b.ID] == 0 && closedSubtree(sdom, b) {
			s.detached[b.ID] = true
			detached = append(detached, b)
		}
	}
	slices.Reverse(detached) // postorder to reverse postorder

	for _, b := range po {
		s.merge[b.ID] = forwardIn[b.ID] >= 2
		if d := idom[b.ID]; d != nil && !s.detached[b.ID] {
			s.children[d.ID] = append(s.children[d.ID], b)
		}
		s.pos[b.ID] = -1
	}
	for _, c := range s.children {
		slices.Reverse(c) // postorder to reverse postorder
	}

	s.doTree(f.Entry)
	for _, b := range detached {
		s.doTree(b)
	}
	if len(s.ctx) != 0 {
		f.Fatalf("wasm structure: unbalanced translation")
	}
	s.dropFallthroughBrs(f)
	return s.split(f)
}

// never reports whether b's i'th edge is never taken by a branch. A
// BlockDefer's edge to the code that runs after a recovered panic (Succs[1])
// is one. On Wasm, deferproc's result is not tested (the code generator
// ignores Succs[1]), and under GOWASM=stackswitch a recovered panic unwinds
// to the recovering frame's unwind handler, which runs a copy of the
// function's exit sequence from its first deferreturn call (see
// runtime.wasmPrepareUnwind and appendUnwindHandler in
// cmd/internal/obj/wasm). The edge's target must still be emitted for that
// copy. (All BlockDefer blocks in a function share one recovery block,
// f.DeferReturn.)
func never(b *ssa.Block, i int) bool {
	return b.Kind == block.BlockDefer && i == 1
}

// closedSubtree reports whether no block dominated by r branches to a block
// that r does not dominate.
func closedSubtree(sdom ssa.SparseTree, r *ssa.Block) bool {
	ok := true
	var walk func(*ssa.Block)
	walk = func(b *ssa.Block) {
		for _, e := range b.Succs {
			if !sdom.IsAncestorEq(r, e.Block()) {
				ok = false
			}
		}
		for c := sdom.Child(b); c != nil && ok; c = sdom.Sibling(c) {
			walk(c)
		}
	}
	walk(r)
	return ok
}

type wasmStructurer struct {
	rpo      []int32        // reverse postorder number, by block ID
	merge    []bool         // two or more forward edges in, by block ID
	header   []bool         // a backward edge in, by block ID
	detached []bool         // emitted after everything else, by block ID
	children [][]*ssa.Block // non-detached dominator tree children, by block ID, in reverse postorder

	// ctx holds the syntactic forms enclosing the code being emitted,
	// innermost last: the label of a loop (its header) or of a block (the
	// merge node that follows it), or nil for an if. pos[b.ID] is the index
	// of b's label in ctx, or -1.
	ctx []*ssa.Block
	pos []int32

	// out is the translation: instructions, and markers where blocks'
	// values go.
	out    []wasmItem
	tables [][]uint64 // label-index tables for WasmBrTable instructions
}

type wasmItem struct {
	in  ssa.WasmInsn
	blk *ssa.Block // if not nil, this item marks where blk's values go
}

// doTree emits the code of the subtree of the dominator tree rooted at x.
func (s *wasmStructurer) doTree(x *ssa.Block) {
	var blocks []*ssa.Block
	if x.Kind == block.BlockJumpTable {
		// Wrap every dominator-tree child of x in a Wasm block so br_table
		// can branch directly to both merge children and single-predecessor arms.
		blocks = s.children[x.ID]
	} else {
		for _, c := range s.children[x.ID] {
			if s.merge[c.ID] {
				blocks = append(blocks, c)
			}
		}
	}
	if s.header[x.ID] {
		s.emit(ssa.WasmInsn{Op: ssa.WasmLoop})
		s.push(x)
		s.nodeWithin(x, blocks)
		s.pop()
		s.emit(ssa.WasmInsn{Op: ssa.WasmEnd})
		return
	}
	s.nodeWithin(x, blocks)
}

// nodeWithin emits the code of x and its children in the dominator tree,
// inside a block for each merge node in ys, which are children of x in
// reverse postorder. The code of each merge node follows its block, so the
// one with the highest number comes last, and its block encloses the others.
func (s *wasmStructurer) nodeWithin(x *ssa.Block, ys []*ssa.Block) {
	if n := len(ys); n > 0 {
		y := ys[n-1]
		s.emit(ssa.WasmInsn{Op: ssa.WasmBlock})
		s.push(y)
		s.nodeWithin(x, ys[:n-1])
		s.pop()
		s.emit(ssa.WasmInsn{Op: ssa.WasmEnd})
		s.doTree(y)
		return
	}

	s.out = append(s.out, wasmItem{blk: x}) // x's values

	switch x.Kind {
	case block.BlockPlain:
		s.doBranch(x, x.Succs[0].Block())
	case block.BlockIf:
		s.doIf(x, x.Succs[0].Block(), x.Succs[1].Block(), false)
	case block.BlockDefer:
		// Succs[0] is the normal path; Succs[1] is never taken.
		s.doIf(x, x.Succs[1].Block(), x.Succs[0].Block(), true)
	case block.BlockJumpTable:
		targets := make([]uint64, len(x.Succs))
		for i, e := range x.Succs {
			targets[i] = uint64(s.index(e.Block()))
		}
		idx := int32(len(s.tables))
		s.tables = append(s.tables, targets)
		s.emit(ssa.WasmInsn{Op: ssa.WasmBrTable, Depth: idx})
	}
	// BlockRet, BlockRetJmp, and BlockExit leave the function.
}

// doIf emits a two-way branch from x to t if x's condition holds (or never,
// if never is set), and to e otherwise.
func (s *wasmStructurer) doIf(x, t, e *ssa.Block, never bool) {
	brT, brE := s.isBr(x, t), s.isBr(x, e)
	switch {
	case never && (brT || s.detached[t.ID]):
		s.doBranch(x, e)
	case !never && brT:
		// br_if t; then e's code, or a br to it.
		s.emit(ssa.WasmInsn{Op: ssa.WasmBrIf, Depth: s.index(t)})
		s.doBranch(x, e)
	case !never && brE:
		s.emit(ssa.WasmInsn{Op: ssa.WasmBrIf, Depth: s.index(e), Negate: true})
		s.doBranch(x, t)
	default:
		s.emit(ssa.WasmInsn{Op: ssa.WasmIf, Never: never})
		s.push(nil)
		s.doBranch(x, t)
		if !never {
			s.emit(ssa.WasmInsn{Op: ssa.WasmElse})
			s.doBranch(x, e)
		}
		s.pop()
		s.emit(ssa.WasmInsn{Op: ssa.WasmEnd})
		if never {
			s.doBranch(x, e)
		}
	}
}

// isBr reports whether the branch from x to t is a br: a backward branch,
// to an enclosing loop, or a forward branch to a merge node, out of a block.
// Otherwise t's code goes inline.
func (s *wasmStructurer) isBr(x, t *ssa.Block) bool {
	return s.rpo[t.ID] <= s.rpo[x.ID] || s.merge[t.ID]
}

// doBranch emits a branch from x to t.
func (s *wasmStructurer) doBranch(x, t *ssa.Block) {
	if s.isBr(x, t) {
		s.emit(ssa.WasmInsn{Op: ssa.WasmBr, Depth: s.index(t)})
		return
	}
	s.doTree(t)
}

// index returns the label index of the loop or block labeled l.
func (s *wasmStructurer) index(l *ssa.Block) int32 {
	p := s.pos[l.ID]
	if p < 0 {
		l.Fatalf("wasm structure: no label for %v", l)
	}
	return int32(len(s.ctx)) - 1 - p
}

func (s *wasmStructurer) push(l *ssa.Block) {
	if l != nil {
		if s.pos[l.ID] >= 0 {
			l.Fatalf("wasm structure: label %v already in use", l)
		}
		s.pos[l.ID] = int32(len(s.ctx))
	}
	s.ctx = append(s.ctx, l)
}

func (s *wasmStructurer) pop() {
	l := s.ctx[len(s.ctx)-1]
	s.ctx = s.ctx[:len(s.ctx)-1]
	if l != nil {
		s.pos[l.ID] = -1
	}
}

func (s *wasmStructurer) emit(in ssa.WasmInsn) {
	s.out = append(s.out, wasmItem{in: in})
}

// dropFallthroughBrs removes each br out of a block that is equivalent to
// falling through: a br whose fallthrough path passes only elses and ends
// up to the end of its target. (Falling into an else from the then arm goes
// to the end of the if.) Ends of loops stop the search, conservatively.
//
// After matching forms in a forward pass, it makes a backward pass to
// compute reach[i]: the opening index of the outermost block or if whose
// end falling through from out[i] reaches, or len(out) if none. Because
// those ends belong to a run of enclosing forms, innermost first, a br at i
// is dropped when its target is in that run, that is, when
// reach[i+1] <= target[i].
func (s *wasmStructurer) dropFallthroughBrs(f *ssa.Func) {
	out := s.out
	n := len(out)
	start := f.Cache.AllocInt32Slice(n) // for else and end: the index of their block, loop, or if
	defer f.Cache.FreeInt32Slice(start)
	end := f.Cache.AllocInt32Slice(n) // for block, loop, and if: the index of their end
	defer f.Cache.FreeInt32Slice(end)
	target := f.Cache.AllocInt32Slice(n) // for br: the index of its target's block or loop
	defer f.Cache.FreeInt32Slice(target)
	var stack []int32
	for i, it := range out {
		if it.blk != nil {
			continue
		}
		switch it.in.Op {
		case ssa.WasmBlock, ssa.WasmLoop, ssa.WasmIf:
			stack = append(stack, int32(i))
		case ssa.WasmElse:
			start[i] = stack[len(stack)-1]
		case ssa.WasmEnd:
			start[i] = stack[len(stack)-1]
			end[start[i]] = int32(i)
			stack = stack[:len(stack)-1]
		case ssa.WasmBr:
			target[i] = stack[len(stack)-1-int(it.in.Depth)]
		}
	}

	drop := f.Cache.AllocBoolSlice(n)
	defer f.Cache.FreeBoolSlice(drop)
	reach := f.Cache.AllocInt32Slice(n + 1)
	defer f.Cache.FreeInt32Slice(reach)
	none := int32(n)
	reach[n] = none
	for i := n - 1; i >= 0; i-- {
		it := out[i]
		reach[i] = none
		switch {
		case it.blk != nil:
		case it.in.Op == ssa.WasmBr:
			if out[target[i]].in.Op != ssa.WasmLoop && reach[i+1] <= target[i] {
				drop[i] = true
				reach[i] = reach[i+1]
			}
		case it.in.Op == ssa.WasmElse:
			reach[i] = reach[end[start[i]]] // from the end of the if
		case it.in.Op == ssa.WasmEnd:
			if out[start[i]].in.Op != ssa.WasmLoop {
				reach[i] = min(start[i], reach[i+1])
			}
		}
	}
	kept := out[:0]
	for i, it := range out {
		if !drop[i] {
			kept = append(kept, it)
		}
	}
	s.out = kept
}

// split returns the translation as a WasmStructure and the order of the
// blocks.
func (s *wasmStructurer) split(f *ssa.Func) (*ssa.WasmStructure, []*ssa.Block) {
	ws := &ssa.WasmStructure{
		After:  make([][]ssa.WasmInsn, f.NumBlocks()),
		Tables: s.tables,
	}
	order := make([]*ssa.Block, 0, len(f.Blocks))
	cur := &ws.Prologue
	for _, it := range s.out {
		if it.blk != nil {
			order = append(order, it.blk)
			cur = &ws.After[it.blk.ID]
			continue
		}
		*cur = append(*cur, it.in)
	}
	if len(order) != len(f.Blocks) {
		f.Fatalf("wasm structure: %d blocks placed, want %d", len(order), len(f.Blocks))
	}
	return ws, order
}
