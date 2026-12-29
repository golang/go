// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ssa

import (
	"cmp"
	"slices"
)

const (
	logosLICMMaxLoops     = 64
	logosLICMOuterHoistO2 = 16
	logosLICMOuterHoistO3 = 32
	logosLICMStackBlocks  = 512
)

func logosLICMOuterCap() int {
	if logosO3Enabled() {
		return logosLICMOuterHoistO3
	}
	return logosLICMOuterHoistO2
}

// logosLICM extends loop-invariant code motion at -O=2 and -O=3 across nested
// reducible loop hierarchies by hoisting bottom-up from innermost to outermost
// loop depth while guarding against SIMD CPU-feature speculation and bounding
// non-rematerializable outer-loop hoists.
//
// Returns false when disabled or when loop counts exceed logosLICMMaxLoops so
// upstream leaf-only licm runs as a fallback.
func logosLICM(f *Func) bool {
	if !logosO2Enabled() {
		return false
	}
	nest := loopnestfor(f)
	if len(nest.loops) == 0 || nest.hasIrreducible {
		return true
	}
	if len(nest.loops) > logosLICMMaxLoops {
		return false
	}

	needB2L := f.NumBlocks() + len(nest.loops)
	var b2lStack [logosLICMStackBlocks]*loop
	var b2l []*loop
	if needB2L <= len(b2lStack) {
		b2l = b2lStack[:f.NumBlocks()]
	} else {
		b2l = make([]*loop, f.NumBlocks(), needB2L)
	}
	copy(b2l, nest.b2l)
	loopOf := func(id ID) *loop {
		if int(id) < len(b2l) {
			return b2l[id]
		}
		return nil
	}
	setLoopOf := func(id ID, l *loop) {
		for len(b2l) <= int(id) {
			b2l = append(b2l, nil)
		}
		b2l[id] = l
	}

	var loopsBuf [logosLICMMaxLoops]*loop
	loops := append(loopsBuf[:0], nest.loops...)
	slices.SortFunc(loops, func(a, b *loop) int {
		if c := cmp.Compare(b.depth, a.depth); c != 0 {
			return c
		}
		return cmp.Compare(a.header.ID, b.header.ID)
	})

	// Map each loop header block ID to its sorted loop index (0..len(loops)-1)
	// and partition a single pooled flat block buffer across all loops with
	// reserved capacity for at most one synthesized preheader per direct child loop.
	hdrIdx := f.Cache.allocInt8Slice(f.NumBlocks())
	defer f.Cache.freeInt8Slice(hdrIdx)
	for i, l := range loops {
		hdrIdx[l.header.ID] = int8(i)
	}

	var blockCounts [logosLICMMaxLoops]int
	var childCaps [logosLICMMaxLoops]int
	for _, l := range loops {
		if l.outer != nil {
			childCaps[hdrIdx[l.outer.header.ID]]++
		}
	}
	for _, b := range f.Blocks {
		if bl := loopOf(b.ID); bl != nil {
			blockCounts[hdrIdx[bl.header.ID]]++
		}
	}

	totalSlots := 0
	for i := range loops {
		totalSlots += blockCounts[i] + childCaps[i]
	}
	if totalSlots == 0 {
		return true
	}
	flatBlocks := f.Cache.allocBlockSlice(totalSlots)
	defer f.Cache.freeBlockSlice(flatBlocks)

	var loopBlocks [logosLICMMaxLoops][]*Block
	pos := 0
	for i := range loops {
		capI := blockCounts[i] + childCaps[i]
		loopBlocks[i] = flatBlocks[pos : pos : pos+capI]
		pos += capI
	}
	for _, b := range f.Blocks {
		if bl := loopOf(b.ID); bl != nil {
			li := hdrIdx[bl.header.ID]
			loopBlocks[li] = append(loopBlocks[li], b)
		}
	}

	willHoist := f.Cache.allocBoolSlice(f.NumValues())
	defer f.Cache.freeBoolSlice(willHoist)
	outerCap := logosLICMOuterCap()

	canHoistOp := func(v *Value) bool {
		if usesSIMD(v) {
			return false
		}
		if !opcodeTable[v.Op].earlyOk {
			return false
		}
		if v.Type.IsMemory() || opcodeTable[v.Op].nilCheck || opcodeTable[v.Op].hasSideEffects || v.MemoryArg() != nil {
			v.Fatalf("op %s has bad earlyOk mark", v.Op)
		}
		return !v.Type.IsPtrShaped()
	}

	for li, l := range loops {
		blocks := loopBlocks[li]
		if len(blocks) == 0 {
			continue
		}
		h := l.header
		if len(h.Preds) != 2 {
			continue
		}
		p0In := loopOf(h.Preds[0].b.ID) != nil && loopOf(h.Preds[0].b.ID).isWithinOrEq(l)
		p1In := loopOf(h.Preds[1].b.ID) != nil && loopOf(h.Preds[1].b.ID).isWithinOrEq(l)
		if p0In == p1In {
			continue
		}
		inIdx := 0
		if p0In {
			inIdx = 1
		}

		clear(willHoist)
		nonRemat := 0

		argsReady := func(v *Value) bool {
			for _, a := range v.Args {
				al := loopOf(a.Block.ID)
				if al != nil && al.isWithinOrEq(l) && !willHoist[a.ID] {
					return false
				}
			}
			return true
		}

		anyHoist := false
		for changed := true; changed; {
			changed = false
			for _, b := range blocks {
				for _, v := range b.Values {
					if willHoist[v.ID] {
						continue
					}
					if v.Op == OpSelect0 || v.Op == OpSelect1 {
						if len(v.Args) == 1 && willHoist[v.Args[0].ID] {
							willHoist[v.ID] = true
							anyHoist = true
							changed = true
						}
						continue
					}
					if !canHoistOp(v) || !argsReady(v) {
						continue
					}
					if !l.isInner && !opcodeTable[v.Op].rematerializeable && nonRemat >= outerCap {
						continue
					}
					willHoist[v.ID] = true
					if !opcodeTable[v.Op].rematerializeable {
						nonRemat++
					}
					anyHoist = true
					changed = true
				}
			}
		}
		if !anyHoist {
			continue
		}

		var dest *Block
		ensureDest := func() *Block {
			if dest != nil {
				return dest
			}
			d := h.Preds[inIdx].b
			if d.Kind != BlockPlain {
				outIdx := h.Preds[inIdx].i
				mid := f.NewBlock(BlockPlain)
				mid.Pos = d.Pos
				mid.Preds = append(mid.Preds, Edge{d, outIdx})
				mid.Succs = append(mid.Succs, Edge{h, inIdx})
				h.Preds[inIdx] = Edge{mid, 0}
				d.Succs[outIdx] = Edge{mid, 0}
				setLoopOf(mid.ID, l.outer)
				if l.outer != nil {
					oi := hdrIdx[l.outer.header.ID]
					loopBlocks[oi] = append(loopBlocks[oi], mid)
				}
				d = mid
			}
			dest = d
			return dest
		}

		var emitHoisted func(*Value)
		emitHoisted = func(v *Value) {
			willHoist[v.ID] = false
			for _, a := range v.Args {
				if willHoist[a.ID] {
					emitHoisted(a)
				}
			}
			d := ensureDest()
			v.Block = d
			d.Values = append(d.Values, v)
		}

		for _, b := range blocks {
			anyMoved := false
			for _, v := range b.Values {
				if willHoist[v.ID] {
					emitHoisted(v)
				}
				if v.Block != b {
					anyMoved = true
				}
			}
			if anyMoved {
				w := 0
				for _, v := range b.Values {
					if v.Block == b {
						b.Values[w] = v
						w++
					}
				}
				for i := w; i < len(b.Values); i++ {
					b.Values[i] = nil
				}
				b.Values = b.Values[:w]
			}
		}
	}
	return true
}
