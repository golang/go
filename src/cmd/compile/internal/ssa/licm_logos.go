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

	b2l := make([]*loop, f.NumBlocks(), f.NumBlocks()+len(nest.loops))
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

	loops := slices.Clone(nest.loops)
	slices.SortFunc(loops, func(a, b *loop) int {
		if c := cmp.Compare(b.depth, a.depth); c != 0 {
			return c
		}
		return cmp.Compare(a.header.ID, b.header.ID)
	})

	willHoist := f.Cache.allocBoolSlice(f.NumValues())
	defer f.Cache.freeBoolSlice(willHoist)
	outerCap := logosLICMOuterCap()

	for _, l := range loops {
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

		argsReady := func(v *Value) bool {
			for _, a := range v.Args {
				al := loopOf(a.Block.ID)
				if al != nil && al.isWithinOrEq(l) && !willHoist[a.ID] {
					return false
				}
			}
			return true
		}

		for changed := true; changed; {
			changed = false
			for _, b := range f.Blocks {
				if loopOf(b.ID) != l {
					continue
				}
				for _, v := range b.Values {
					if willHoist[v.ID] {
						continue
					}
					if v.Op == OpSelect0 || v.Op == OpSelect1 {
						if len(v.Args) == 1 && willHoist[v.Args[0].ID] {
							willHoist[v.ID] = true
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
					changed = true
				}
			}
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
				d = mid
			}
			dest = d
			return dest
		}

		// Snapshot original block slice length so newly spliced preheader blocks
		// are not scanned as part of l.
		numBlocks := len(f.Blocks)
		for bi := 0; bi < numBlocks; bi++ {
			b := f.Blocks[bi]
			if loopOf(b.ID) != l {
				continue
			}
			anyMoved := false
			for i, v := range b.Values {
				if !willHoist[v.ID] {
					continue
				}
				d := ensureDest()
				b.Values[i] = nil
				v.Block = d
				d.Values = append(d.Values, v)
				anyMoved = true
			}
			if anyMoved {
				w := 0
				for _, v := range b.Values {
					if v != nil {
						b.Values[w] = v
						w++
					}
				}
				b.Values = b.Values[:w]
			}
		}
	}
	return true
}
