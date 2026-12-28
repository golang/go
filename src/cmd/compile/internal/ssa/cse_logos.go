// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ssa

import (
	"cmp"
	"slices"
)

const (
	logosCSESmallMaxClass = 32
	logosCSESmallMaxVals  = 64
)

func logosCSEEmptyPartition(f *Func, partition []eqclass) bool {
	if len(partition) != 0 {
		return false
	}
	if f.pass.stats > 0 {
		f.LogStat("CSE REWRITES", int64(0))
	}
	return true
}

type logosCSEKeyer struct {
	valueEqClass []ID
	memTable     []int32
}

func (kr logosCSEKeyer) keyOf(buf []ID, v *Value) []ID {
	if opcodeTable[v.Op].commutative {
		if kr.valueEqClass[v.Args[0].ID] > kr.valueEqClass[v.Args[1].ID] {
			v.Args[0], v.Args[1] = v.Args[1], v.Args[0]
		}
	}
	buf = buf[:0]
	_, idxMem, _, _ := isMemUser(v)
	for k, a := range v.Args {
		if v.Op == OpLocalAddr && k == 1 {
			continue
		}
		if k == idxMem {
			id, _ := getEffectiveMemoryArg(kr.memTable, v)
			buf = append(buf, kr.valueEqClass[id])
			continue
		}
		buf = append(buf, kr.valueEqClass[a.ID])
	}
	return buf
}

func logosCSECmpKeys(x, y []ID) int {
	for i := range x {
		if x[i] != y[i] {
			if x[i] < y[i] {
				return -1
			}
			return +1
		}
	}
	return 0
}

func (kr logosCSEKeyer) refine(f *Func, partition []eqclass, pNum ID, numNonMemory int) []eqclass {
	if nextPart, _, ok := logosRefineSmallCSE(partition, kr.valueEqClass, kr.memTable, pNum); ok {
		partition = nextPart
	} else {
		partition = kr.refineWorklist(f, partition, pNum, numNonMemory)
	}
	// Drop the slots left behind by classes that dissolved, restoring the
	// invariant that every class in partition holds two or more values.
	return slices.DeleteFunc(partition, func(e eqclass) bool { return len(e) < 2 })
}

func (kr logosCSEKeyer) refineWorklist(f *Func, partition []eqclass, pNum ID, numNonMemory int) []eqclass {
	// Split equivalence classes at points where they have
	// non-equivalent arguments.
	//
	// Every class here is uniform: its members share one tuple of argument
	// classes. A member only stops fitting once one of its own arguments moves
	// to a different class, so the values that moved drive the work and a visit
	// costs the number of values that actually changed rather than the size of
	// the class they sit in. Rescanning whole classes is what made this
	// quadratic: a chain of n dependent values splits one value per pass and
	// re-sorted the remaining n on every one of them, which is n²/2 comparisons
	// for a single function.
	//
	// Memory arguments take no part. Memory values are left out of the
	// partition above and keep their unique negative class for the whole pass,
	// so a memory argument is never the argument that moved.

	// users gives, for each value, the values that take it as an argument.
	// Nothing below changes which values a value reads, so it stays valid
	// until the substitutions are applied.
	users := uses(f)
	defer users.free(f)

	// classIdx is the partition slot holding a value's class, or -1 once the
	// value stands alone. posInClass is its index inside that slot, which is
	// what lets a value be pulled out of its class without walking it.
	classIdx := f.Cache.allocInt32Slice(f.NumValues())
	defer f.Cache.freeInt32Slice(classIdx)
	posInClass := f.Cache.allocInt32Slice(f.NumValues())
	defer f.Cache.freeInt32Slice(posInClass)
	for i := range classIdx {
		classIdx[i] = -1
	}
	for i, e := range partition {
		for j, v := range e {
			classIdx[v.ID] = int32(i)
			posInClass[v.ID] = int32(j)
		}
	}

	// pending holds the values to look at in the next round, and queued marks
	// the ones already on it. Every value starts there.
	queued := f.Cache.allocBoolSlice(f.NumValues())
	defer f.Cache.freeBoolSlice(queued)
	// Each list contains at most one entry per non-memory value. Capture
	// both full slices before the lists swap roles, so free clears all slots.
	pending := f.Cache.allocValueSlice(numNonMemory)
	defer f.Cache.freeValueSlice(pending)
	dirty := f.Cache.allocValueSlice(numNonMemory)
	defer f.Cache.freeValueSlice(dirty)
	pending = pending[:0]
	for _, e := range partition {
		for _, v := range e {
			pending = append(pending, v)
			queued[v.ID] = true
		}
	}

	// markMoved records that v left its class, so everything reading v has to
	// be looked at again.
	markMoved := func(v *Value) {
		for _, u := range users.get(v) {
			if queued[u.ID] || classIdx[u.ID] < 0 {
				continue
			}
			queued[u.ID] = true
			pending = append(pending, u)
		}
	}

	// install turns g into a class of its own, or into a standalone value.
	install := func(g eqclass) {
		if len(g) == 1 {
			kr.valueEqClass[g[0].ID] = -g[0].ID
			classIdx[g[0].ID] = -1
			return
		}
		ni := int32(len(partition))
		for j, v := range g {
			kr.valueEqClass[v.ID] = pNum
			classIdx[v.ID] = ni
			posInClass[v.ID] = int32(j)
		}
		pNum++
		partition = append(partition, g)
	}

	var keyA, keyB []ID
	var runs []int
	// One group has to inherit the class number, otherwise every member
	// counts as moved and everything reading them is queued again,
	// which is the rescan this pass is trying to avoid. The members
	// that stayed inherit it when there are any; otherwise the largest
	// group of movers does. That is the smaller-half rule.
	retainClass := func(ci int32, staying, leaving eqclass) int {
		if len(staying) >= 2 {
			partition[ci] = staying
			return -1
		}
		if len(staying) == 1 {
			// Nothing keys a standalone value again, so put its commutative
			// operands in class order now, as every other value's are.
			keyA = kr.keyOf(keyA, staying[0])
			kr.valueEqClass[staying[0].ID] = -staying[0].ID
			classIdx[staying[0].ID] = -1
			markMoved(staying[0])
		}
		partition[ci] = nil
		best := 0
		for r := 1; r < len(runs)-1; r++ {
			if runs[r+1]-runs[r] > runs[best+1]-runs[best] {
				best = r
			}
		}
		if runs[best+1]-runs[best] < 2 {
			return -1
		}
		g := leaving[runs[best]:runs[best+1]]
		partition[ci] = g
		for j, v := range g {
			classIdx[v.ID] = ci
			posInClass[v.ID] = int32(j)
		}
		return best
	}

	splitClass := func(ci int32, ds []*Value) {
		if ci < 0 {
			return
		}
		e := partition[ci]
		if len(e) < 2 {
			return
		}

		// Every member of ds leaves. In the first round ds is the whole
		// class. After that a value is queued only because one of its
		// arguments moved, and a move gives the argument a class number no
		// key has held before. A key can only pick that number up by reading
		// a value that moved with it, and every such reader was queued too,
		// so no member outside ds can match a member inside it.
		//
		// Push them to the tail of the class in place, so the class that
		// stays and the group that leaves are both contiguous and no new
		// backing array is needed.
		last := len(e)
		for _, v := range ds {
			p := posInClass[v.ID]
			last--
			if int(p) != last {
				e[p], e[last] = e[last], e[p]
				posInClass[e[p].ID] = p
				posInClass[e[last].ID] = int32(last)
			}
		}
		leaving := e[last:]
		staying := e[:last]

		// Cut the movers into runs of equal key.
		slices.SortFunc(leaving, func(v, w *Value) int {
			// Retain scratch space even when this is the first class.
			keyA = kr.keyOf(keyA, v)
			keyB = kr.keyOf(keyB, w)
			return logosCSECmpKeys(keyA, keyB)
		})
		runs = runs[:0]
		runs = append(runs, 0)
		keyA = kr.keyOf(keyA, leaving[0])
		for j := 1; j < len(leaving); j++ {
			keyB = kr.keyOf(keyB, leaving[j])
			if logosCSECmpKeys(keyA, keyB) != 0 {
				runs = append(runs, j)
				keyA = append(keyA[:0], keyB...)
			}
		}
		runs = append(runs, len(leaving))

		keep := retainClass(ci, staying, leaving)
		for r := 0; r < len(runs)-1; r++ {
			if r == keep {
				continue
			}
			g := leaving[runs[r]:runs[r+1]]
			for _, v := range g {
				markMoved(v)
			}
			install(g)
		}
	}

	for len(pending) > 0 {
		dirty, pending = pending, dirty[:0]
		// Group this round's changed values by the class they sit in, so each
		// class is handled once.
		slices.SortFunc(dirty, func(v, w *Value) int {
			return cmp.Compare(classIdx[v.ID], classIdx[w.ID])
		})
		for _, v := range dirty {
			queued[v.ID] = false
		}
		for s := 0; s < len(dirty); {
			ci := classIdx[dirty[s].ID]
			t := s
			for t < len(dirty) && classIdx[dirty[t].ID] == ci {
				t++
			}
			splitClass(ci, dirty[s:t])
			s = t
		}
	}
	return partition
}

// logosRefineSmallCSE refines small candidate equivalence sets directly in
// place with stack-allocated scratch buffers, avoiding reverse-use graph and
// worklist setup overhead on small functions.
func logosRefineSmallCSE(
	partition []eqclass,
	valueEqClass []ID,
	memTable []int32,
	pNum ID,
) ([]eqclass, ID, bool) {
	partVals := 0
	maxClass := 0
	for _, e := range partition {
		partVals += len(e)
		if len(e) > maxClass {
			maxClass = len(e)
		}
	}
	if maxClass > logosCSESmallMaxClass || partVals > logosCSESmallMaxVals {
		return nil, pNum, false
	}

	kr := logosCSEKeyer{valueEqClass: valueEqClass, memTable: memTable}
	var keyABuf, keyBBuf [8]ID
	// A fully split class needs one start per value and a final end.
	var runsBuf [logosCSESmallMaxClass + 1]int
	keyA, keyB := keyABuf[:0], keyBBuf[:0]
	runs := runsBuf[:0]

	// Class members often stay in key order as refinement proceeds. Build
	// the runs while checking that order, and sort only on an inversion.
	orderedRuns := func(e eqclass) bool {
		runs = append(runs[:0], 0)
		keyA = kr.keyOf(keyA, e[0])
		for j := 1; j < len(e); j++ {
			keyB = kr.keyOf(keyB, e[j])
			c := logosCSECmpKeys(keyA, keyB)
			if c > 0 {
				return false
			}
			if c < 0 {
				runs = append(runs, j)
				keyA, keyB = keyB, keyA
			}
		}
		return true
	}

	for {
		changed := false
		for i := 0; i < len(partition); i++ {
			e := partition[i]
			if len(e) < 2 {
				continue
			}
			if !orderedRuns(e) {
				slices.SortFunc(e, func(v, w *Value) int {
					keyA = kr.keyOf(keyA, v)
					keyB = kr.keyOf(keyB, w)
					return logosCSECmpKeys(keyA, keyB)
				})
				if !orderedRuns(e) {
					panic("CSE keys changed during sort")
				}
			}
			if len(runs) == 1 {
				continue
			}
			changed = true
			runs = append(runs, len(e))
			best := 0
			for r := 1; r < len(runs)-1; r++ {
				if runs[r+1]-runs[r] > runs[best+1]-runs[best] {
					best = r
				}
			}
			if runs[best+1]-runs[best] >= 2 {
				partition[i] = e[runs[best]:runs[best+1]]
			} else {
				valueEqClass[e[runs[best]].ID] = -e[runs[best]].ID
				partition[i] = nil
			}
			for r := 0; r < len(runs)-1; r++ {
				if r == best {
					continue
				}
				g := e[runs[r]:runs[r+1]]
				if len(g) == 1 {
					valueEqClass[g[0].ID] = -g[0].ID
					continue
				}
				for _, v := range g {
					valueEqClass[v.ID] = pNum
				}
				pNum++
				partition = append(partition, g)
			}
		}
		if !changed {
			break
		}
	}
	return partition, pNum, true
}
