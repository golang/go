// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ssa

import "slices"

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
	var runsBuf [32]int
	keyA, keyB := keyABuf[:0], keyBBuf[:0]
	runs := runsBuf[:0]

	for {
		changed := false
		for i := 0; i < len(partition); i++ {
			e := partition[i]
			if len(e) < 2 {
				continue
			}
			var sortABuf, sortBBuf [8]ID
			sortKeyA, sortKeyB := sortABuf[:0], sortBBuf[:0]
			slices.SortFunc(e, func(v, w *Value) int {
				sortKeyA = kr.keyOf(sortKeyA, v)
				sortKeyB = kr.keyOf(sortKeyB, w)
				return logosCSECmpKeys(sortKeyA, sortKeyB)
			})
			runs = runs[:0]
			runs = append(runs, 0)
			keyA = kr.keyOf(keyA, e[0])
			for j := 1; j < len(e); j++ {
				keyB = kr.keyOf(keyB, e[j])
				if logosCSECmpKeys(keyA, keyB) != 0 {
					runs = append(runs, j)
					keyA, keyB = keyB, keyA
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
