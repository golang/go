// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package types2

import (
	"cmd/compile/internal/syntax"
	. "internal/types/errors"
)

func (check *Checker) logosIndexedElts(elts []syntax.Expr, typ Type, length int64) int64 {
	visited := make(map[int64]bool, len(elts))
	var index, max int64
	deferredIndex := false
	hasPendingIndex := false
	for _, e := range elts {
		// determine and check index
		validIndex := false
		eval := e
		if kv, _ := e.(*syntax.KeyValueExpr); kv != nil {
			if typ, i, pending := check.indexPending(kv.Key, length); pending {
				deferredIndex = true
				hasPendingIndex = true
			} else if isValid(typ) {
				if i >= 0 {
					index = i
					validIndex = true
					deferredIndex = false
				} else {
					check.errorf(e, InvalidLitIndex, "index %s must be integer constant", kv.Key)
				}
			}
			eval = kv.Value
		} else if deferredIndex {
			// The position depends on an earlier pending key and is checked
			// again after specialization.
		} else if length >= 0 && index >= length {
			check.errorf(e, OversizeArrayLit, "index %d is out of bounds (>= %d)", index, length)
		} else {
			validIndex = true
		}

		// if we have a valid index, check for duplicate entries
		if validIndex {
			if visited[index] {
				check.errorf(e, DuplicateLitKey, "duplicate index %d in array or slice literal", index)
			}
			visited[index] = true
		}
		index++
		if !deferredIndex && index > max {
			max = index
		}

		// check element against composite literal element type
		var x operand
		if !check.logosLambdaDefer(&x, eval) {
			check.genericExpr(&x, eval, typ)
		}
		check.assignment(&x, typ, "array or slice literal")
	}
	if hasPendingIndex && length < 0 {
		return logosPendingArrayLen
	}
	return max
}
