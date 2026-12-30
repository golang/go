// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package slices

import "cmp"

// LaminarQuickLimit exposes laminarQuick with an explicit recursion budget
// and RNG seed, returning the updated RNG state so tests can verify the
// heapsort fallback and budget decrement directly.
func LaminarQuickLimit[E cmp.Ordered](x []E, limit int, seed uint64) uint64 {
	rng := xorshift(seed)
	laminarQuick(x, 0, len(x), limit, &rng)
	return uint64(rng)
}

// XorshiftStep advances the internal xorshift RNG n times.
func XorshiftStep(seed uint64, n int) uint64 {
	rng := xorshift(seed)
	for range n {
		rng.Next()
	}
	return uint64(rng)
}

// LaminarMerge merges the sorted, non-empty runs x[:mid] and x[mid:].
func LaminarMerge[E cmp.Ordered](x []E, mid int) { laminarMerge(x, mid) }

// LaminarProbe exposes the run scanner: the run found at the start of x
// is x[:w], its outliers are x[w:end].
func LaminarProbe[E cmp.Ordered](x []E) (w, end int, desc bool) { return laminarProbe(x) }
