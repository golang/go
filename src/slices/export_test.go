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
