// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package slices

import (
	"cmp"
	"internal/goarch"
	"math/bits"
)

// Keep the numeric instantiations in this package. Calling the generic
// functions from Sort makes every caller compile all the networks.
// Inlining these wrappers also loses escape information for the
// imported instantiations, even for callers sorting strings.

//go:noinline
func sortInts(x []int) { laminarSort(x) }

//go:noinline
func sortInt8s(x []int8) { laminarSort(x) }

//go:noinline
func sortInt16s(x []int16) { laminarSort(x) }

//go:noinline
func sortInt32s(x []int32) { laminarSort(x) }

//go:noinline
func sortInt64s(x []int64) { laminarSort(x) }

//go:noinline
func sortUints(x []uint) { laminarSort(x) }

//go:noinline
func sortUint8s(x []uint8) { laminarSort(x) }

//go:noinline
func sortUint16s(x []uint16) { laminarSort(x) }

//go:noinline
func sortUint32s(x []uint32) { laminarSort(x) }

//go:noinline
func sortUint64s(x []uint64) { laminarSort(x) }

//go:noinline
func sortUintptrs(x []uintptr) { laminarSort(x) }

//go:noinline
func sortFloat32s(x []float32) { laminarSortFloat(x) }

//go:noinline
func sortFloat64s(x []float64) { laminarSortFloat(x) }

// laminarSortFloat moves NaNs to the front before using ordinary
// comparisons. Swap the original values to preserve their payloads.
func laminarSortFloat[E float32 | float64](x []E) {
	n := 0
	for i, v := range x {
		if v != v {
			x[n], x[i] = v, x[n]
			n++
		}
	}
	laminarSort(x[n:])
}

// laminarSort sorts numbers. It looks for long monotone runs, sorts the
// gaps with quicksort and merges the results in place. On unstructured
// input the gaps coalesce into a single call to quicksort.
func laminarSort[E cmp.Ordered](x []E) {
	if len(x) < 2 {
		return
	}

	// Check for sorted input before setting up the run table.
	i := laminarPrefix(x)
	if i == len(x) {
		return
	}
	if len(x) <= 16 {
		laminarNetwork(x, x)
		return
	}
	first := laminarRun(x, i)
	if first == len(x) {
		return
	}
	if len(x) <= 32 {
		laminarSmall(x)
		return
	}
	laminarRuns(x, first)
}

// laminarRuns considers at most 16 long runs, with at most one unsorted
// gap before, between and after them. Limiting the number of runs matters:
// in-place merging by rotation can take O(n log n) moves per merge level.
func laminarRuns[E cmp.Ordered](x []E, first int) {
	const maxRuns = 16
	minRun := max(32, (len(x)-1)/maxRuns+1)
	var ends [2*maxRuns + 1]int
	count, start := 0, 0
	i := minRun
	if first >= minRun {
		ends[0] = first
		count, start, i = 1, first, first
	}
	for len(x)-i >= minRun {
		run := laminarRun(x[i:], laminarPrefix(x[i:]))
		if run < minRun {
			i += minRun
			continue
		}
		if start < i {
			laminarQuickSort(x[start:i])
			ends[count] = i
			count++
		}
		i += run
		start = i
		ends[count] = i
		count++
	}
	if start < len(x) {
		laminarQuickSort(x[start:])
		ends[count] = len(x)
		count++
	}

	// Merge adjacent pairs, carrying an odd run to the next pass.
	for count > 1 {
		start = 0
		for i := 0; i < count; i += 2 {
			end := ends[min(i+1, count-1)]
			if i+1 < count {
				laminarMerge(x[start:end], ends[i]-start)
			}
			ends[i/2] = end
			start = end
		}
		count = (count + 1) / 2
	}
}

// laminarPrefix returns the length of the nondecreasing prefix of a
// nonempty slice. Check four pairs at a time to reduce loop overhead.
func laminarPrefix[E cmp.Ordered](x []E) int {
	i := 1
	for i <= len(x)-4 && x[i-1] <= x[i] && x[i] <= x[i+1] &&
		x[i+1] <= x[i+2] && x[i+2] <= x[i+3] {
		i += 4
	}
	for i < len(x) && x[i-1] <= x[i] {
		i++
	}
	return i
}

// laminarRun returns the length of a sorted prefix, or zero if the
// initial run is too short. Start with a nondecreasing prefix of
// length i. Reverse descending runs and leave rejected elements
// immediately after the compacted chain.
func laminarRun[E cmp.Ordered](x []E, i int) int {
	if i == len(x) {
		return i
	}
	// A drop after a constant prefix starts a descending run.
	desc := x[i-1] == x[0]
	if desc {
		for i < len(x) && x[i] <= x[i-1] {
			i++
		}
		if i == len(x) {
			Reverse(x)
			return i
		}
	}
	if i < 8 {
		return 0
	}

	top := i
	for misses := 0; i < len(x) && i-top <= top/4; i++ {
		v := x[i]
		if laminarFollows(v, x[top-1], desc) {
			x[top], x[i] = v, x[top]
			top++
			misses = 0
			continue
		}
		// If the previous element was the outlier, evict it instead.
		if laminarFollows(v, x[top-2], desc) {
			x[top-1], x[i] = v, x[top-1]
			misses = 0
			continue
		}
		misses++
		if misses == 8 {
			// A short block of outliers may have raised the end of
			// the chain. Drop up to eight entries and retry the first
			// rejected value if it can now extend the chain.
			first := i - 7
			if !laminarFollows(x[i], x[first], desc) {
				break
			}
			j := top - 2
			for j >= max(2, top-8) && !laminarFollows(x[first], x[j-1], desc) {
				j--
			}
			if j < max(2, top-8) {
				break
			}
			top, i, misses = j, first-1, 0
		}
	}
	if desc {
		Reverse(x[:top])
	}
	return top
}

func laminarFollows[E cmp.Ordered](v, prev E, desc bool) bool {
	if desc {
		return v <= prev
	}
	return v >= prev
}

func laminarQuickSort[E cmp.Ordered](x []E) {
	rng := xorshift(uint64(len(x))*0x9e3779b97f4a7c15 | 1)
	laminarQuick(x, 0, len(x), bits.Len(uint(len(x))), &rng)
}

// laminarQuick sorts x[a:b]. Like pdqsort, it charges a bad split against
// a logarithmic budget. All other splits shrink both children by at least
// an eighth (rounded down). Recurse only on the smaller child.
func laminarQuick[E cmp.Ordered](x []E, a, b, limit int, rng *xorshift) {
	for b-a > 32 {
		if limit == 0 {
			// On 32-bit systems, a byte slice may be large enough
			// for 2*root+1 in siftDownOrdered to overflow.
			if bits.UintSize == 32 && b-a > 1<<30 {
				m := a + (b-a)/2
				heapSortOrdered(x, a, m)
				heapSortOrdered(x, m, b)
				laminarMerge(x[a:b], m-a)
				return
			}
			heapSortOrdered(x, a, b)
			return
		}
		n := b - a
		p := a + laminarPivot(x[a:b], rng, (bits.Len(uint(n))-2)/3)
		pivot := x[p]
		x[a], x[p] = pivot, x[a]

		// x[a-1], when present, is a lower bound on this partition.
		// If it equals the pivot, there is no need for a less-than pass.
		m := a
		if a == 0 || x[a-1] < pivot {
			m += laminarPartition(x[a+1:b], pivot)
			x[a], x[m] = x[m], x[a]
		}
		r := m + 1
		if m-a < n/8 {
			// A small left side can indicate many equal elements.
			// Remove them before assessing the balance of the split.
			r += laminarEqual(x[r:b], pivot)
		}
		if max(m-a, b-r) > n-n/8 {
			limit--
		}
		if m-a < b-r {
			laminarQuick(x, a, m, limit, rng)
			a = r
		} else {
			laminarQuick(x, r, b, limit, rng)
			b = m
		}
	}
	if b-a <= 16 {
		laminarNetwork(x[a:b], x[a:b])
	} else {
		laminarSmall(x[a:b])
	}
}

// laminarPivot takes the median of three samples, recursively. Each
// eightfold increase in length triples the sample size. Sampling with
// replacement avoids shuffling the input.
func laminarPivot[E cmp.Ordered](x []E, rng *xorshift, height int) int {
	var a, b, c int
	if height == 1 {
		i, _ := bits.Mul64(rng.Next(), uint64(len(x)))
		j, _ := bits.Mul64(rng.Next(), uint64(len(x)))
		k, _ := bits.Mul64(rng.Next(), uint64(len(x)))
		a, b, c = int(i), int(j), int(k)
	} else {
		a = laminarPivot(x, rng, height-1)
		b = laminarPivot(x, rng, height-1)
		c = laminarPivot(x, rng, height-1)
	}
	ab, bc, ac := x[a] < x[b], x[b] < x[c], x[a] < x[c]
	if ab == bc {
		return b
	}
	if ab == ac {
		return c
	}
	return a
}

// laminarPartition moves elements less than pivot to the front and
// returns their count. This is cyclic Lomuto partitioning (ipnsort).
// Save x[0] to create a hole. At the start of iteration i, x[:k] is
// below pivot, x[k:i-1] is at least pivot, and the hole is at i-1.
// Incrementing k by a conditional 0 or 1 allows branchless code.
func laminarPartition[E cmp.Ordered](x []E, pivot E) int {
	first := x[0]
	k := 0
	for i := 1; i < len(x); i++ {
		v := x[i]
		x[i-1], x[k] = x[k], v
		inc := 0
		if v < pivot {
			inc = 1
		}
		k += inc
	}
	x[len(x)-1], x[k] = x[k], first
	if first < pivot {
		k++
	}
	return k
}

// laminarEqual moves elements equal to pivot to the front of x.
// No element in x is smaller than pivot.
func laminarEqual[E cmp.Ordered](x []E, pivot E) int {
	k := 0
	for i, v := range x {
		x[i], x[k] = x[k], v
		inc := 0
		if v == pivot {
			inc = 1
		}
		k += inc
	}
	return k
}

// laminarMerge merges the two sorted runs x[:mid] and x[mid:].
// Keep the scratch array out of both quicksort and recursive merge frames.
//
//go:noinline
func laminarMerge[E cmp.Ordered](x []E, mid int) {
	var buf [512]E
	laminarMergeRec(x, mid, buf[:])
}

func laminarMergeRec[E cmp.Ordered](x []E, mid int, buf []E) {
	n := len(x)
	if mid == 0 || mid == n || x[mid-1] <= x[mid] {
		return
	}
	if x[n-1] <= x[0] {
		rotateLeft(x, mid)
		return
	}
	if n <= len(buf) {
		copy(buf, x)
		laminarMergeEnds(x, buf[:mid], buf[mid:n])
		return
	}
	// If one side fits, save it and merge away from that end.
	if mid <= len(buf) {
		copy(buf, x[:mid])
		i, j := 0, mid
		for k := 0; i < mid; k++ {
			if j < n && x[j] < buf[i] {
				x[k] = x[j]
				j++
			} else {
				x[k] = buf[i]
				i++
			}
		}
		return
	}
	if n-mid <= len(buf) {
		copy(buf, x[mid:])
		i, j := mid, n-mid
		for k := n - 1; j > 0; k-- {
			if i > 0 && buf[j-1] < x[i-1] {
				i--
				x[k] = x[i]
			} else {
				j--
				x[k] = buf[j]
			}
		}
		return
	}

	// As in symMergeOrdered, find how many of the first n/2 outputs
	// come from the left run. Rotate the middle two blocks to put the
	// two half-size merge problems side by side.
	h := n / 2
	lo, hi := max(0, h-(n-mid)), min(h, mid)
	for lo < hi {
		i := lo + (hi-lo)/2
		if x[i] <= x[mid+(h-i)-1] {
			lo = i + 1
		} else {
			hi = i
		}
	}
	j := mid + (h - lo)
	rotateLeft(x[lo:j], mid-lo)
	laminarMergeRec(x[:h], lo, buf)
	laminarMergeRec(x[h:], j-h, buf)
}

// laminarSmall sorts 17 to 32 elements. Sort each half into scratch
// space and merge directly back to x.
//
//go:noinline
func laminarSmall[E cmp.Ordered](x []E) {
	var buf [32]E
	h := len(x) / 2
	a, b := buf[:h], buf[h:len(x)]
	laminarNetwork(x[:h], a)
	laminarNetwork(x[h:], b)
	laminarMergeEnds(x, a, b)
}

// laminarMergeEnds merges a and b into dst from both ends independently.
// Each end can take min(len(a), len(b)) steps without running off either
// input. Break ties in opposite directions so the cursors meet exactly.
// Copy the selected operand: min alone could pick the wrong signed zero.
func laminarMergeEnds[E cmp.Ordered](dst, a, b []E) {
	i, j := 0, 0
	p, q := len(a), len(b)
	for k := 0; k < min(len(a), len(b)); k++ {
		x, y := a[i], b[j]
		v, inc := x, 0
		if y < x {
			v, inc = y, 1
		}
		dst[k] = v
		i += 1 - inc
		j += inc

		x, y = a[p-1], b[q-1]
		v, inc = y, 0
		if y < x {
			v, inc = x, 1
		}
		dst[len(dst)-1-k] = v
		p -= inc
		q -= 1 - inc
	}
	for i < p && j < q {
		if b[j] < a[i] {
			dst[i+j] = b[j]
			j++
		} else {
			dst[i+j] = a[i]
			i++
		}
	}
	if i < p {
		copy(dst[i+j:], a[i:p])
	} else if j < q {
		copy(dst[i+j:], b[j:q])
	}
}

// laminarPair orders two non-NaN values. On amd64 a conditional swap
// compiles to MINSD and MAXSD for float64. The built-ins are considerably
// more expensive there because each must handle NaNs and signed zeros
// independently. On arm64 they map directly to FMIN and FMAX.
func laminarPair[E cmp.Ordered](a, b E) (E, E) {
	if goarch.IsAmd64 != 0 {
		if b < a {
			a, b = b, a
		}
		return a, b
	}
	return min(a, b), max(a, b)
}

// laminarNetwork sorts up to 16 elements from src into dst, which may
// alias src. These are the small sorting networks catalogued by Bert
// Dobbelaere (https://bertdobbelaere.github.io/sorting_networks.html).
// Keep the wires in local variables so the compiler can use registers.
// With NaNs removed, paired min and max preserve both signs of zero.
func laminarNetwork[E cmp.Ordered](src, dst []E) {
	switch len(src) {
	case 1:
		dst[0] = src[0]
	case 2:
		_ = dst[1]
		x0, x1 := src[0], src[1]
		x0, x1 = laminarPair(x0, x1)
		dst[0], dst[1] = x0, x1
	case 3:
		_ = dst[2]
		x0, x1, x2 := src[0], src[1], src[2]
		x0, x2 = laminarPair(x0, x2)
		x0, x1 = laminarPair(x0, x1)
		x1, x2 = laminarPair(x1, x2)
		dst[0], dst[1], dst[2] = x0, x1, x2
	case 4:
		_ = dst[3]
		x0, x1, x2, x3 := src[0], src[1], src[2], src[3]
		x0, x2 = laminarPair(x0, x2)
		x1, x3 = laminarPair(x1, x3)
		x0, x1 = laminarPair(x0, x1)
		x2, x3 = laminarPair(x2, x3)
		x1, x2 = laminarPair(x1, x2)
		dst[0], dst[1], dst[2], dst[3] = x0, x1, x2, x3
	case 5:
		_ = dst[4]
		x0, x1, x2, x3, x4 := src[0], src[1], src[2], src[3], src[4]
		x0, x3 = laminarPair(x0, x3)
		x1, x4 = laminarPair(x1, x4)
		x0, x2 = laminarPair(x0, x2)
		x1, x3 = laminarPair(x1, x3)
		x0, x1 = laminarPair(x0, x1)
		x2, x4 = laminarPair(x2, x4)
		x1, x2 = laminarPair(x1, x2)
		x3, x4 = laminarPair(x3, x4)
		x2, x3 = laminarPair(x2, x3)
		dst[0], dst[1], dst[2], dst[3], dst[4] = x0, x1, x2, x3, x4
	case 6:
		_ = dst[5]
		x0, x1, x2, x3, x4, x5 := src[0], src[1], src[2], src[3], src[4], src[5]
		x0, x5 = laminarPair(x0, x5)
		x1, x3 = laminarPair(x1, x3)
		x2, x4 = laminarPair(x2, x4)
		x1, x2 = laminarPair(x1, x2)
		x3, x4 = laminarPair(x3, x4)
		x0, x3 = laminarPair(x0, x3)
		x2, x5 = laminarPair(x2, x5)
		x0, x1 = laminarPair(x0, x1)
		x2, x3 = laminarPair(x2, x3)
		x4, x5 = laminarPair(x4, x5)
		x1, x2 = laminarPair(x1, x2)
		x3, x4 = laminarPair(x3, x4)
		dst[0], dst[1], dst[2], dst[3], dst[4], dst[5] = x0, x1, x2, x3, x4, x5
	case 7:
		_ = dst[6]
		x0, x1, x2, x3, x4, x5, x6 := src[0], src[1], src[2], src[3], src[4], src[5], src[6]
		x0, x6 = laminarPair(x0, x6)
		x2, x3 = laminarPair(x2, x3)
		x4, x5 = laminarPair(x4, x5)
		x0, x2 = laminarPair(x0, x2)
		x1, x4 = laminarPair(x1, x4)
		x3, x6 = laminarPair(x3, x6)
		x0, x1 = laminarPair(x0, x1)
		x2, x5 = laminarPair(x2, x5)
		x3, x4 = laminarPair(x3, x4)
		x1, x2 = laminarPair(x1, x2)
		x4, x6 = laminarPair(x4, x6)
		x2, x3 = laminarPair(x2, x3)
		x4, x5 = laminarPair(x4, x5)
		x1, x2 = laminarPair(x1, x2)
		x3, x4 = laminarPair(x3, x4)
		x5, x6 = laminarPair(x5, x6)
		dst[0], dst[1], dst[2], dst[3], dst[4], dst[5], dst[6] = x0, x1, x2, x3, x4, x5, x6
	case 8:
		_ = dst[7]
		x0, x1, x2, x3, x4, x5, x6, x7 := src[0], src[1], src[2], src[3], src[4], src[5], src[6], src[7]
		x0, x2 = laminarPair(x0, x2)
		x1, x3 = laminarPair(x1, x3)
		x4, x6 = laminarPair(x4, x6)
		x5, x7 = laminarPair(x5, x7)
		x0, x4 = laminarPair(x0, x4)
		x1, x5 = laminarPair(x1, x5)
		x2, x6 = laminarPair(x2, x6)
		x3, x7 = laminarPair(x3, x7)
		x0, x1 = laminarPair(x0, x1)
		x2, x3 = laminarPair(x2, x3)
		x4, x5 = laminarPair(x4, x5)
		x6, x7 = laminarPair(x6, x7)
		x2, x4 = laminarPair(x2, x4)
		x3, x5 = laminarPair(x3, x5)
		x1, x4 = laminarPair(x1, x4)
		x3, x6 = laminarPair(x3, x6)
		x1, x2 = laminarPair(x1, x2)
		x3, x4 = laminarPair(x3, x4)
		x5, x6 = laminarPair(x5, x6)
		dst[0], dst[1], dst[2], dst[3], dst[4], dst[5], dst[6], dst[7] = x0, x1, x2, x3, x4, x5, x6, x7
	case 9:
		_ = dst[8]
		x0, x1, x2, x3, x4, x5, x6, x7, x8 := src[0], src[1], src[2], src[3], src[4], src[5], src[6], src[7], src[8]
		x0, x3 = laminarPair(x0, x3)
		x1, x7 = laminarPair(x1, x7)
		x2, x5 = laminarPair(x2, x5)
		x4, x8 = laminarPair(x4, x8)
		x0, x7 = laminarPair(x0, x7)
		x2, x4 = laminarPair(x2, x4)
		x3, x8 = laminarPair(x3, x8)
		x5, x6 = laminarPair(x5, x6)
		x0, x2 = laminarPair(x0, x2)
		x1, x3 = laminarPair(x1, x3)
		x4, x5 = laminarPair(x4, x5)
		x7, x8 = laminarPair(x7, x8)
		x1, x4 = laminarPair(x1, x4)
		x3, x6 = laminarPair(x3, x6)
		x5, x7 = laminarPair(x5, x7)
		x0, x1 = laminarPair(x0, x1)
		x2, x4 = laminarPair(x2, x4)
		x3, x5 = laminarPair(x3, x5)
		x6, x8 = laminarPair(x6, x8)
		x2, x3 = laminarPair(x2, x3)
		x4, x5 = laminarPair(x4, x5)
		x6, x7 = laminarPair(x6, x7)
		x1, x2 = laminarPair(x1, x2)
		x3, x4 = laminarPair(x3, x4)
		x5, x6 = laminarPair(x5, x6)
		dst[0], dst[1], dst[2], dst[3], dst[4], dst[5], dst[6], dst[7], dst[8] = x0, x1, x2, x3, x4, x5, x6, x7, x8
	case 10:
		_ = dst[9]
		x0, x1, x2, x3, x4, x5 := src[0], src[1], src[2], src[3], src[4], src[5]
		x6, x7, x8, x9 := src[6], src[7], src[8], src[9]
		x0, x8 = laminarPair(x0, x8)
		x1, x9 = laminarPair(x1, x9)
		x2, x7 = laminarPair(x2, x7)
		x3, x5 = laminarPair(x3, x5)
		x4, x6 = laminarPair(x4, x6)
		x0, x2 = laminarPair(x0, x2)
		x1, x4 = laminarPair(x1, x4)
		x5, x8 = laminarPair(x5, x8)
		x7, x9 = laminarPair(x7, x9)
		x0, x3 = laminarPair(x0, x3)
		x2, x4 = laminarPair(x2, x4)
		x5, x7 = laminarPair(x5, x7)
		x6, x9 = laminarPair(x6, x9)
		x0, x1 = laminarPair(x0, x1)
		x3, x6 = laminarPair(x3, x6)
		x8, x9 = laminarPair(x8, x9)
		x1, x5 = laminarPair(x1, x5)
		x2, x3 = laminarPair(x2, x3)
		x4, x8 = laminarPair(x4, x8)
		x6, x7 = laminarPair(x6, x7)
		x1, x2 = laminarPair(x1, x2)
		x3, x5 = laminarPair(x3, x5)
		x4, x6 = laminarPair(x4, x6)
		x7, x8 = laminarPair(x7, x8)
		x2, x3 = laminarPair(x2, x3)
		x4, x5 = laminarPair(x4, x5)
		x6, x7 = laminarPair(x6, x7)
		x3, x4 = laminarPair(x3, x4)
		x5, x6 = laminarPair(x5, x6)
		dst[0], dst[1], dst[2], dst[3], dst[4], dst[5] = x0, x1, x2, x3, x4, x5
		dst[6], dst[7], dst[8], dst[9] = x6, x7, x8, x9
	case 11:
		_ = dst[10]
		x0, x1, x2, x3, x4, x5 := src[0], src[1], src[2], src[3], src[4], src[5]
		x6, x7, x8, x9, x10 := src[6], src[7], src[8], src[9], src[10]
		x0, x9 = laminarPair(x0, x9)
		x1, x6 = laminarPair(x1, x6)
		x2, x4 = laminarPair(x2, x4)
		x3, x7 = laminarPair(x3, x7)
		x5, x8 = laminarPair(x5, x8)
		x0, x1 = laminarPair(x0, x1)
		x3, x5 = laminarPair(x3, x5)
		x4, x10 = laminarPair(x4, x10)
		x6, x9 = laminarPair(x6, x9)
		x7, x8 = laminarPair(x7, x8)
		x1, x3 = laminarPair(x1, x3)
		x2, x5 = laminarPair(x2, x5)
		x4, x7 = laminarPair(x4, x7)
		x8, x10 = laminarPair(x8, x10)
		x0, x4 = laminarPair(x0, x4)
		x1, x2 = laminarPair(x1, x2)
		x3, x7 = laminarPair(x3, x7)
		x5, x9 = laminarPair(x5, x9)
		x6, x8 = laminarPair(x6, x8)
		x0, x1 = laminarPair(x0, x1)
		x2, x6 = laminarPair(x2, x6)
		x4, x5 = laminarPair(x4, x5)
		x7, x8 = laminarPair(x7, x8)
		x9, x10 = laminarPair(x9, x10)
		x2, x4 = laminarPair(x2, x4)
		x3, x6 = laminarPair(x3, x6)
		x5, x7 = laminarPair(x5, x7)
		x8, x9 = laminarPair(x8, x9)
		x1, x2 = laminarPair(x1, x2)
		x3, x4 = laminarPair(x3, x4)
		x5, x6 = laminarPair(x5, x6)
		x7, x8 = laminarPair(x7, x8)
		x2, x3 = laminarPair(x2, x3)
		x4, x5 = laminarPair(x4, x5)
		x6, x7 = laminarPair(x6, x7)
		dst[0], dst[1], dst[2], dst[3], dst[4], dst[5] = x0, x1, x2, x3, x4, x5
		dst[6], dst[7], dst[8], dst[9], dst[10] = x6, x7, x8, x9, x10
	case 12:
		_ = dst[11]
		x0, x1, x2, x3, x4, x5 := src[0], src[1], src[2], src[3], src[4], src[5]
		x6, x7, x8, x9, x10, x11 := src[6], src[7], src[8], src[9], src[10], src[11]
		x0, x8 = laminarPair(x0, x8)
		x1, x7 = laminarPair(x1, x7)
		x2, x6 = laminarPair(x2, x6)
		x3, x11 = laminarPair(x3, x11)
		x4, x10 = laminarPair(x4, x10)
		x5, x9 = laminarPair(x5, x9)
		x0, x1 = laminarPair(x0, x1)
		x2, x5 = laminarPair(x2, x5)
		x3, x4 = laminarPair(x3, x4)
		x6, x9 = laminarPair(x6, x9)
		x7, x8 = laminarPair(x7, x8)
		x10, x11 = laminarPair(x10, x11)
		x0, x2 = laminarPair(x0, x2)
		x1, x6 = laminarPair(x1, x6)
		x5, x10 = laminarPair(x5, x10)
		x9, x11 = laminarPair(x9, x11)
		x0, x3 = laminarPair(x0, x3)
		x1, x2 = laminarPair(x1, x2)
		x4, x6 = laminarPair(x4, x6)
		x5, x7 = laminarPair(x5, x7)
		x8, x11 = laminarPair(x8, x11)
		x9, x10 = laminarPair(x9, x10)
		x1, x4 = laminarPair(x1, x4)
		x3, x5 = laminarPair(x3, x5)
		x6, x8 = laminarPair(x6, x8)
		x7, x10 = laminarPair(x7, x10)
		x1, x3 = laminarPair(x1, x3)
		x2, x5 = laminarPair(x2, x5)
		x6, x9 = laminarPair(x6, x9)
		x8, x10 = laminarPair(x8, x10)
		x2, x3 = laminarPair(x2, x3)
		x4, x5 = laminarPair(x4, x5)
		x6, x7 = laminarPair(x6, x7)
		x8, x9 = laminarPair(x8, x9)
		x4, x6 = laminarPair(x4, x6)
		x5, x7 = laminarPair(x5, x7)
		x3, x4 = laminarPair(x3, x4)
		x5, x6 = laminarPair(x5, x6)
		x7, x8 = laminarPair(x7, x8)
		dst[0], dst[1], dst[2], dst[3], dst[4], dst[5] = x0, x1, x2, x3, x4, x5
		dst[6], dst[7], dst[8], dst[9], dst[10], dst[11] = x6, x7, x8, x9, x10, x11
	case 13:
		_ = dst[12]
		x0, x1, x2, x3, x4, x5 := src[0], src[1], src[2], src[3], src[4], src[5]
		x6, x7, x8, x9, x10, x11 := src[6], src[7], src[8], src[9], src[10], src[11]
		x12 := src[12]
		x0, x12 = laminarPair(x0, x12)
		x1, x10 = laminarPair(x1, x10)
		x2, x9 = laminarPair(x2, x9)
		x3, x7 = laminarPair(x3, x7)
		x5, x11 = laminarPair(x5, x11)
		x6, x8 = laminarPair(x6, x8)
		x1, x6 = laminarPair(x1, x6)
		x2, x3 = laminarPair(x2, x3)
		x4, x11 = laminarPair(x4, x11)
		x7, x9 = laminarPair(x7, x9)
		x8, x10 = laminarPair(x8, x10)
		x0, x4 = laminarPair(x0, x4)
		x1, x2 = laminarPair(x1, x2)
		x3, x6 = laminarPair(x3, x6)
		x7, x8 = laminarPair(x7, x8)
		x9, x10 = laminarPair(x9, x10)
		x11, x12 = laminarPair(x11, x12)
		x4, x6 = laminarPair(x4, x6)
		x5, x9 = laminarPair(x5, x9)
		x8, x11 = laminarPair(x8, x11)
		x10, x12 = laminarPair(x10, x12)
		x0, x5 = laminarPair(x0, x5)
		x3, x8 = laminarPair(x3, x8)
		x4, x7 = laminarPair(x4, x7)
		x6, x11 = laminarPair(x6, x11)
		x9, x10 = laminarPair(x9, x10)
		x0, x1 = laminarPair(x0, x1)
		x2, x5 = laminarPair(x2, x5)
		x6, x9 = laminarPair(x6, x9)
		x7, x8 = laminarPair(x7, x8)
		x10, x11 = laminarPair(x10, x11)
		x1, x3 = laminarPair(x1, x3)
		x2, x4 = laminarPair(x2, x4)
		x5, x6 = laminarPair(x5, x6)
		x9, x10 = laminarPair(x9, x10)
		x1, x2 = laminarPair(x1, x2)
		x3, x4 = laminarPair(x3, x4)
		x5, x7 = laminarPair(x5, x7)
		x6, x8 = laminarPair(x6, x8)
		x2, x3 = laminarPair(x2, x3)
		x4, x5 = laminarPair(x4, x5)
		x6, x7 = laminarPair(x6, x7)
		x8, x9 = laminarPair(x8, x9)
		x3, x4 = laminarPair(x3, x4)
		x5, x6 = laminarPair(x5, x6)
		dst[0], dst[1], dst[2], dst[3], dst[4], dst[5] = x0, x1, x2, x3, x4, x5
		dst[6], dst[7], dst[8], dst[9], dst[10], dst[11] = x6, x7, x8, x9, x10, x11
		dst[12] = x12
	case 14:
		_ = dst[13]
		x0, x1, x2, x3, x4, x5 := src[0], src[1], src[2], src[3], src[4], src[5]
		x6, x7, x8, x9, x10, x11 := src[6], src[7], src[8], src[9], src[10], src[11]
		x12, x13 := src[12], src[13]
		x0, x1 = laminarPair(x0, x1)
		x2, x3 = laminarPair(x2, x3)
		x4, x5 = laminarPair(x4, x5)
		x6, x7 = laminarPair(x6, x7)
		x8, x9 = laminarPair(x8, x9)
		x10, x11 = laminarPair(x10, x11)
		x12, x13 = laminarPair(x12, x13)
		x0, x2 = laminarPair(x0, x2)
		x1, x3 = laminarPair(x1, x3)
		x4, x8 = laminarPair(x4, x8)
		x5, x9 = laminarPair(x5, x9)
		x10, x12 = laminarPair(x10, x12)
		x11, x13 = laminarPair(x11, x13)
		x0, x4 = laminarPair(x0, x4)
		x1, x2 = laminarPair(x1, x2)
		x3, x7 = laminarPair(x3, x7)
		x5, x8 = laminarPair(x5, x8)
		x6, x10 = laminarPair(x6, x10)
		x9, x13 = laminarPair(x9, x13)
		x11, x12 = laminarPair(x11, x12)
		x0, x6 = laminarPair(x0, x6)
		x1, x5 = laminarPair(x1, x5)
		x3, x9 = laminarPair(x3, x9)
		x4, x10 = laminarPair(x4, x10)
		x7, x13 = laminarPair(x7, x13)
		x8, x12 = laminarPair(x8, x12)
		x2, x10 = laminarPair(x2, x10)
		x3, x11 = laminarPair(x3, x11)
		x4, x6 = laminarPair(x4, x6)
		x7, x9 = laminarPair(x7, x9)
		x1, x3 = laminarPair(x1, x3)
		x2, x8 = laminarPair(x2, x8)
		x5, x11 = laminarPair(x5, x11)
		x6, x7 = laminarPair(x6, x7)
		x10, x12 = laminarPair(x10, x12)
		x1, x4 = laminarPair(x1, x4)
		x2, x6 = laminarPair(x2, x6)
		x3, x5 = laminarPair(x3, x5)
		x7, x11 = laminarPair(x7, x11)
		x8, x10 = laminarPair(x8, x10)
		x9, x12 = laminarPair(x9, x12)
		x2, x4 = laminarPair(x2, x4)
		x3, x6 = laminarPair(x3, x6)
		x5, x8 = laminarPair(x5, x8)
		x7, x10 = laminarPair(x7, x10)
		x9, x11 = laminarPair(x9, x11)
		x3, x4 = laminarPair(x3, x4)
		x5, x6 = laminarPair(x5, x6)
		x7, x8 = laminarPair(x7, x8)
		x9, x10 = laminarPair(x9, x10)
		x6, x7 = laminarPair(x6, x7)
		dst[0], dst[1], dst[2], dst[3], dst[4], dst[5] = x0, x1, x2, x3, x4, x5
		dst[6], dst[7], dst[8], dst[9], dst[10], dst[11] = x6, x7, x8, x9, x10, x11
		dst[12], dst[13] = x12, x13
	case 15:
		_ = dst[14]
		x0, x1, x2, x3, x4, x5 := src[0], src[1], src[2], src[3], src[4], src[5]
		x6, x7, x8, x9, x10, x11 := src[6], src[7], src[8], src[9], src[10], src[11]
		x12, x13, x14 := src[12], src[13], src[14]
		x1, x2 = laminarPair(x1, x2)
		x3, x10 = laminarPair(x3, x10)
		x4, x14 = laminarPair(x4, x14)
		x5, x8 = laminarPair(x5, x8)
		x6, x13 = laminarPair(x6, x13)
		x7, x12 = laminarPair(x7, x12)
		x9, x11 = laminarPair(x9, x11)
		x0, x14 = laminarPair(x0, x14)
		x1, x5 = laminarPair(x1, x5)
		x2, x8 = laminarPair(x2, x8)
		x3, x7 = laminarPair(x3, x7)
		x6, x9 = laminarPair(x6, x9)
		x10, x12 = laminarPair(x10, x12)
		x11, x13 = laminarPair(x11, x13)
		x0, x7 = laminarPair(x0, x7)
		x1, x6 = laminarPair(x1, x6)
		x2, x9 = laminarPair(x2, x9)
		x4, x10 = laminarPair(x4, x10)
		x5, x11 = laminarPair(x5, x11)
		x8, x13 = laminarPair(x8, x13)
		x12, x14 = laminarPair(x12, x14)
		x0, x6 = laminarPair(x0, x6)
		x2, x4 = laminarPair(x2, x4)
		x3, x5 = laminarPair(x3, x5)
		x7, x11 = laminarPair(x7, x11)
		x8, x10 = laminarPair(x8, x10)
		x9, x12 = laminarPair(x9, x12)
		x13, x14 = laminarPair(x13, x14)
		x0, x3 = laminarPair(x0, x3)
		x1, x2 = laminarPair(x1, x2)
		x4, x7 = laminarPair(x4, x7)
		x5, x9 = laminarPair(x5, x9)
		x6, x8 = laminarPair(x6, x8)
		x10, x11 = laminarPair(x10, x11)
		x12, x13 = laminarPair(x12, x13)
		x0, x1 = laminarPair(x0, x1)
		x2, x3 = laminarPair(x2, x3)
		x4, x6 = laminarPair(x4, x6)
		x7, x9 = laminarPair(x7, x9)
		x10, x12 = laminarPair(x10, x12)
		x11, x13 = laminarPair(x11, x13)
		x1, x2 = laminarPair(x1, x2)
		x3, x5 = laminarPair(x3, x5)
		x8, x10 = laminarPair(x8, x10)
		x11, x12 = laminarPair(x11, x12)
		x3, x4 = laminarPair(x3, x4)
		x5, x6 = laminarPair(x5, x6)
		x7, x8 = laminarPair(x7, x8)
		x9, x10 = laminarPair(x9, x10)
		x2, x3 = laminarPair(x2, x3)
		x4, x5 = laminarPair(x4, x5)
		x6, x7 = laminarPair(x6, x7)
		x8, x9 = laminarPair(x8, x9)
		x10, x11 = laminarPair(x10, x11)
		x5, x6 = laminarPair(x5, x6)
		x7, x8 = laminarPair(x7, x8)
		dst[0], dst[1], dst[2], dst[3], dst[4], dst[5] = x0, x1, x2, x3, x4, x5
		dst[6], dst[7], dst[8], dst[9], dst[10], dst[11] = x6, x7, x8, x9, x10, x11
		dst[12], dst[13], dst[14] = x12, x13, x14
	case 16:
		_ = dst[15]
		x0, x1, x2, x3, x4, x5 := src[0], src[1], src[2], src[3], src[4], src[5]
		x6, x7, x8, x9, x10, x11 := src[6], src[7], src[8], src[9], src[10], src[11]
		x12, x13, x14, x15 := src[12], src[13], src[14], src[15]
		x0, x13 = laminarPair(x0, x13)
		x1, x12 = laminarPair(x1, x12)
		x2, x15 = laminarPair(x2, x15)
		x3, x14 = laminarPair(x3, x14)
		x4, x8 = laminarPair(x4, x8)
		x5, x6 = laminarPair(x5, x6)
		x7, x11 = laminarPair(x7, x11)
		x9, x10 = laminarPair(x9, x10)
		x0, x5 = laminarPair(x0, x5)
		x1, x7 = laminarPair(x1, x7)
		x2, x9 = laminarPair(x2, x9)
		x3, x4 = laminarPair(x3, x4)
		x6, x13 = laminarPair(x6, x13)
		x8, x14 = laminarPair(x8, x14)
		x10, x15 = laminarPair(x10, x15)
		x11, x12 = laminarPair(x11, x12)
		x0, x1 = laminarPair(x0, x1)
		x2, x3 = laminarPair(x2, x3)
		x4, x5 = laminarPair(x4, x5)
		x6, x8 = laminarPair(x6, x8)
		x7, x9 = laminarPair(x7, x9)
		x10, x11 = laminarPair(x10, x11)
		x12, x13 = laminarPair(x12, x13)
		x14, x15 = laminarPair(x14, x15)
		x0, x2 = laminarPair(x0, x2)
		x1, x3 = laminarPair(x1, x3)
		x4, x10 = laminarPair(x4, x10)
		x5, x11 = laminarPair(x5, x11)
		x6, x7 = laminarPair(x6, x7)
		x8, x9 = laminarPair(x8, x9)
		x12, x14 = laminarPair(x12, x14)
		x13, x15 = laminarPair(x13, x15)
		x1, x2 = laminarPair(x1, x2)
		x3, x12 = laminarPair(x3, x12)
		x4, x6 = laminarPair(x4, x6)
		x5, x7 = laminarPair(x5, x7)
		x8, x10 = laminarPair(x8, x10)
		x9, x11 = laminarPair(x9, x11)
		x13, x14 = laminarPair(x13, x14)
		x1, x4 = laminarPair(x1, x4)
		x2, x6 = laminarPair(x2, x6)
		x5, x8 = laminarPair(x5, x8)
		x7, x10 = laminarPair(x7, x10)
		x9, x13 = laminarPair(x9, x13)
		x11, x14 = laminarPair(x11, x14)
		x2, x4 = laminarPair(x2, x4)
		x3, x6 = laminarPair(x3, x6)
		x9, x12 = laminarPair(x9, x12)
		x11, x13 = laminarPair(x11, x13)
		x3, x5 = laminarPair(x3, x5)
		x6, x8 = laminarPair(x6, x8)
		x7, x9 = laminarPair(x7, x9)
		x10, x12 = laminarPair(x10, x12)
		x3, x4 = laminarPair(x3, x4)
		x5, x6 = laminarPair(x5, x6)
		x7, x8 = laminarPair(x7, x8)
		x9, x10 = laminarPair(x9, x10)
		x11, x12 = laminarPair(x11, x12)
		x6, x7 = laminarPair(x6, x7)
		x8, x9 = laminarPair(x8, x9)
		dst[0], dst[1], dst[2], dst[3], dst[4], dst[5] = x0, x1, x2, x3, x4, x5
		dst[6], dst[7], dst[8], dst[9], dst[10], dst[11] = x6, x7, x8, x9, x10, x11
		dst[12], dst[13], dst[14], dst[15] = x12, x13, x14, x15
	}
}
