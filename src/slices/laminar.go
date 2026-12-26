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
func sortInt32s(x []int32) { laminarSort(x) }

//go:noinline
func sortInt64s(x []int64) { laminarSort(x) }

//go:noinline
func sortUints(x []uint) { laminarSort(x) }

//go:noinline
func sortUint8s(x []uint8) {
	var counts [256]int
	for _, v := range x {
		counts[v]++
	}
	pos := 0
	for v, c := range counts[:] {
		if c > 0 {
			end := pos + c
			s := x[pos:end]
			b := uint8(v)
			for i := range s {
				s[i] = b
			}
			pos = end
		}
	}
}

//go:noinline
func sortUint32s(x []uint32) { laminarSort(x) }

//go:noinline
func sortUint64s(x []uint64) { laminarSort(x) }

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

const (
	laminarLeafMax      = 32  // quicksort leaves slices of this length to laminarLeaf
	laminarSmallMax     = 64  // longest slice sorted without looking for runs
	laminarMaxRuns      = 16  // most sorted pieces that a slice is cut into
	laminarBufferSize   = 512 // elements in the merge buffer
	laminarSparseRatio  = 6   // length ratio from which a merge skips blocks
	laminarGallopDense  = 128 // steps from one run before a merge gallops
	laminarGallopSparse = 32  // the same for the short run of a sparse merge
)

// laminarSort sorts numbers. It looks for long monotone runs, tolerating
// outliers inside them, quicksorts what lies between the runs and merges
// the results in place. On unstructured input no run is found and the
// whole sort is a single call to quicksort.
func laminarSort[E cmp.Ordered](x []E) {
	n := len(x)
	if n > laminarSmallMax {
		laminarRuns(x)
		return
	}
	if n < 5 {
		laminarNetwork(x, x)
		return
	}
	// Sorting networks do not notice sorted input: look first.
	if j, desc := laminarStrict(x); j == n {
		if desc {
			Reverse(x)
		}
		return
	}
	if n <= laminarLeafMax {
		laminarLeaf(x)
	} else {
		laminarQuickSort(x)
	}
}

// The states of a run on the merge stack of laminarRuns.
const (
	laminarUnsorted = iota
	laminarSorted   // by quicksort or by a merge
	laminarPristine // as the scanner found it: no work has gone into it
)

// laminarRuns sorts x, which is longer than a leaf. It cuts x into sorted
// and unsorted pieces from left to right and joins them in the order of
// Powersort (Munro and Wild, 2018), which keeps the merges balanced:
// a boundary between two runs has a power, the number of leading bits
// shared by the midpoints of the runs as fractions of len(x), and the
// boundaries with the highest powers are merged first.
func laminarRuns[E cmp.Ordered](x []E) {
	n := len(x)
	s := laminarScanner{
		// At most laminarMaxRuns sorted pieces bound the number of merge
		// levels, each of which can take O(n) moves per level of
		// recursion in laminarMergeInPlace.
		minRun: max(32, n/laminarMaxRuns),
		// About n^(2/3): unstructured input costs O(n^(1/3)) probes.
		maxStride: max(32, 1<<(2*bits.Len(uint(n))/3)),
		stride:    8,
	}
	// The runs on the stack are adjacent, so each ends where the next
	// one starts. Powers on the stack increase strictly and are at most
	// 64. Entry 0 is an empty run that is never merged.
	var start [66]int
	var state, power [66]uint8
	sp := 0
	prev, prevState := 0, uint8(laminarSorted)
	for i := 0; ; {
		next, nextState, want := 0, uint8(laminarUnsorted), 0
		if i < n {
			var sorted bool
			next, sorted = laminarNext(x, i, &s)
			if sorted {
				nextState = laminarPristine
			}
			// Twice the midpoints of x[prev:i] and x[i:i+next].
			want = laminarPower(uint64(prev+i), uint64(2*i+next), uint64(n))
		}
		for sp > 1 && int(power[sp-1]) >= want {
			sp--
			prevState = laminarJoin(x[start[sp]:i], prev-start[sp], state[sp], prevState)
			prev = start[sp]
		}
		start[sp], state[sp], power[sp] = prev, prevState, uint8(want)
		if i == n {
			break
		}
		sp++
		prev, prevState = i, nextState
		i += next
	}
	if prevState == laminarUnsorted {
		laminarQuickSort(x)
	}
}

// laminarPower returns the power of the boundary between two adjacent
// runs of a slice of length n, given twice their midpoints a < b < 2n:
// the position of the first bit in which the binary fractions a/2n and
// b/2n differ. Develop both fractions one bit at a time.
func laminarPower(a, b, n uint64) int {
	power := 1
	for {
		if a >= n {
			// Both bits are 1.
			a -= n
			b -= n
		} else if b >= n {
			return power
		}
		a <<= 1
		b <<= 1
		power++
	}
}

// laminarJoin joins the adjacent runs x[:mid] and x[mid:] and returns the
// state of the result. Unsorted runs are only concatenated: they are
// sorted when they meet a sorted run, or at the end.
func laminarJoin[E cmp.Ordered](x []E, mid int, left, right uint8) uint8 {
	if left == laminarUnsorted || right == laminarUnsorted {
		if left == right {
			return laminarUnsorted
		}
		run, state := mid, left
		if left == laminarUnsorted {
			run, state = len(x)-mid, right
		}
		// Merging costs about as much as three levels of quicksort.
		// A pristine run too short to repay that melts into its
		// unsorted neighbor.
		if state == laminarPristine && uint64(run)*uint64(bits.Len(uint(len(x)))) < 3*uint64(len(x)) {
			return laminarUnsorted
		}
		if left == laminarUnsorted {
			laminarQuickSort(x[:mid])
		} else {
			laminarQuickSort(x[mid:])
		}
	}
	laminarMerge(x, mid)
	return laminarSorted
}

// laminarScanner cuts a slice into sorted and unsorted pieces.
type laminarScanner struct {
	minRun    int // shortest sorted piece
	maxStride int // largest stride
	stride    int // distance from a failed probe to the next one
	run, tail int // a sorted piece and its outliers, found but not yet returned
}

// laminarNext returns the length of the piece that starts at x[i]
// and reports whether the piece is sorted.
func laminarNext[E cmp.Ordered](x []E, i int, s *laminarScanner) (int, bool) {
	if s.run != 0 {
		n := s.run
		s.run = 0
		return n, true
	}
	if s.tail != 0 {
		n := s.tail
		s.tail = 0
		return n, false
	}
	rest := len(x) - i
	skip := 0
	for rest-skip >= s.minRun {
		p := x[i+skip:]
		w, end, desc := laminarProbe(p)
		if w >= s.minRun {
			if desc {
				Reverse(p[:w])
			}
			s.stride = 8
			s.tail = end - w
			if skip != 0 {
				s.run = w
				return skip, false
			}
			return w, true
		}
		// Probe again at an exponentially growing distance. A failed
		// probe permutes p[:end], which is harmless in an unsorted piece.
		skip += max(s.stride, end)
		s.stride = min(2*s.stride, s.maxStride)
		if s.maxStride <= skip && skip < rest {
			return skip, false
		}
	}
	return rest, false
}

// laminarProbe looks for a run at the start of x, which has at least 32
// elements. It moves the elements of the run to x[:w], in their original
// order, and the outliers that it skipped to x[w:end]. A run that is
// descending, as desc reports, is not yet reversed.
func laminarProbe[E cmp.Ordered](x []E) (w, end int, desc bool) {
	j, desc := laminarStrict(x)
	if j == len(x) || j < 8 {
		return j, j, desc
	}
	w, end = laminarChain(x, j, desc)
	return w, end, desc
}

// laminarStrict returns the length of the longest run without outliers
// at the start of x, which has at least five elements, and reports
// whether the run is descending. The length is 0 if no run starts there.
func laminarStrict[E cmp.Ordered](x []E) (j int, desc bool) {
	// A run begins with five elements that never rise or never fall.
	// Unstructured input passes this test once in 60 times, so the
	// branch that rejects it is predictable. One that stopped at the
	// first descent would not be.
	down, up := 0, 0
	for i := range 4 {
		if x[i+1] < x[i] {
			down++
		}
		if x[i] < x[i+1] {
			up++
		}
	}
	if down != 0 && up != 0 {
		return 0, false
	}
	j = 5
	desc = down != 0
	if !desc {
		j = laminarExtend(x, j, false)
		// A drop after a constant prefix starts a descending run.
		if j < len(x) && !(x[0] < x[j-1]) {
			desc = true
			j++
		}
	}
	if desc {
		j = laminarExtend(x, j, true)
	}
	return j, desc
}

// laminarExtend returns the end of the longest nondecreasing run, or
// nonincreasing run if desc is set, that starts with x[:j], for j > 0.
// Check eight pairs at a time to reduce loop overhead.
func laminarExtend[E cmp.Ordered](x []E, j int, desc bool) int {
	if desc {
		for j+8 <= len(x) {
			s := x[j-1 : j+8 : j+8]
			if s[0] < s[1] || s[1] < s[2] || s[2] < s[3] || s[3] < s[4] ||
				s[4] < s[5] || s[5] < s[6] || s[6] < s[7] || s[7] < s[8] {
				break
			}
			j += 8
		}
		// Let a last block of eight pairs overlap the ones before it.
		if n := len(x); j < n && j+8 > n && n > 8 {
			s := x[n-9 : n : n]
			if !(s[0] < s[1] || s[1] < s[2] || s[2] < s[3] || s[3] < s[4] ||
				s[4] < s[5] || s[5] < s[6] || s[6] < s[7] || s[7] < s[8]) {
				return n
			}
		}
		for j < len(x) && !(x[j-1] < x[j]) {
			j++
		}
		return j
	}
	for j+8 <= len(x) {
		s := x[j-1 : j+8 : j+8]
		if s[1] < s[0] || s[2] < s[1] || s[3] < s[2] || s[4] < s[3] ||
			s[5] < s[4] || s[6] < s[5] || s[7] < s[6] || s[8] < s[7] {
			break
		}
		j += 8
	}
	if n := len(x); j < n && j+8 > n && n > 8 {
		s := x[n-9 : n : n]
		if !(s[1] < s[0] || s[2] < s[1] || s[3] < s[2] || s[4] < s[3] ||
			s[5] < s[4] || s[6] < s[5] || s[7] < s[6] || s[8] < s[7]) {
			return n
		}
	}
	for j < len(x) && !(x[j] < x[j-1]) {
		j++
	}
	return j
}

// laminarFollows reports whether v can follow prev in a run.
func laminarFollows[E cmp.Ordered](v, prev E, desc bool) bool {
	if desc {
		return v <= prev
	}
	return v >= prev
}

// laminarChain extends the run x[:j], for j >= 8, past elements that do
// not fit in it. It returns w and end: the run, still in its original
// order, is then x[:w] and the outliers that it skipped are x[w:end].
//
// The chain is x[:w], the outliers so far are x[w:k], and x[k:] is
// unread. An element that follows the end of the chain is appended to it.
// One that does not, but follows the element before the end, replaces the
// end, which was the outlier: a single stray value cannot stop the chain.
// Any other element is rejected. A stray value that the chain accepted
// can also drag a few of its successors in with it, after which the
// input keeps being rejected. From the second rejection in a row
// on, each rejection therefore pops one element off the chain. The scan
// stops when the outliers outnumber half the chain, or after 32 steps
// that neither made the chain longer than it has ever been nor raised
// its end. The trailing rejections are then left unread, and the pops
// that they caused are undone.
func laminarChain[E cmp.Ordered](x []E, j int, desc bool) (w, end int) {
	w, k := j, j
	top := j           // longest chain so far
	rejects := 0       // rejections in a row
	idle := 0          // steps without progress
	seen, mark := j, j // k and w after the last step that did not accept
	tail, prev := x[w-1], x[w-2]
	for k < len(x) {
		v := x[k]
		if laminarFollows(v, tail, desc) {
			if k-w >= 4 && k+4 <= len(x) {
				// Accept four elements at once by exchanging
				// them with the first four outliers.
				in, out := x[k:k+4:k+4], x[w:w+4:w+4]
				v1, v2, v3 := in[1], in[2], in[3]
				if laminarFollows(v1, v, desc) && laminarFollows(v2, v1, desc) && laminarFollows(v3, v2, desc) {
					in[0], in[1], in[2], in[3] = out[0], out[1], out[2], out[3]
					out[0], out[1], out[2], out[3] = v, v1, v2, v3
					w += 4
					k += 4
					prev, tail = v2, v3
					continue
				}
			}
			x[k] = x[w]
			x[w] = v
			w++
			k++
			prev, tail = tail, v
			continue
		}
		if k != seen {
			// Elements were accepted since the last step that did
			// not accept. It is progress if they made the chain
			// longer than ever or moved its end.
			rejects = 0
			if w > top {
				top = w
				idle = 0
			} else if tail != x[mark-1] {
				idle = 0
			}
		}
		evict := laminarFollows(v, prev, desc)
		if !evict && rejects != 0 {
			// The stop test below keeps the chain longer than
			// twice the number of pops, so w-2 >= 0.
			w--
			tail = prev
			prev = x[w-2]
			evict = laminarFollows(v, prev, desc)
		}
		if evict {
			x[w-1], x[k] = v, tail
			tail = v
			rejects = 0
		} else {
			rejects++
		}
		k++
		idle++
		seen, mark = k, w
		if k-w > w/2 || idle == 32 {
			undo := max(rejects-1, 0)
			return min(w+undo, k-rejects), k - rejects
		}
	}
	return w, len(x)
}

func laminarQuickSort[E cmp.Ordered](x []E) {
	rng := xorshift(uint64(len(x))*0x9e3779b97f4a7c15 | 1)
	laminarQuick(x, 0, len(x), bits.Len(uint(len(x))), &rng)
}

// laminarQuick sorts x[a:b]. Like pdqsort, it charges a bad split against
// a logarithmic budget. All other splits shrink both children by at least
// an eighth (rounded down). Recurse only on the smaller child.
func laminarQuick[E cmp.Ordered](x []E, a, b, limit int, rng *xorshift) {
	for b-a > laminarLeafMax {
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
	laminarLeaf(x[a:b])
}

// laminarPivot takes the median of three samples, recursively. Each
// eightfold increase in length triples the sample size. Sampling with
// replacement avoids shuffling the input.
func laminarPivot[E cmp.Ordered](x []E, rng *xorshift, height int) int {
	var a, b, c int
	if height > 1 {
		a = laminarPivot(x, rng, height-1)
		b = laminarPivot(x, rng, height-1)
		c = laminarPivot(x, rng, height-1)
	} else if n := uint64(len(x)); n < 1<<16 {
		// Three 21-bit fractions of one random word are enough.
		const mask = 1<<21 - 1
		r := rng.Next()
		a = int((r >> 43) * n >> 21)
		b = int((r >> 22 & mask) * n >> 21)
		c = int((r >> 1 & mask) * n >> 21)
	} else {
		i, _ := bits.Mul64(rng.Next(), n)
		j, _ := bits.Mul64(rng.Next(), n)
		k, _ := bits.Mul64(rng.Next(), n)
		a, b, c = int(i), int(j), int(k)
	}
	// Samples drawn twice need no comparison.
	if a == b || a == c {
		return a
	}
	if b == c {
		return b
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

// laminarMerge merges the sorted runs x[:mid] and x[mid:], neither of
// which is empty.
func laminarMerge[E cmp.Ordered](x []E, mid int) {
	if !(x[mid] < x[mid-1]) {
		return
	}
	// Leave out the elements that are in their final position.
	lo, hi := 0, mid
	for lo < hi {
		m := int(uint(lo+hi) >> 1)
		if !(x[mid] < x[m]) {
			lo = m + 1
		} else {
			hi = m
		}
	}
	a := lo
	lo, hi = mid, len(x)
	for lo < hi {
		m := int(uint(lo+hi) >> 1)
		if x[m] < x[mid-1] {
			lo = m + 1
		} else {
			hi = m
		}
	}
	laminarMergeBuffered(x[a:lo], mid-a)
}

// laminarMergeBuffered provides the merge buffer. Keep the array out of
// the frames of quicksort and of the recursive merge.
//
//go:noinline
func laminarMergeBuffered[E cmp.Ordered](x []E, mid int) {
	var buf [laminarBufferSize]E
	if x[len(x)-1] < x[0] {
		laminarExchange(x, mid, buf[:])
		return
	}
	laminarMergeInPlace(x, mid, buf[:])
}

// laminarExchange exchanges the blocks x[:mid] and x[mid:]. If neither
// fits in buf, swap the shorter block with the far end of the longer one,
// which puts it in its final position, and go on with the rest (Gries and
// Mills). Swapping through buf keeps all the work in copy.
func laminarExchange[E any](x []E, mid int, buf []E) {
	for {
		n := len(x) - mid
		switch {
		case mid <= n && mid <= len(buf):
			copy(buf, x[:mid])
			copy(x, x[mid:])
			copy(x[n:], buf[:mid])
			return
		case n <= len(buf):
			copy(buf, x[mid:])
			copy(x[n:], x[:mid])
			copy(x, buf[:n])
			return
		}
		short := min(mid, n)
		laminarSwap(x[:short], x[len(x)-short:], buf)
		if mid <= n {
			x = x[:n]
		} else {
			x, mid = x[n:], mid-n
		}
	}
}

// laminarSwap swaps the contents of a and b, which have the same length.
func laminarSwap[E any](a, b, buf []E) {
	for len(a) > 0 {
		n := copy(buf, a)
		copy(a, b[:n])
		copy(b, buf[:n])
		a, b = a[n:], b[n:]
	}
}

// laminarMergeInPlace merges x[:mid] and x[mid:] with a buffer that may
// be shorter than both. If it is, find how many of the first len(x)/2
// outputs come from the left run, as in symMergeOrdered. Exchange the
// middle two blocks to put two half-size merge problems side by side.
func laminarMergeInPlace[E cmp.Ordered](x []E, mid int, buf []E) {
	for mid != 0 && mid != len(x) && x[mid] < x[mid-1] {
		n := len(x)
		if min(mid, n-mid) <= len(buf) {
			laminarMergeShort(x, mid, buf)
			return
		}
		h := n / 2
		lo, hi := max(0, h-(n-mid)), min(h, mid)
		for lo < hi {
			i := int(uint(lo+hi) >> 1)
			if !(x[mid+h-i-1] < x[i]) {
				lo = i + 1
			} else {
				hi = i
			}
		}
		laminarExchange(x[lo:mid+h-lo], mid-lo, buf)
		laminarMergeInPlace(x[:h], lo, buf)
		x, mid = x[h:], mid-lo
	}
}

// laminarMergeShort merges x[:mid] and x[mid:], the shorter of which
// fits in buf. A short merge goes from both ends at once. Longer ones
// skip through the long run in blocks if it is much the longer, and
// otherwise run as four interleaved chains.
func laminarMergeShort[E cmp.Ordered](x []E, mid int, buf []E) {
	n := len(x)
	switch {
	case n <= len(buf):
		copy(buf, x)
		laminarMergeEnds(x, buf[:n], mid)
	case mid <= n-mid:
		left := buf[:mid]
		copy(left, x)
		if mid <= (n-mid)/laminarSparseRatio {
			laminarSparseLeft(x, left)
		} else {
			laminarMergeLeft(x, left)
		}
	default:
		right := buf[:n-mid]
		copy(right, x[mid:])
		if n-mid <= mid/laminarSparseRatio {
			laminarSparseRight(x, right)
		} else {
			laminarMergeRight(x, right)
		}
	}
}

// laminarGallop returns the first index in the sorted v[b:e] of an
// element that is not less than z or, if past is set, that is greater
// than z. It takes O(log d) comparisons to move d elements from b.
func laminarGallop[E cmp.Ordered](v []E, b, e int, z E, past bool) int {
	step := 1
	for e-b >= step && (v[b+step-1] < z || past && v[b+step-1] == z) {
		b += step
		step *= 2
	}
	e = b + min(step-1, e-b)
	for b < e {
		m := int(uint(b+e) >> 1)
		if v[m] < z || past && v[m] == z {
			b = m + 1
		} else {
			e = m
		}
	}
	return b
}

// laminarGallopBack returns the start of the longest suffix of the
// sorted v[b:e] whose elements are all greater than z or, if with is
// set, not less than z.
func laminarGallopBack[E cmp.Ordered](v []E, b, e int, z E, with bool) int {
	step := 1
	for e-b >= step && (z < v[e-step] || with && z == v[e-step]) {
		e -= step
		step *= 2
	}
	b = e - min(step-1, e-b)
	for b < e {
		m := int(uint(b+e) >> 1)
		if z < v[m] || with && z == v[m] {
			e = m
		} else {
			b = m + 1
		}
	}
	return b
}

// laminarCuts cuts the merge of the sorted left and right into four
// regions of equal length. Region p takes left[l[p]:l[p+1]] and
// right[r[p]:r[p+1]]. Ties go to left.
func laminarCuts[E cmp.Ordered](left, right []E) (l, r [5]int) {
	l[4], r[4] = len(left), len(right)
	for p := 1; p < 4; p++ {
		h := (len(left) + len(right)) / 4 * p
		lo, hi := max(h-len(right), l[p-1]), min(h-r[p-1], len(left))
		for lo < hi {
			i := int(uint(lo+hi) >> 1)
			if !(right[h-i-1] < left[i]) {
				lo = i + 1
			} else {
				hi = i
			}
		}
		l[p], r[p] = lo, h-lo
	}
	return l, r
}

// laminarMergeLeft merges left with a[len(left):] into a. The first
// len(left) elements of a are free: left is a copy of them.
//
// A single merge loop is a chain of dependent steps, each waiting for the
// comparison of the one before. Four regions merged in step with each
// other are four independent chains. To keep a chain from overwriting its
// own input, move the right part of each region to the end of the region:
// the free space ahead of the read position is then as long as what
// remains of the left part.
func laminarMergeLeft[E cmp.Ordered](a, left []E) {
	cl, cr := laminarCuts(left, a[len(left):])
	var l, le, r, re, streak [4]int
	for p := range 4 {
		n := cr[p+1] - cr[p]
		to := cl[p+1] + cr[p]
		copy(a[to:to+n], a[len(left)+cr[p]:])
		l[p], le[p], r[p], re[p] = cl[p], cl[p+1], to, to+n
	}
	for {
		steps := laminarGallopDense
		for p := range 4 {
			steps = min(steps, le[p]-l[p], re[p]-r[p])
		}
		if steps < 8 {
			break
		}
		l0, l1, l2, l3 := l[0], l[1], l[2], l[3]
		r0, r1, r2, r3 := r[0], r[1], r[2], r[3]
		o0, o1, o2, o3 := l0+r0-le[0], l1+r1-le[1], l2+r2-le[2], l3+r3-le[3]
		for range steps {
			x, y := left[l0], a[r0]
			inc := 0
			if y < x {
				inc = 1
			}
			a[o0] = laminarSelect(x, y, inc)
			o0++
			l0 += 1 - inc
			r0 += inc

			x, y = left[l1], a[r1]
			inc = 0
			if y < x {
				inc = 1
			}
			a[o1] = laminarSelect(x, y, inc)
			o1++
			l1 += 1 - inc
			r1 += inc

			x, y = left[l2], a[r2]
			inc = 0
			if y < x {
				inc = 1
			}
			a[o2] = laminarSelect(x, y, inc)
			o2++
			l2 += 1 - inc
			r2 += inc

			x, y = left[l3], a[r3]
			inc = 0
			if y < x {
				inc = 1
			}
			a[o3] = laminarSelect(x, y, inc)
			o3++
			l3 += 1 - inc
			r3 += inc
		}
		taken := [4]int{l0 - l[0], l1 - l[1], l2 - l[2], l3 - l[3]}
		l, r = [4]int{l0, l1, l2, l3}, [4]int{r0, r1, r2, r3}
		for p, n := range taken {
			// A chain that keeps taking from one side gallops.
			if n != 0 && n != steps {
				streak[p] = 0
			} else if streak[p] += steps; streak[p] >= laminarGallopDense {
				streak[p] = 0
				l[p], r[p] = laminarGallopLeft(a, left, l[p], le[p], r[p], re[p], n != 0)
			}
		}
	}
	for p := range 4 {
		laminarChainLeft(a, left, l[p], le[p], r[p], re[p])
	}
}

// laminarChainLeft merges left[l:le] with a[r:re] into a[r-(le-l):re],
// galloping whenever one side wins laminarGallopDense steps in a row.
func laminarChainLeft[E cmp.Ordered](a, left []E, l, le, r, re int) {
	streak := 0
	for l < le && r < re {
		steps := min(le-l, re-r, laminarGallopDense)
		out := l + r - le
		l0, r0 := l, r
		for range steps {
			x, y := left[l], a[r]
			inc := 0
			if y < x {
				inc = 1
			}
			a[out] = laminarSelect(x, y, inc)
			out++
			l += 1 - inc
			r += inc
		}
		if l != l0 && r != r0 {
			streak = 0
		} else if streak += steps; streak >= laminarGallopDense {
			streak = 0
			l, r = laminarGallopLeft(a, left, l, le, r, re, l != l0)
		}
	}
	copy(a[l+r-le:], left[l:le])
}

// laminarGallopLeft copies, for the merge of laminarChainLeft, all that
// left can output before the head of the other run if fromLeft is set,
// or else all that a[r:re] can output before the head of left. It
// returns the new values of l and r.
func laminarGallopLeft[E cmp.Ordered](a, left []E, l, le, r, re int, fromLeft bool) (int, int) {
	if l == le || r == re {
		return l, r
	}
	out := l + r - le
	if fromLeft {
		q := laminarGallop(left, l, le, a[r], true)
		copy(a[out:], left[l:q])
		return q, r
	}
	q := laminarGallop(a, r, re, left[l], false)
	copy(a[out:], a[r:q])
	return l, q
}

// laminarMergeRight merges a[:len(a)-len(right)] with right into a.
// The last len(right) elements of a are free: right is a copy of them.
// It mirrors laminarMergeLeft, filling a from the back.
func laminarMergeRight[E cmp.Ordered](a, right []E) {
	nl := len(a) - len(right)
	cl, cr := laminarCuts(a[:nl], right)
	var lb, l, rb, r, streak [4]int
	for p := 3; p >= 0; p-- {
		n := cl[p+1] - cl[p]
		to := cl[p] + cr[p]
		copy(a[to:to+n], a[cl[p]:])
		lb[p], l[p], rb[p], r[p] = to, to+n, cr[p], cr[p+1]
	}
	for {
		steps := laminarGallopDense
		for p := range 4 {
			steps = min(steps, l[p]-lb[p], r[p]-rb[p])
		}
		if steps < 8 {
			break
		}
		l0, l1, l2, l3 := l[0], l[1], l[2], l[3]
		r0, r1, r2, r3 := r[0], r[1], r[2], r[3]
		o0, o1, o2, o3 := l0+r0-rb[0], l1+r1-rb[1], l2+r2-rb[2], l3+r3-rb[3]
		for range steps {
			x, y := a[l0-1], right[r0-1]
			inc := 0
			if y < x {
				inc = 1
			}
			o0--
			a[o0] = laminarSelect(y, x, inc)
			l0 -= inc
			r0 -= 1 - inc

			x, y = a[l1-1], right[r1-1]
			inc = 0
			if y < x {
				inc = 1
			}
			o1--
			a[o1] = laminarSelect(y, x, inc)
			l1 -= inc
			r1 -= 1 - inc

			x, y = a[l2-1], right[r2-1]
			inc = 0
			if y < x {
				inc = 1
			}
			o2--
			a[o2] = laminarSelect(y, x, inc)
			l2 -= inc
			r2 -= 1 - inc

			x, y = a[l3-1], right[r3-1]
			inc = 0
			if y < x {
				inc = 1
			}
			o3--
			a[o3] = laminarSelect(y, x, inc)
			l3 -= inc
			r3 -= 1 - inc
		}
		taken := [4]int{l[0] - l0, l[1] - l1, l[2] - l2, l[3] - l3}
		l, r = [4]int{l0, l1, l2, l3}, [4]int{r0, r1, r2, r3}
		for p, n := range taken {
			if n != 0 && n != steps {
				streak[p] = 0
			} else if streak[p] += steps; streak[p] >= laminarGallopDense {
				streak[p] = 0
				l[p], r[p] = laminarGallopRight(a, right, lb[p], l[p], rb[p], r[p], n != 0)
			}
		}
	}
	for p := range 4 {
		laminarChainRight(a, right, lb[p], l[p], rb[p], r[p])
	}
}

// laminarChainRight merges a[lb:l] with right[rb:r] into a[lb:l+r-rb]
// from the back.
func laminarChainRight[E cmp.Ordered](a, right []E, lb, l, rb, r int) {
	streak := 0
	for l > lb && r > rb {
		steps := min(l-lb, r-rb, laminarGallopDense)
		out := l + r - rb
		l0, r0 := l, r
		for range steps {
			x, y := a[l-1], right[r-1]
			inc := 0
			if y < x {
				inc = 1
			}
			out--
			a[out] = laminarSelect(y, x, inc)
			l -= inc
			r -= 1 - inc
		}
		if l != l0 && r != r0 {
			streak = 0
		} else if streak += steps; streak >= laminarGallopDense {
			streak = 0
			l, r = laminarGallopRight(a, right, lb, l, rb, r, l != l0)
		}
	}
	copy(a[l:], right[rb:r])
}

// laminarGallopRight mirrors laminarGallopLeft.
func laminarGallopRight[E cmp.Ordered](a, right []E, lb, l, rb, r int, fromLeft bool) (int, int) {
	if l == lb || r == rb {
		return l, r
	}
	out := l + r - rb
	if fromLeft {
		p := laminarGallopBack(a, lb, l, right[r-1], false)
		copy(a[out-(l-p):out], a[p:l])
		return p, r
	}
	p := laminarGallopBack(right, rb, r, a[l-1], true)
	copy(a[out-(r-p):out], right[p:r])
	return l, p
}

// laminarSparseLeft merges left with the much longer a[len(left):] into
// a. The first len(left) elements of a are free: left is a copy of them.
//
// Few elements of the long run are compared: it moves four elements at a
// time for as long as one comparison shows that a whole block precedes
// the next element of left, and after eight such blocks the rest of the
// way is found by galloping. While four elements of left are pending the
// free space is four wide, so a block never lands on unread input.
// Elements of left that follow each other gallop as well.
func laminarSparseLeft[E cmp.Ordered](a, left []E) {
	nl := len(left)
	right := a[nl:]
	l, r, streak := 0, 0, 0
	for nl-l > 3 && r < len(right) {
		x := left[l]
		r0 := r
		blocks := 0
		for len(right)-r >= 4 && right[r+3] < x {
			if blocks == 8 {
				q := laminarGallop(right, r, len(right), x, false)
				copy(a[l+r:], right[r:q])
				r = q
				break
			}
			src, dst := right[r:r+4:r+4], a[l+r:l+r+4:l+r+4]
			t0, t1, t2, t3 := src[0], src[1], src[2], src[3]
			dst[0], dst[1], dst[2], dst[3] = t0, t1, t2, t3
			r += 4
			blocks++
		}
		if len(right)-r >= 3 {
			// At most three more elements precede x. Move all
			// three and count: the surplus is overwritten.
			src, dst := right[r:r+3:r+3], a[l+r:l+r+3:l+r+3]
			t0, t1, t2 := src[0], src[1], src[2]
			dst[0], dst[1], dst[2] = t0, t1, t2
			n0, n1, n2 := 0, 0, 0
			if t0 < x {
				n0 = 1
			}
			if t1 < x {
				n1 = 1
			}
			if t2 < x {
				n2 = 1
			}
			r += n0 + n1 + n2
		} else {
			for r < len(right) && right[r] < x {
				a[l+r] = right[r]
				r++
			}
		}
		a[l+r] = x
		l++
		if r != r0 {
			streak = 0
		} else if streak++; streak >= laminarGallopSparse && r < len(right) {
			streak = 0
			q := laminarGallop(left, l, nl, right[r], true)
			copy(a[l+r:], left[l:q])
			l = q
		}
	}
	for l < nl && r < len(right) {
		x := left[l]
		q := laminarGallop(right, r, len(right), x, false)
		copy(a[l+r:], right[r:q])
		r = q
		a[l+r] = x
		l++
	}
	copy(a[l+r:], left[l:])
}

// laminarSparseRight merges the long a[:len(a)-len(right)] with right
// into a. The last len(right) elements of a are free: right is a copy of
// them. It mirrors laminarSparseLeft, filling a from the back.
func laminarSparseRight[E cmp.Ordered](a, right []E) {
	l, r, streak := len(a)-len(right), len(right), 0
	for r > 3 && l > 0 {
		x := right[r-1]
		l0 := l
		blocks := 0
		for l >= 4 && x < a[l-4] {
			if blocks == 8 {
				p := laminarGallopBack(a, 0, l, x, false)
				copy(a[p+r:], a[p:l])
				l = p
				break
			}
			src, dst := a[l-4:l:l], a[l-4+r:l+r:l+r]
			t0, t1, t2, t3 := src[0], src[1], src[2], src[3]
			dst[0], dst[1], dst[2], dst[3] = t0, t1, t2, t3
			l -= 4
			blocks++
		}
		if l >= 3 {
			src, dst := a[l-3:l:l], a[l-3+r:l+r:l+r]
			t0, t1, t2 := src[0], src[1], src[2]
			dst[0], dst[1], dst[2] = t0, t1, t2
			n0, n1, n2 := 0, 0, 0
			if x < t0 {
				n0 = 1
			}
			if x < t1 {
				n1 = 1
			}
			if x < t2 {
				n2 = 1
			}
			l -= n0 + n1 + n2
		} else {
			for l > 0 && x < a[l-1] {
				a[l-1+r] = a[l-1]
				l--
			}
		}
		r--
		a[l+r] = x
		if l != l0 {
			streak = 0
		} else if streak++; streak >= laminarGallopSparse && l > 0 {
			streak = 0
			p := laminarGallopBack(right, 0, r, a[l-1], true)
			copy(a[l+p:], right[p:r])
			r = p
		}
	}
	for r > 0 && l > 0 {
		x := right[r-1]
		p := laminarGallopBack(a, 0, l, x, false)
		copy(a[p+r:], a[p:l])
		l = p
		r--
		a[l+r] = x
	}
	copy(a[l:], right[:r])
}

// laminarLeaf sorts at most laminarLeafMax elements.
func laminarLeaf[E cmp.Ordered](x []E) {
	if len(x) <= 8 {
		laminarNetwork(x, x)
	} else {
		laminarSmall(x)
	}
}

// laminarSmall sorts 9 to 32 elements using networks of up to 8
// elements and at most two levels of merging.
//
//go:noinline
func laminarSmall[E cmp.Ordered](x []E) {
	var buf [32]E
	h := len(x) / 2
	laminarSort16(x[:h], buf[:h])
	laminarSort16(x[h:], buf[h:len(x)])
	laminarMergeEnds(x, buf[:len(x)], h)
}

// laminarSort16 sorts 1 to 16 elements from src into dst.
// When len(src) > 8, dst must not alias src.
func laminarSort16[E cmp.Ordered](src, dst []E) {
	if len(src) <= 8 {
		laminarNetwork(src, dst)
		return
	}
	h := len(src) / 2
	laminarNetwork(src[:h], src[:h])
	laminarNetwork(src[h:], src[h:])
	laminarMergeEnds(dst, src, h)
}

// laminarMergeEnds merges src[:h] and src[h:] into dst from both ends
// independently. Each end can take min(h, len(src)-h) steps without
// running off either input. Break ties in opposite directions so the
// cursors meet exactly. Copy the selected element: min alone could pick
// the wrong signed zero.
func laminarMergeEnds[E cmp.Ordered](dst, src []E, h int) {
	i, j := 0, h
	p, q := h, len(src)
	for k := range min(h, len(src)-h) {
		x, y := src[i], src[j]
		inc := 0
		if y < x {
			inc = 1
		}
		dst[k] = laminarSelect(x, y, inc)
		i += 1 - inc
		j += inc

		x, y = src[p-1], src[q-1]
		inc = 0
		if y < x {
			inc = 1
		}
		dst[len(dst)-1-k] = laminarSelect(y, x, inc)
		p -= inc
		q -= 1 - inc
	}
	for k := i + j - h; i < p && j < q; k++ {
		if src[j] < src[i] {
			dst[k] = src[j]
			j++
		} else {
			dst[k] = src[i]
			i++
		}
	}
	if i < p {
		copy(dst[i+q-h:], src[i:p])
	} else if j < q {
		copy(dst[p+j-h:], src[j:q])
	}
}

// laminarSelect returns b if pick is 1 and a if pick is 0. The choice
// in a merge is unpredictable, so it must not compile to a branch.
// Written like this it is a conditional move, and for floating-point
// elements a conditional select or a minimum on the architectures
// that have one.
func laminarSelect[E cmp.Ordered](a, b E, pick int) E {
	if pick != 0 {
		a = b
	}
	return a
}

// laminarPair orders two non-NaN values. Use min and max only on
// architectures where the compiler lowers float min/max to instructions;
// elsewhere a conditional swap avoids runtime calls (and compiles to
// MINSD/MAXSD for float64 on amd64).
func laminarPair[E cmp.Ordered](a, b E) (E, E) {
	if goarch.IsArm64|goarch.IsLoong64|goarch.IsRiscv64|goarch.IsWasm != 0 {
		return min(a, b), max(a, b)
	}
	if b < a {
		a, b = b, a
	}
	return a, b
}

// laminarNetwork sorts up to 8 elements from src into dst, which may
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
	}
}
