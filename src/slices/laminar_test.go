// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package slices_test

import (
	"cmp"
	"fmt"
	"math"
	"math/rand"
	. "slices"
	"testing"
)

// A comparison network that sorts every binary input sorts every input.
func TestSortNetworks(t *testing.T) {
	var x [16]int
	for n := 0; n <= len(x); n++ {
		for mask := 0; mask < 1<<n; mask++ {
			ones := 0
			for i := range x[:n] {
				x[i] = mask >> i & 1
				ones += x[i]
			}
			Sort(x[:n:n])
			for i, v := range x[:n] {
				if (i >= n-ones && v != 1) || (i < n-ones && v != 0) {
					t.Fatalf("n=%d mask=%b: got %v", n, mask, x[:n])
				}
			}
		}
	}
}

func checkSort[E cmp.Ordered](t *testing.T, x []E) {
	t.Helper()
	want := Clone(x)
	SortFunc(want, cmp.Compare[E])
	Sort(x)
	for i, v := range x {
		if v != want[i] {
			t.Fatalf("Sort(%T) len=%d at %d: got %v, want %v", x, len(x), i, v, want[i])
		}
	}
}

func sortTestSizes() []int {
	sizes := make([]int, 131)
	for i := range sizes {
		sizes[i] = i
	}
	return append(sizes, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025, 4097, 32768)
}

func TestSortPatterns(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for _, n := range sortTestSizes() {
		x := make([]int, n)
		for _, fill := range []func(int) int{
			func(i int) int { return 1 },
			func(i int) int { return i },
			func(i int) int { return n - i },
			func(i int) int { return (i + n/3) % n },
			func(i int) int { return min(i, n-1-i) },
			func(i int) int { return i % max(1, n/8) },
			func(i int) int { return -i % max(1, n/8) },
			func(i int) int { return i % 8 },
			func(i int) int { return r.Intn(16) },
			func(i int) int { return r.Int() - r.Int() },
			func(i int) int { return i ^ 0x2cc },
			func(i int) int { return max(i, n/2) },
		} {
			for i := range x {
				x[i] = fill(i)
			}
			checkSort(t, x)
		}
		// Perturb a sorted slice, first sparsely and then at the end.
		for i := range x {
			x[i] = i
		}
		for range n / 100 {
			i, j := r.Intn(n), r.Intn(n)
			x[i], x[j] = x[j], x[i]
		}
		checkSort(t, Clone(x))
		Reverse(x)
		checkSort(t, x)
		for i := n - n/20; i < n; i++ {
			x[i] = r.Intn(n)
		}
		checkSort(t, x)
	}

	// Musser's median-of-three killer permutation. With n=20 the
	// first half is 1,11,3,13,...,9,19 and the second is 2,4,...,20.
	for n := 4; n <= 1<<16; n *= 2 {
		x := make([]int, n)
		for i := 0; i < n/2; i += 2 {
			x[i], x[i+1] = i+1, n/2+i+1
		}
		for i := range n / 2 {
			x[n/2+i] = 2*i + 2
		}
		checkSort(t, x)
	}
}

func checkSortAllocs[E cmp.Ordered](t *testing.T, x []E) {
	t.Helper()
	work := make([]E, len(x))
	if got := testing.AllocsPerRun(10, func() {
		copy(work, x)
		Sort(work)
	}); got != 0 {
		t.Errorf("Sort(%T) len=%d allocated %v times, want 0", x, len(x), got)
	}
}

func checkSortNumbers[E interface {
	~int | ~int8 | ~int16 | ~int32 | ~int64 |
		~uint | ~uint8 | ~uint16 | ~uint32 | ~uint64 | ~uintptr
}](t *testing.T) {
	t.Helper()
	x := make([]E, 2049)
	for i := range x {
		x[i] = E(uint64(i) * 0x9e3779b97f4a7c15)
	}
	x[1] = ^E(0)
	checkSortAllocs(t, x)
	checkSort(t, x)
}

func TestSortTypes(t *testing.T) {
	type myInt int
	type myString string
	type names []myString
	checkSortNumbers[int](t)
	checkSortNumbers[int8](t)
	checkSortNumbers[int16](t)
	checkSortNumbers[int32](t)
	checkSortNumbers[int64](t)
	checkSortNumbers[uint](t)
	checkSortNumbers[uint8](t)
	checkSortNumbers[uint16](t)
	checkSortNumbers[uint32](t)
	checkSortNumbers[uint64](t)
	checkSortNumbers[uintptr](t)
	checkSortNumbers[myInt](t)

	// A defined slice of built-in elements can share a shape with []int.
	type ints []int
	data := ints{3, 1, 2}
	Sort(data)
	if !Equal(data, ints{1, 2, 3}) {
		t.Fatalf("Sort of defined slice returned %v", data)
	}

	var nilSlice names
	Sort(nilSlice)
	x := make(names, 1025)
	y := make([]string, len(x))
	for i := range x {
		y[i] = string(rune(i ^ 0x2cc))
		x[i] = myString(y[i])
	}
	checkSortAllocs(t, x)
	checkSortAllocs(t, y)
	Sort(x)
	checkSort(t, y)
	for i := range x {
		if string(x[i]) != y[i] {
			t.Fatalf("defined string mismatch at %d", i)
		}
	}

	for _, n := range []int{0, 1, 10, 16, 17, 32, 33, 256, 4097} {
		x := make([]int, n)
		for i := range x {
			x[i] = i % max(1, n/2)
		}
		checkSortAllocs(t, x)
	}
}

// Ordering alone would miss a duplicated signed zero or a lost NaN payload.
func checkSortFloat[F ~float32 | ~float64](t *testing.T, x []F, bits func(F) uint64) {
	t.Helper()
	counts := make(map[uint64]int)
	negativeZeros := 0
	for _, v := range x {
		counts[bits(v)]++
		if v == 0 && math.Signbit(float64(v)) {
			negativeZeros++
		}
	}
	Sort(x)
	if !IsSorted(x) {
		t.Fatalf("Sort(%T) len=%d: out of order", x, len(x))
	}
	for i, v := range x {
		k := bits(v)
		if counts[k] == 0 {
			t.Fatalf("Sort(%T) len=%d: unexpected bits %#x at %d", x, len(x), k, i)
		}
		counts[k]--
		if v == 0 && math.Signbit(float64(v)) {
			negativeZeros--
		}
	}
	if negativeZeros != 0 {
		t.Fatalf("Sort(%T) len=%d: changed the number of negative zeros", x, len(x))
	}
}

func TestSortFloatBits(t *testing.T) {
	type myFloat float64
	type myFloat32 float32
	values := []float64{
		0, math.Copysign(0, -1), math.Inf(1), math.Inf(-1), math.SmallestNonzeroFloat64, math.SmallestNonzeroFloat32,
		-1, 1, math.NaN(), math.Float64frombits(0xfff8000000000002),
	}
	r := rand.New(rand.NewSource(2))
	for _, n := range sortTestSizes() {
		x, y := make([]float64, n), make([]float32, n)
		a, b := make([]myFloat, n), make([]myFloat32, n)
		for i := range x {
			x[i] = values[r.Intn(len(values))]
			y[i] = float32(x[i])
			a[i], b[i] = myFloat(x[i]), myFloat32(y[i])
		}
		if n == 4097 {
			checkSortAllocs(t, x)
			checkSortAllocs(t, y)
			checkSortAllocs(t, a)
			checkSortAllocs(t, b)
		}
		checkSortFloat(t, x, math.Float64bits)
		checkSortFloat(t, y, func(v float32) uint64 { return uint64(math.Float32bits(v)) })
		checkSortFloat(t, a, func(v myFloat) uint64 { return math.Float64bits(float64(v)) })
		checkSortFloat(t, b, func(v myFloat32) uint64 { return uint64(math.Float32bits(float32(v))) })
		for i := range x {
			x[i] = math.Float64frombits(0x7ff8000000000000 + uint64(i))
			y[i] = math.Float32frombits(0x7fc00000 + uint32(i))
		}
		checkSortFloat(t, x, math.Float64bits)
		checkSortFloat(t, y, func(v float32) uint64 { return uint64(math.Float32bits(v)) })
	}
	// Distinct same-sign float32 NaN payloads interleaved with finite values.
	nan1 := math.Float32frombits(0x7fc00001)
	nan2 := math.Float32frombits(0x7fc00002)
	f32Mixed := []float32{3, nan1, -1, nan2, 0, math.Float32frombits(0x80000000), nan1, 2, nan2, -2}
	checkSortFloat(t, f32Mixed, func(v float32) uint64 { return uint64(math.Float32bits(v)) })
}

func TestSortSignedZero(t *testing.T) {
	neg := math.Copysign(0, -1)
	checkSortFloat(t, []float64{0, neg}, math.Float64bits)
	checkSortFloat(t, []float64{neg, 0}, math.Float64bits)
	neg32 := float32(neg)
	checkSortFloat(t, []float32{0, neg32}, func(v float32) uint64 { return uint64(math.Float32bits(v)) })
	checkSortFloat(t, []float32{neg32, 0}, func(v float32) uint64 { return uint64(math.Float32bits(v)) })
	// Force ties across the boundary between two runs, including
	// runs large enough for the recursive merge. Eight leading -1s
	// in the second half prevent run compaction from merging both
	// runs before laminarMerge runs.
	for _, n := range []int{9, 16, 100, 512, 513, 4096} {
		x := make([]float64, 2*n)
		y := make([]float32, 2*n)
		for i := range n {
			x[n+i] = neg
			y[n+i] = neg32
		}
		x[0], x[n-1], x[2*n-1] = -2, 1, 2
		y[0], y[n-1], y[2*n-1] = -2, 1, 2
		for i := range min(8, n-1) {
			x[n+i] = -1
			y[n+i] = -1
		}
		checkSortFloat(t, x, math.Float64bits)
		checkSortFloat(t, y, func(v float32) uint64 { return uint64(math.Float32bits(v)) })
	}
}

func FuzzSortOrdered(f *testing.F) {
	f.Add([]byte{})
	f.Add([]byte{0, 1, 0, 1, 2, 3, 4, 5, 6, 7})
	f.Add(Repeat([]byte{4, 2, 1, 0, 6, 7, 3, 5}, 129))
	f.Fuzz(func(t *testing.T, data []byte) {
		x := make([]int8, len(data))
		y := make([]float64, len(data))
		special := [...]float64{0, math.Copysign(0, -1), math.NaN(), math.Inf(-1), math.Inf(1)}
		for i, v := range data {
			x[i] = int8(v)
			y[i] = float64(x[i])
			if int(v) < len(special) {
				y[i] = special[v]
			}
		}
		checkSort(t, x)
		checkSortFloat(t, y, math.Float64bits)
	})
}

// Sorting strings must not force the caller's temporary string to escape.
func TestSortStringAllocs(t *testing.T) {
	b := []byte("abc")
	if got := testing.AllocsPerRun(100, func() {
		x := []string{"z", string(b), "a"}
		Sort(x)
		if x[1] != "abc" {
			t.Fatal("unexpected median")
		}
	}); got != 0 {
		t.Fatalf("sorting temporary strings allocated %v times, want 0", got)
	}
}

// The heapsort fallback is unreachable from Sort in practice: spend the
// budget of bad splits by hand.
func TestSortHeapFallback(t *testing.T) {
	r := rand.New(rand.NewSource(3))
	for _, n := range []int{33, 64, 129, 513} {
		for _, limit := range []int{0, 1, 2} {
			x := make([]int, n)
			y := make([]float64, n)
			for i := range x {
				x[i] = r.Intn(n) - n/2
				y[i] = float64(x[i])
				switch i % 5 {
				case 0:
					y[i] = math.Copysign(0, -1)
				case 1:
					y[i] = 0
				}
			}
			want := Clone(x)
			Sort(want)
			gotRNG := LaminarQuickLimit(x, limit, 1)
			if limit == 0 && gotRNG != 1 {
				t.Fatalf("LaminarQuickLimit([]int) len=%d limit=0 advanced RNG", n)
			}
			if !Equal(x, want) {
				t.Fatalf("LaminarQuickLimit([]int) len=%d limit=%d: not sorted", n, limit)
			}
			checkFloatBits(t, y, math.Float64bits, func(y []float64) { LaminarQuickLimit(y, limit, 1) })
		}
	}

	// A pivot for 66 elements is the median of three samples packed in
	// one random word, and the larger side of every split is longer than
	// a leaf. With a budget of one bad split, returning after a single
	// RNG step therefore proves that the first split was charged and
	// that heapsort, not a second pivot, sorted the larger side.
	const n = 66
	hitFallback := false
	for seed := uint64(1); seed < 200; seed += 2 {
		x := make([]int, n)
		for i := range x {
			x[i] = n - 1 - i
		}
		gotRNG := LaminarQuickLimit(x, 1, seed)
		if !IsSorted(x) {
			t.Fatalf("LaminarQuickLimit(n=%d, limit=1, seed=%d): not sorted", n, seed)
		}
		if gotRNG == XorshiftStep(seed, 1) {
			hitFallback = true
		}
	}
	if !hitFallback {
		t.Fatal("limit=1 never triggered heapSortOrdered after a single unbalanced split")
	}
}

// Slices of 2^16 elements or more draw each pivot sample from its own
// random word.
func TestSortLarge(t *testing.T) {
	r := rand.New(rand.NewSource(4))
	x := make([]int, 1<<17+1)
	y := make([]float64, len(x))
	for i := range x {
		x[i] = r.Int()
		y[i] = r.NormFloat64()
	}
	checkSort(t, x)
	checkSortFloat(t, y, math.Float64bits)
}

// checkProbe runs the run scanner on a copy of x and checks its contract:
// the run is monotone and keeps the order it had in x, the elements that
// it skipped follow it, and the rest of x is untouched.
func checkProbe(t *testing.T, x []int) (w, end int, desc bool) {
	t.Helper()
	got := Clone(x)
	w, end, desc = LaminarProbe(got)
	if w < 0 || w > end || end > len(x) {
		t.Fatalf("LaminarProbe len=%d: w=%d end=%d", len(x), w, end)
	}
	if !Equal(got[end:], x[end:]) {
		t.Fatalf("LaminarProbe len=%d: changed elements after end=%d", len(x), end)
	}
	run := got[:w]
	if desc {
		run = Clone(run)
		Reverse(run)
	}
	if !IsSorted(run) {
		t.Fatalf("LaminarProbe len=%d: run of %d (desc=%v) is not monotone", len(x), w, desc)
	}
	i := 0
	for _, v := range x[:end] {
		if i < w && v == got[i] {
			i++
		}
	}
	if i != w {
		t.Fatalf("LaminarProbe len=%d: run of %d is not a subsequence of the input", len(x), w)
	}
	a, b := Clone(x[:end]), got[:end]
	Sort(a)
	Sort(b)
	if !Equal(a, b) {
		t.Fatalf("LaminarProbe len=%d: lost elements", len(x))
	}
	return w, end, desc
}

func TestProbe(t *testing.T) {
	ramp := func(n int) []int {
		x := make([]int, n)
		for i := range x {
			x[i] = i
		}
		return x
	}
	mirror := func(x []int) []int {
		for i := range x {
			x[i] = -x[i]
		}
		return x
	}
	check := func(name string, x []int, wantW, wantEnd int, wantDesc bool) {
		t.Helper()
		if w, end, desc := checkProbe(t, x); w != wantW || end != wantEnd || desc != wantDesc {
			t.Errorf("%s: LaminarProbe = %d, %d, %v, want %d, %d, %v", name, w, end, desc, wantW, wantEnd, wantDesc)
		}
	}
	for _, desc := range []bool{false, true} {
		dir := func(x []int) []int {
			if desc {
				return mirror(x)
			}
			return x
		}
		check("monotone", dir(ramp(200)), 200, 200, desc)

		// A stray value is evicted by its successor.
		x := ramp(200)
		x[100] = 5000
		check("one outlier", dir(x), 199, 200, desc)

		// A stray value that the run accepted drags two of its
		// successors in. The second rejection in a row starts to pop
		// them; the two elements rejected meanwhile are lost to the run.
		x = Concat(ramp(50), []int{1000, 1001, 1002}, ramp(200)[50:])
		check("dragged outliers", dir(x), 198, 203, desc)

		// Bursts of outliers, both above and below the run.
		x = ramp(2000)
		for i := 100; i < len(x); i += 100 {
			x[i], x[i+1], x[i+2] = 9000-i, -i, 5000+i
		}
		check("bursts", dir(x), 2000-3*19, 2000, desc)

		// Noise that cannot extend the run stops the scan after 32
		// steps. The rejected elements are handed back unread and the
		// run elements popped on their account are restored.
		r := rand.New(rand.NewSource(6))
		x = ramp(1000)
		for i := 600; i < len(x); i++ {
			x[i] = r.Intn(500)
		}
		check("noise below the run", dir(x), 600, 600, desc)

		// Noise in the range of the run goes on feeding it, until the
		// outliers outnumber half the run.
		for i := 600; i < len(x); i++ {
			x[i] = r.Intn(1000)
		}
		if w, end, _ := checkProbe(t, dir(x)); end == len(x) || end-w > w/2+1 {
			t.Errorf("noise after a run (desc=%v): LaminarProbe = %d, %d", desc, w, end)
		}
	}

	// A drop after a constant prefix starts a descending run, whether
	// or not the prefix fills the five elements that are examined first.
	for _, plateau := range []int{2, 4, 5, 6, 40} {
		x := make([]int, 100)
		for i := plateau; i < len(x); i++ {
			x[i] = plateau - 1 - i
		}
		check(fmt.Sprintf("plateau of %d, descent", plateau), x, 100, 100, true)
		check(fmt.Sprintf("plateau of %d, ascent", plateau), mirror(x), 100, 100, false)
	}
	check("constant", make([]int, 100), 100, 100, false)

	// Unstructured input is rejected after five elements.
	check("zigzag", []int{0, 2, 1, 3, 2, 4, 3, 5, 4, 6, 5, 7, 6, 8, 7, 9, 8, 10, 9, 11, 10, 12, 11, 13, 12, 14, 13, 15, 14, 16, 15, 17}, 0, 0, false)

	r := rand.New(rand.NewSource(7))
	for range 2000 {
		checkProbe(t, structured(r, 32+r.Intn(600)))
	}
}

// structured returns n elements made of ascending, descending, constant
// and random stretches, some of them with few distinct values, and then
// disturbed by scattered or clustered outliers.
func structured(r *rand.Rand, n int) []int {
	x := make([]int, 0, n)
	for len(x) < n {
		m := min(1+r.Intn(max(1, n/(1+r.Intn(20)))), n-len(x))
		base, slope, distinct := r.Intn(1000), 1+r.Intn(4), 1+r.Intn(6)
		kind := r.Intn(6)
		for i := range m {
			switch kind {
			case 0:
				x = append(x, base+i*slope/2)
			case 1:
				x = append(x, base-i*slope/2)
			case 2:
				x = append(x, base)
			case 3:
				x = append(x, r.Intn(2000))
			case 4:
				x = append(x, base+i*distinct/m)
			case 5:
				x = append(x, base-i*distinct/m)
			}
		}
	}
	if n == 0 {
		return x
	}
	switch r.Intn(4) {
	case 0:
		for range n / (10 + r.Intn(200)) {
			x[r.Intn(n)] = r.Intn(3000)
		}
	case 1:
		for range n / (10 + r.Intn(200)) {
			i, j := r.Intn(n), r.Intn(n)
			x[i], x[j] = x[j], x[i]
		}
	case 2:
		for range 1 + n/(50+r.Intn(500)) {
			i := r.Intn(n)
			for j := i; j < min(n, i+1+r.Intn(40)); j++ {
				x[j] = r.Intn(3000)
			}
		}
	}
	return x
}

func TestSortStructured(t *testing.T) {
	r := rand.New(rand.NewSource(8))
	iters := 10000
	if testing.Short() {
		iters = 1000
	}
	for range iters {
		n := r.Intn(600)
		switch r.Intn(10) {
		case 0:
			n = r.Intn(5000)
		case 1:
			n = r.Intn(40000)
		}
		checkSort(t, structured(r, n))
	}
}

// Sorted input disturbed by outliers must stay on the run-merging path
// without allocating, whether the outliers are scattered or clustered.
func TestSortOutliers(t *testing.T) {
	r := rand.New(rand.NewSource(9))
	neg := math.Copysign(0, -1)
	for _, n := range []int{65, 100, 1000, 4097, 50000} {
		for name, disturb := range map[string]func(x []int){
			"1% swaps": func(x []int) {
				for range max(1, n/100) {
					i, j := r.Intn(n), r.Intn(n)
					x[i], x[j] = x[j], x[i]
				}
			},
			"1% overwrites": func(x []int) {
				for range max(1, n/100) {
					x[r.Intn(n)] = r.Intn(n)
				}
			},
			"5% overwrites": func(x []int) {
				for range max(1, n/20) {
					x[r.Intn(n)] = r.Intn(n)
				}
			},
			"bursts": func(x []int) {
				for range max(1, n/400) {
					i := r.Intn(n)
					for j := i; j < min(n, i+1+r.Intn(16)); j++ {
						x[j] = r.Intn(n)
					}
				}
			},
			"displaced blocks": func(x []int) {
				for range max(1, n/500) {
					i, j := r.Intn(n), r.Intn(n)
					for k := 0; k < 3 && max(i, j)+k < n; k++ {
						x[i+k], x[j+k] = x[j+k], x[i+k]
					}
				}
			},
		} {
			for _, fill := range []func(int) int{
				func(i int) int { return i },
				func(i int) int { return n - i },
				func(i int) int { return i / 7 },
				func(i int) int { return (n - i) / 7 },
			} {
				x := make([]int, n)
				y := make([]float64, n)
				for i := range x {
					x[i] = fill(i)
				}
				disturb(x)
				for i, v := range x {
					y[i] = float64(v - n/14)
					if v == n/14 && i%2 == 0 {
						y[i] = neg
					}
				}
				t.Run(fmt.Sprintf("n=%d/%s", n, name), func(t *testing.T) {
					checkSortAllocs(t, x)
					checkSort(t, x)
					checkSortFloat(t, y, math.Float64bits)
				})
			}
		}
	}
}

// Inputs made of a few runs exercise the merge policy: equal and skewed
// run lengths, every direction, and runs with few distinct values, which
// a merge consumes in long stretches from one side.
func TestSortRuns(t *testing.T) {
	r := rand.New(rand.NewSource(10))
	for _, n := range []int{100, 1000, 4097, 50000} {
		var profiles [][]int
		for _, runs := range []int{2, 3, 5, 16, 17, 40} {
			profiles = append(profiles, Repeat([]int{n / runs}, runs))
		}
		var halving, ragged []int
		for m := n / 2; m > 0; m /= 2 {
			halving = append(halving, m)
		}
		for m := 0; m < n-n/3; m += len(profiles) {
			ragged = append(ragged, 1+r.Intn(n/8))
			m += ragged[len(ragged)-1]
		}
		rising := Clone(halving)
		Reverse(rising)
		profiles = append(profiles, halving, rising, ragged, append([]int{n / 2}, Repeat([]int{3}, n/8)...))
		for _, lengths := range profiles {
			for _, distinct := range []int{4, 1 << 30} {
				for kind := range 4 {
					var x []int
					for i, m := range lengths {
						run := make([]int, m)
						for j := range run {
							run[j] = r.Intn(distinct)
						}
						Sort(run)
						switch {
						case kind == 1, kind == 2 && i%2 == 1:
							Reverse(run)
						case kind == 3:
							// A plateau, then a descent.
							Reverse(run)
							for j := range run[:m/3] {
								run[j] = run[0]
							}
						}
						x = append(x, run...)
					}
					y := make([]float64, len(x))
					for i, v := range x {
						y[i] = float64(v)
						if v == 0 && i%2 == 0 {
							y[i] = math.Copysign(0, -1)
						}
					}
					checkSortAllocs(t, x)
					checkSort(t, x)
					checkSortFloat(t, y, math.Float64bits)
				}
			}
		}
	}
}

// checkFloatBits checks that sort orders x without changing the bit
// patterns in it.
func checkFloatBits[F ~float32 | ~float64](t *testing.T, x []F, bits func(F) uint64, sort func([]F)) {
	t.Helper()
	counts := make(map[uint64]int)
	for _, v := range x {
		counts[bits(v)]++
	}
	sort(x)
	if !IsSorted(x) {
		t.Fatalf("%T len=%d: out of order", x, len(x))
	}
	for i, v := range x {
		k := bits(v)
		if counts[k] == 0 {
			t.Fatalf("%T len=%d: unexpected bits %#x at %d", x, len(x), k, i)
		}
		counts[k]--
	}
}

// Merge sorted runs directly: every kernel, with run lengths on both
// sides of the merge buffer and of the ratio at which a merge turns
// sparse, and with values that interleave finely, in long blocks or not
// at all.
func TestMerge(t *testing.T) {
	r := rand.New(rand.NewSource(11))
	iters := 20000
	if testing.Short() {
		iters = 2000
	}
	for it := range iters {
		nl, nr := 1+r.Intn(700), 1+r.Intn(700)
		switch r.Intn(8) {
		case 0:
			nl, nr = 1+r.Intn(40), 500+r.Intn(6000)
		case 1:
			nl, nr = 500+r.Intn(6000), 1+r.Intn(40)
		case 2:
			nl, nr = 1+r.Intn(5000), 1+r.Intn(5000)
		case 3:
			nl, nr = 1+r.Intn(70), 1+r.Intn(70)
		}
		x := make([]int, nl+nr)
		span := 1 + r.Intn(3*len(x))
		block := 1 + span%300
		mode := r.Intn(6)
		for i := range x {
			switch mode {
			case 0: // interleaved
				x[i] = r.Intn(span)
			case 1: // few distinct values
				x[i] = r.Intn(1 + span%8)
			case 2: // the left run mostly precedes the right
				x[i] = r.Intn(span)
				if i >= nl {
					x[i] += span / 2
				}
			case 3: // the right run mostly precedes the left
				x[i] = r.Intn(span)
				if i < nl {
					x[i] += span / 2
				}
			case 4: // the right run entirely precedes the left
				x[i] = r.Intn(span)
				if i < nl {
					x[i] += span
				}
			case 5: // alternating blocks
				x[i] = i / block * 2
				if i >= nl {
					x[i] = (i-nl)/block*2 + 1
				}
			}
		}
		Sort(x[:nl])
		Sort(x[nl:])
		want := Clone(x)
		Sort(want)
		y := make([]float64, len(x))
		for i, v := range x {
			y[i] = float64(v - span/2)
			if y[i] == 0 && r.Intn(2) == 0 {
				y[i] = math.Copysign(0, -1)
			}
		}
		LaminarMerge(x, nl)
		if !Equal(x, want) {
			t.Fatalf("iteration %d: LaminarMerge of %d and %d elements (mode %d) is wrong", it, nl, nr, mode)
		}
		if it%8 == 0 {
			checkFloatBits(t, y, math.Float64bits, func(y []float64) { LaminarMerge(y, nl) })
		}
	}
	x := make([]int, 20000)
	if got := testing.AllocsPerRun(10, func() {
		for i := range x {
			x[i] = i % 10000 * 3 / 2
		}
		LaminarMerge(x, 10000)
	}); got != 0 {
		t.Errorf("LaminarMerge allocated %v times, want 0", got)
	}
}

func TestSortUint8Counting(t *testing.T) {
	r := rand.New(rand.NewSource(4))
	for _, n := range []int{0, 1, 16, 127, 128, 129, 256, 1000} {
		for _, fill := range []func(int) uint8{
			func(i int) uint8 { return 0 },
			func(i int) uint8 { return 255 },
			func(i int) uint8 { return uint8(i) },
			func(i int) uint8 { return uint8(255 - i) },
			func(i int) uint8 { return uint8(r.Intn(256)) },
		} {
			x := make([]uint8, n)
			for i := range x {
				x[i] = fill(i)
			}
			checkSortAllocs(t, x)
			checkSort(t, x)
		}
	}
}
