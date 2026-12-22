// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package slices_test

import (
	"cmp"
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

func TestSortHeapFallback(t *testing.T) {
	r := rand.New(rand.NewSource(3))
	for _, n := range []int{33, 64, 129, 513} {
		for _, limit := range []int{0, 1, 2} {
			x := make([]int, n)
			for i := range x {
				x[i] = r.Intn(n) - n/2
			}
			want := Clone(x)
			SortFunc(want, cmp.Compare[int])
			gotRNG := LaminarQuickLimit(x, limit, 1)
			if limit == 0 && gotRNG != 1 {
				t.Fatalf("LaminarQuickLimit([]int) len=%d limit=0 advanced RNG", n)
			}
			if !Equal(x, want) {
				t.Fatalf("LaminarQuickLimit([]int) len=%d limit=%d: not sorted", n, limit)
			}

			y := make([]float64, n)
			neg := math.Copysign(0, -1)
			for i := range y {
				switch i % 5 {
				case 0:
					y[i] = neg
				case 1:
					y[i] = 0
				default:
					y[i] = float64(r.Intn(n) - n/2)
				}
			}
			counts := make(map[uint64]int)
			for _, v := range y {
				counts[math.Float64bits(v)]++
			}
			LaminarQuickLimit(y, limit, 1)
			if !IsSorted(y) {
				t.Fatalf("LaminarQuickLimit([]float64) len=%d limit=%d: out of order", n, limit)
			}
			for _, v := range y {
				counts[math.Float64bits(v)]--
			}
			for bits, c := range counts {
				if c != 0 {
					t.Fatalf("LaminarQuickLimit([]float64) len=%d limit=%d: bit count mismatch for %#x (%d)", n, limit, bits, c)
				}
			}
		}
	}

	// Verify budget decrement on unbalanced splits: for n=66 distinct elements,
	// height=(bits.Len(66)-2)/3=1 (3 RNG steps per pivot) and max(m, 65-m)>=33>32
	// always forces a second loop iteration. With limit=1, finishing after exactly
	// 3 RNG steps proves an unbalanced split decremented limit to 0 and triggered
	// heapSortOrdered instead of selecting a second pivot.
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
		if gotRNG == XorshiftStep(seed, 3) {
			hitFallback = true
		}
	}
	if !hitFallback {
		t.Fatal("limit=1 never triggered heapSortOrdered after a single unbalanced split")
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
