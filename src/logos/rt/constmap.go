// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package rt

import (
	"cmp"
	"iter"
	"math"
	"reflect"
	"slices"
	"strings"
	"sync"
	"unsafe"
)

func finalize(x uint64) uint64 {
	x ^= x >> 30
	x *= 0xbf58476d1ce4e5b9
	x ^= x >> 27
	x *= 0x94d049bb133111eb
	x ^= x >> 31
	return x
}

// HashString is the base hash of a string key: FNV-1a 64.
func HashString(s string) uint64 {
	h := uint64(14695981039346656037)
	for i := range len(s) {
		h ^= uint64(s[i])
		h *= 1099511628211
	}
	return h
}

// HashUint64 is the base hash of an integer or bool key: splitmix64 of the
// 64-bit value (signed values use their two's-complement bits).
func HashUint64(x uint64) uint64 {
	return finalize(x + 0x9e3779b97f4a7c15)
}

// HashFloat64 is the base hash of a float key. Negative zero hashes as
// positive zero, so both spell one key (Go == treats them as equal).
// Float32 keys widen to float64 first, which is exact.
func HashFloat64(f float64) uint64 {
	if f == 0 {
		f = 0
	}
	return HashUint64(math.Float64bits(f))
}

// HashBool is the base hash of a bool key: HashUint64 of 1 or 0.
func HashBool(b bool) uint64 {
	if b {
		return HashUint64(1)
	}
	return HashUint64(0)
}

// HashCombine folds one field or element hash into a composite key hash.
func HashCombine(h, x uint64) uint64 {
	return finalize(h ^ (x + 0x9e3779b97f4a7c15 + h<<6 + h>>2))
}

// ConstMix is the bucket and slot mix: a full-diffusion avalanche of the
// base hash h under seed. Buckets use the outer salt as seed; slots use
// the bucket seed.
func ConstMix(seed, h uint64) uint64 {
	return finalize(h ^ (seed * 0x9e3779b97f4a7c15))
}

// ConstMapMaterialization is zero-initialized once-only storage for one
// top-level regular-map materialization (SPEC T-Sec7). The generated code
// declares one zero value per const map, one pure builder that rebuilds
// the full regular map, and one accessor that returns
// storage.Get(builder). The first Get runs the builder exactly once;
// later Gets reuse the same map. A builder panic repeats on every later
// Get, matching sync.OnceValue. Only sync.Once orders the single build;
// there is no per-read mutex and no package-init work.
type ConstMapMaterialization[M ~map[K]V, K comparable, V any] struct {
	once     sync.Once
	valid    bool
	panicked any
	value    M
}

// Get returns the materialized map, running build once on first use.
func (m *ConstMapMaterialization[M, K, V]) Get(build func() M) M {
	m.once.Do(func() {
		defer func() {
			m.panicked = recover()
			if !m.valid {
				panic(m.panicked)
			}
		}()
		m.value = build()
		m.valid = true
	})
	if !m.valid {
		panic(m.panicked)
	}
	return m.value
}

// ConstBucket describes one bucket of a const map table. Off and Size name
// the bucket's slot region. Seed places the bucket's keys inside it. An
// empty bucket points at the table's shared empty slot with Size 1.
type ConstBucket struct {
	Off  uint32
	Size uint32
	Seed uint64
}

// ConstSlot is one key/value slot. Occ is false for unowned slots, which a
// lookup treats as absent before it compares keys.
type ConstSlot[K comparable, V any] struct {
	Key K
	Val V
	Occ bool
}

// ConstTable is one const map's lookup table: Buckets selected by the outer
// salt, then one slot in the bucket's region.
type ConstTable[K comparable, V any] struct {
	Salt    uint64
	Buckets []ConstBucket
	Slots   []ConstSlot[K, V]
}

// Get performs the one-probe lookup for key k with base hash h: one bucket
// read, one slot probe, then full-key validation. An unoccupied slot answers
// absent before any key comparison.
func (t *ConstTable[K, V]) Get(h uint64, k K) (V, bool) {
	var zero V
	if t == nil || len(t.Buckets) == 0 {
		return zero, false
	}
	b := &t.Buckets[ConstMix(t.Salt, h)&uint64(len(t.Buckets)-1)]
	if b.Size == 0 {
		return zero, false
	}
	s := &t.Slots[b.Off+uint32(ConstMix(b.Seed, h)&uint64(b.Size-1))]
	if s.Occ && s.Key == k {
		return s.Val, true
	}
	return zero, false
}

// ConstEntry is one entry of a const map in sorted key order, the order
// range visits.
type ConstEntry[K comparable, V any] struct {
	Key K
	Val V
}

// ConstAll returns the range iterator of a const map over its sorted
// entries.
func ConstAll[K comparable, V any](sorted []ConstEntry[K, V]) iter.Seq2[K, V] {
	return func(yield func(K, V) bool) {
		for _, e := range sorted {
			if !yield(e.Key, e.Val) {
				return
			}
		}
	}
}

// CompareOrdered orders two string, integer, or float keys by value. A NaN
// sorts before every other float and equals another NaN.
func CompareOrdered[T cmp.Ordered](a, b T) int {
	return cmp.Compare(a, b)
}

// CompareBool orders two bool keys, false before true.
func CompareBool[T ~bool](a, b T) int {
	switch x, y := bool(a), bool(b); {
	case x == y:
		return 0
	case y:
		return -1
	}
	return 1
}

// CompareComplex orders two complex keys by real part and then imaginary
// part.
func CompareComplex[T ~complex64 | ~complex128](a, b T) int {
	x, y := complex128(a), complex128(b)
	if c := cmp.Compare(real(x), real(y)); c != 0 {
		return c
	}
	return cmp.Compare(imag(x), imag(y))
}

// SortedAll returns the range iterator of a map over its keys in the order
// compare gives. The generator writes compare from the key type at compile
// time, in the order SPEC Sec 7 gives a const map: a string by its bytes, an
// integer or float by numeric value, false before true, a complex number by
// real part and then imaginary part, and a struct or array field by field or
// element by element. A nil compare keeps map order, for a key kind with no
// defined order. Each captured entry is yielded once, without looking its key
// up again (a NaN key cannot be looked up).
func SortedAll[K comparable, V any](m map[K]V, compare func(a, b K) int) iter.Seq2[K, V] {
	return func(yield func(K, V) bool) {
		entries := captureEntries(m)
		if compare != nil {
			slices.SortFunc(entries, func(a, b ConstEntry[K, V]) int {
				return compare(a.Key, b.Key)
			})
		}
		ConstAll(entries)(yield)
	}
}

type rankedConstEntry[K comparable, V any] struct {
	key  K
	val  V
	rank int
}

type ptrKeyCmp func(a, b unsafe.Pointer) int

var dynamicKeyCmpCache sync.Map // map[reflect.Type]ptrKeyCmp

func lookupDynamicKeyCompare(t reflect.Type) ptrKeyCmp {
	if v, ok := dynamicKeyCmpCache.Load(t); ok {
		fn, _ := v.(ptrKeyCmp)
		return fn
	}
	fn := buildDynamicKeyCompare(t)
	dynamicKeyCmpCache.LoadOrStore(t, fn)
	return fn
}

func buildDynamicKeyCompare(t reflect.Type) ptrKeyCmp {
	switch t.Kind() {
	case reflect.String:
		return func(a, b unsafe.Pointer) int { return strings.Compare(*(*string)(a), *(*string)(b)) }
	case reflect.Int:
		return func(a, b unsafe.Pointer) int { return cmp.Compare(*(*int)(a), *(*int)(b)) }
	case reflect.Int8:
		return func(a, b unsafe.Pointer) int { return cmp.Compare(*(*int8)(a), *(*int8)(b)) }
	case reflect.Int16:
		return func(a, b unsafe.Pointer) int { return cmp.Compare(*(*int16)(a), *(*int16)(b)) }
	case reflect.Int32:
		return func(a, b unsafe.Pointer) int { return cmp.Compare(*(*int32)(a), *(*int32)(b)) }
	case reflect.Int64:
		return func(a, b unsafe.Pointer) int { return cmp.Compare(*(*int64)(a), *(*int64)(b)) }
	case reflect.Uint:
		return func(a, b unsafe.Pointer) int { return cmp.Compare(*(*uint)(a), *(*uint)(b)) }
	case reflect.Uint8:
		return func(a, b unsafe.Pointer) int { return cmp.Compare(*(*uint8)(a), *(*uint8)(b)) }
	case reflect.Uint16:
		return func(a, b unsafe.Pointer) int { return cmp.Compare(*(*uint16)(a), *(*uint16)(b)) }
	case reflect.Uint32:
		return func(a, b unsafe.Pointer) int { return cmp.Compare(*(*uint32)(a), *(*uint32)(b)) }
	case reflect.Uint64:
		return func(a, b unsafe.Pointer) int { return cmp.Compare(*(*uint64)(a), *(*uint64)(b)) }
	case reflect.Uintptr:
		return func(a, b unsafe.Pointer) int { return cmp.Compare(*(*uintptr)(a), *(*uintptr)(b)) }
	case reflect.Float32:
		return func(a, b unsafe.Pointer) int { return cmp.Compare(*(*float32)(a), *(*float32)(b)) }
	case reflect.Float64:
		return func(a, b unsafe.Pointer) int { return cmp.Compare(*(*float64)(a), *(*float64)(b)) }
	case reflect.Bool:
		return func(a, b unsafe.Pointer) int { return CompareBool(*(*bool)(a), *(*bool)(b)) }
	case reflect.Complex64:
		return func(a, b unsafe.Pointer) int { return CompareComplex(*(*complex64)(a), *(*complex64)(b)) }
	case reflect.Complex128:
		return func(a, b unsafe.Pointer) int { return CompareComplex(*(*complex128)(a), *(*complex128)(b)) }
	case reflect.Struct:
		type fieldCmp struct {
			off uintptr
			cmp ptrKeyCmp
		}
		var fields []fieldCmp
		for i := range t.NumField() {
			f := t.Field(i)
			if fc := buildDynamicKeyCompare(f.Type); fc != nil {
				fields = append(fields, fieldCmp{off: f.Offset, cmp: fc})
			}
		}
		if len(fields) == 0 {
			return nil
		}
		return func(a, b unsafe.Pointer) int {
			for i := range fields {
				if c := fields[i].cmp(unsafe.Add(a, fields[i].off), unsafe.Add(b, fields[i].off)); c != 0 {
					return c
				}
			}
			return 0
		}
	case reflect.Array:
		n := t.Len()
		if n == 0 {
			return nil
		}
		ec := buildDynamicKeyCompare(t.Elem())
		if ec == nil {
			return nil
		}
		elemSize := t.Elem().Size()
		return func(a, b unsafe.Pointer) int {
			for i := range n {
				off := uintptr(i) * elemSize
				if c := ec(unsafe.Add(a, off), unsafe.Add(b, off)); c != 0 {
					return c
				}
			}
			return 0
		}
	}
	return nil
}

// sortEntriesByKeyPtr sorts entries in place by addressing keys directly
// inside the single heap-allocated entries slice, avoiding by-value parameter
// copies and heap escapes on every comparator call.
func sortEntriesByKeyPtr[K comparable, V any](entries []ConstEntry[K, V], cmpFn ptrKeyCmp) {
	n := len(entries)
	if n <= 16 {
		for i := 1; i < n; i++ {
			for j := i; j > 0 && cmpFn(unsafe.Pointer(&entries[j].Key), unsafe.Pointer(&entries[j-1].Key)) < 0; j-- {
				entries[j], entries[j-1] = entries[j-1], entries[j]
			}
		}
		return
	}
	for i := (n - 2) / 2; i >= 0; i-- {
		siftDownEntries(entries, i, n, cmpFn)
	}
	for end := n - 1; end > 0; end-- {
		entries[0], entries[end] = entries[end], entries[0]
		siftDownEntries(entries, 0, end, cmpFn)
	}
}

func siftDownEntries[K comparable, V any](entries []ConstEntry[K, V], root, end int, cmpFn ptrKeyCmp) {
	for {
		child := 2*root + 1
		if child >= end {
			return
		}
		if child+1 < end && cmpFn(unsafe.Pointer(&entries[child].Key), unsafe.Pointer(&entries[child+1].Key)) < 0 {
			child++
		}
		if cmpFn(unsafe.Pointer(&entries[root].Key), unsafe.Pointer(&entries[child].Key)) >= 0 {
			return
		}
		entries[root], entries[child] = entries[child], entries[root]
		root = child
	}
}

func compareSameDynamicInterface(a, b any) int {
	switch x := a.(type) {
	case nil:
		return 0
	case string:
		return strings.Compare(x, b.(string))
	case int:
		return cmp.Compare(x, b.(int))
	case int64:
		return cmp.Compare(x, b.(int64))
	case uint64:
		return cmp.Compare(x, b.(uint64))
	case float64:
		return cmp.Compare(x, b.(float64))
	case bool:
		return CompareBool(x, b.(bool))
	case int32:
		return cmp.Compare(x, b.(int32))
	case uint32:
		return cmp.Compare(x, b.(uint32))
	case float32:
		return cmp.Compare(x, b.(float32))
	default:
		return compareKeys(reflect.ValueOf(a), reflect.ValueOf(b))
	}
}

// SortedAllDynamic is SortedAll for a key type only the run time knows: an
// interface, a type parameter, or a struct with a field the generated code
// cannot name. Keys of different dynamic types stay grouped by type in
// capture order, and the relative order of the groups is unspecified. Within
// a group the order is SortedAll's, and a field of interface type has none.
func SortedAllDynamic[K comparable, V any](m map[K]V) iter.Seq2[K, V] {
	return func(yield func(K, V) bool) {
		if len(m) == 0 {
			return
		}
		if len(m) == 1 {
			for k, v := range m {
				yield(k, v)
			}
			return
		}
		kt := reflect.TypeFor[K]()
		if kt.Kind() != reflect.Interface {
			entries := captureEntries(m)
			if cmpFn := lookupDynamicKeyCompare(kt); cmpFn != nil {
				sortEntriesByKeyPtr(entries, cmpFn)
			}
			ConstAll(entries)(yield)
			return
		}

		ranked := make([]rankedConstEntry[K, V], 0, len(m))
		var smallTypes [8]reflect.Type
		nSmall := 0
		var overflowTypes map[reflect.Type]int
		rankOf := func(t reflect.Type) int {
			if overflowTypes == nil {
				for i := range nSmall {
					if smallTypes[i] == t {
						return i
					}
				}
				if nSmall < len(smallTypes) {
					smallTypes[nSmall] = t
					nSmall++
					return nSmall - 1
				}
				overflowTypes = make(map[reflect.Type]int, 16)
				for i := range nSmall {
					overflowTypes[smallTypes[i]] = i
				}
			}
			if r, ok := overflowTypes[t]; ok {
				return r
			}
			r := len(overflowTypes)
			overflowTypes[t] = r
			return r
		}

		for k, v := range m {
			ranked = append(ranked, rankedConstEntry[K, V]{
				key:  k,
				val:  v,
				rank: rankOf(reflect.TypeOf(k)),
			})
		}
		slices.SortFunc(ranked, func(a, b rankedConstEntry[K, V]) int {
			if a.rank != b.rank {
				return cmp.Compare(a.rank, b.rank)
			}
			return compareSameDynamicInterface(any(a.key), any(b.key))
		})
		for i := range ranked {
			if !yield(ranked[i].key, ranked[i].val) {
				return
			}
		}
	}
}

func captureEntries[K comparable, V any](m map[K]V) []ConstEntry[K, V] {
	entries := make([]ConstEntry[K, V], 0, len(m))
	for k, v := range m {
		entries = append(entries, ConstEntry[K, V]{Key: k, Val: v})
	}
	return entries
}

func compareKeys(a, b reflect.Value) int {
	switch a.Kind() {
	case reflect.String:
		return strings.Compare(a.String(), b.String())
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		return cmp.Compare(a.Int(), b.Int())
	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Uintptr:
		return cmp.Compare(a.Uint(), b.Uint())
	case reflect.Float32, reflect.Float64:
		return cmp.Compare(a.Float(), b.Float())
	case reflect.Bool:
		return CompareBool(a.Bool(), b.Bool())
	case reflect.Complex64, reflect.Complex128:
		return CompareComplex(a.Complex(), b.Complex())
	case reflect.Struct:
		for i := range a.NumField() {
			if c := compareKeys(a.Field(i), b.Field(i)); c != 0 {
				return c
			}
		}
	case reflect.Array:
		for i := range a.Len() {
			if c := compareKeys(a.Index(i), b.Index(i)); c != 0 {
				return c
			}
		}
	}
	return 0
}

// Opt converts a lookup result to the option form of a single-value read
// (SPEC T-202): present is some, absent is none.
func Opt[V any](v V, ok bool) Option[V] {
	return Option[V]{Value: v, Present: ok}
}

// Bare converts a lookup result to the bare option form, for payloads
// that keep nil as none (SPEC T-202): absent reads as the zero value.
func Bare[V any](v V, ok bool) V {
	if !ok {
		var zero V
		return zero
	}
	return v
}

// Materialize returns the function that builds a const map's regular map
// once, on first use, and returns that same map afterwards (SPEC T-Sec7).
// Concurrent first uses share one build.
func Materialize[M any](f func() M) func() M {
	return sync.OnceValue(f)
}
