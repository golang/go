// Copyright 2024 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package maps_test

import (
	"fmt"
	"internal/abi"
	"internal/runtime/maps"
	"math"
	"reflect"
	"strconv"
	"testing"
	"unsafe"
)

func TestCtrlSize(t *testing.T) {
	cs := unsafe.Sizeof(maps.CtrlGroup(0))
	if cs != abi.MapGroupSlots {
		t.Errorf("ctrlGroup size got %d want abi.MapGroupSlots %d", cs, abi.MapGroupSlots)
	}
}

func TestMapPut(t *testing.T) {
	m, typ := maps.NewTestMap[uint32, uint64](8)

	key := uint32(0)
	elem := uint64(256 + 0)

	for i := 0; i < 31; i++ {
		key += 1
		elem += 1
		m.Put(typ, unsafe.Pointer(&key), unsafe.Pointer(&elem))

		if maps.DebugLog {
			fmt.Printf("After put %d: %v\n", key, m)
		}
	}

	if m.Used() != 31 {
		t.Errorf("Used() used got %d want 31", m.Used())
	}

	key = uint32(0)
	elem = uint64(256 + 0)

	for i := 0; i < 31; i++ {
		key += 1
		elem += 1
		got, ok := m.Get(typ, unsafe.Pointer(&key))
		if !ok {
			t.Errorf("Get(%d) got ok false want true", key)
		}
		gotElem := *(*uint64)(got)
		if gotElem != elem {
			t.Errorf("Get(%d) got elem %d want %d", key, gotElem, elem)
		}
	}
}

func TestSmallMapGrow(t *testing.T) {
	m, typ := maps.NewTestMap[uint32, uint64](8)

	key := uint32(0)
	elem := uint64(256 + 0)

	for i := 0; i < 8; i++ {
		key += 1
		elem += 1
		m.Put(typ, unsafe.Pointer(&key), unsafe.Pointer(&elem))

		if maps.DebugLog {
			fmt.Printf("After put %d: %v\n", key, m)
		}
	}

	if m.TableCount() != 0 {
		t.Errorf("TableCount() got %d want 0", m.TableCount())
	}

	key = uint32(0)
	elem = uint64(256 + 10)

	for i := 0; i < 8; i++ {
		key += 1
		elem += 1
		m.Put(typ, unsafe.Pointer(&key), unsafe.Pointer(&elem))

		if maps.DebugLog {
			fmt.Printf("After put %d: %v\n", key, m)
		}
	}

	if m.TableCount() != 0 {
		t.Errorf("TableCount() got %d want 0", m.TableCount())
	}

	key += 1
	elem += 1
	m.Put(typ, unsafe.Pointer(&key), unsafe.Pointer(&elem))

	if maps.DebugLog {
		fmt.Printf("After put %d: %v\n", key, m)
	}

	if m.TableCount() != 1 {
		t.Errorf("TableCount() got %d want 1", m.TableCount())
	}
}

// Grow enough to cause a table split.
func TestMapSplit(t *testing.T) {
	m, typ := maps.NewTestMap[uint32, uint64](0)

	key := uint32(0)
	elem := uint64(256 + 0)

	for i := 0; i < 2*maps.MaxTableCapacity; i++ {
		key += 1
		elem += 1
		m.Put(typ, unsafe.Pointer(&key), unsafe.Pointer(&elem))

		if maps.DebugLog {
			fmt.Printf("After put %d: %v\n", key, m)
		}
	}

	if m.Used() != 2*maps.MaxTableCapacity {
		t.Errorf("Used() used got %d want 31", m.Used())
	}

	key = uint32(0)
	elem = uint64(256 + 0)

	for i := 0; i < 2*maps.MaxTableCapacity; i++ {
		key += 1
		elem += 1
		got, ok := m.Get(typ, unsafe.Pointer(&key))
		if !ok {
			t.Errorf("Get(%d) got ok false want true", key)
		}
		gotElem := *(*uint64)(got)
		if gotElem != elem {
			t.Errorf("Get(%d) got elem %d want %d", key, gotElem, elem)
		}
	}
}

func TestMapDelete(t *testing.T) {
	m, typ := maps.NewTestMap[uint32, uint64](32)

	key := uint32(0)
	elem := uint64(256 + 0)

	for i := 0; i < 31; i++ {
		key += 1
		elem += 1
		m.Put(typ, unsafe.Pointer(&key), unsafe.Pointer(&elem))

		if maps.DebugLog {
			fmt.Printf("After put %d: %v\n", key, m)
		}
	}

	key = uint32(0)
	elem = uint64(256 + 0)

	for i := 0; i < 31; i++ {
		key += 1
		m.Delete(typ, unsafe.Pointer(&key))
	}

	if m.Used() != 0 {
		t.Errorf("Used() used got %d want 0", m.Used())
	}

	key = uint32(0)
	elem = uint64(256 + 0)

	for i := 0; i < 31; i++ {
		key += 1
		elem += 1
		_, ok := m.Get(typ, unsafe.Pointer(&key))
		if ok {
			t.Errorf("Get(%d) got ok true want false", key)
		}
	}
}

func TestTableClear(t *testing.T) {
	m, typ := maps.NewTestMap[uint32, uint64](32)

	key := uint32(0)
	elem := uint64(256 + 0)

	for i := 0; i < 31; i++ {
		key += 1
		elem += 1
		m.Put(typ, unsafe.Pointer(&key), unsafe.Pointer(&elem))

		if maps.DebugLog {
			fmt.Printf("After put %d: %v\n", key, m)
		}
	}

	m.Clear(typ)

	if m.Used() != 0 {
		t.Errorf("Clear() used got %d want 0", m.Used())
	}

	key = uint32(0)
	elem = uint64(256 + 0)

	for i := 0; i < 31; i++ {
		key += 1
		elem += 1
		_, ok := m.Get(typ, unsafe.Pointer(&key))
		if ok {
			t.Errorf("Get(%d) got ok true want false", key)
		}
	}
}

// +0.0 and -0.0 compare equal, but we must still must update the key slot when
// overwriting.
func TestTableKeyUpdate(t *testing.T) {
	m, typ := maps.NewTestMap[float64, uint64](8)

	zero := float64(0.0)
	negZero := math.Copysign(zero, -1.0)
	elem := uint64(0)

	m.Put(typ, unsafe.Pointer(&zero), unsafe.Pointer(&elem))
	if maps.DebugLog {
		fmt.Printf("After put %f: %v\n", zero, m)
	}

	elem = 1
	m.Put(typ, unsafe.Pointer(&negZero), unsafe.Pointer(&elem))
	if maps.DebugLog {
		fmt.Printf("After put %f: %v\n", negZero, m)
	}

	if m.Used() != 1 {
		t.Errorf("Used() used got %d want 1", m.Used())
	}

	it := new(maps.Iter)
	it.Init(typ, m)
	it.Next()
	keyPtr, elemPtr := it.Key(), it.Elem()
	if keyPtr == nil {
		t.Fatal("it.Key() got nil want key")
	}

	key := *(*float64)(keyPtr)
	elem = *(*uint64)(elemPtr)
	if math.Copysign(1.0, key) > 0 {
		t.Errorf("map key %f has positive sign", key)
	}
	if elem != 1 {
		t.Errorf("map elem got %d want 1", elem)
	}
}

// Put should reuse a deleted slot rather than consuming an empty slot.
func TestTablePutDelete(t *testing.T) {
	// Put will reuse the first deleted slot it encounters.
	//
	// This is awkward to test because Delete will only install ctrlDeleted
	// if the group is full, otherwise it goes straight to empty.
	//
	// So first we must add to the table continuously until we happen to
	// fill a group.

	// Avoid small maps, they have no tables.
	m, typ := maps.NewTestMap[uint32, uint32](16)

	key := uint32(0)
	elem := uint32(256 + 0)

	for {
		key += 1
		elem += 1

		m.Put(typ, unsafe.Pointer(&key), unsafe.Pointer(&elem))

		// Normally a Put that fills a group would fill it with the
		// inserted key, so why search the whole map for a potentially
		// different key in a full group?
		//
		// Put may grow/split a table. Initial construction of the new
		// table(s) could result in a full group consisting of
		// arbitrary keys.
		fullKeyPtr := m.KeyFromFullGroup(typ)
		if fullKeyPtr != nil {
			// Found a full group.
			key = *(*uint32)(fullKeyPtr)
			elem = 256 + key
			break
		}
	}

	// Key is in a full group. Deleting it will result in a ctrlDeleted
	// slot.
	m.Delete(typ, unsafe.Pointer(&key))

	// Re-insert key. This should reuse the deleted slot rather than
	// consuming space.
	tabWant := m.TableFor(typ, unsafe.Pointer(&key))
	growthLeftWant := tabWant.GrowthLeft()

	m.Put(typ, unsafe.Pointer(&key), unsafe.Pointer(&elem))

	tabGot := m.TableFor(typ, unsafe.Pointer(&key))
	growthLeftGot := tabGot.GrowthLeft()

	if tabGot != tabWant {
		// There shouldn't be a grow, as replacing a deleted slot
		// doesn't require more space.
		t.Errorf("Put(%d) grew table got %v want %v map %v", key, tabGot, tabWant, m)
	}

	if growthLeftGot != growthLeftWant {
		t.Errorf("GrowthLeft got %d want %d: map %v tab %v", growthLeftGot, growthLeftWant, m, tabGot)
	}
}

func TestTableIteration(t *testing.T) {
	m, typ := maps.NewTestMap[uint32, uint64](8)

	key := uint32(0)
	elem := uint64(256 + 0)

	for i := 0; i < 31; i++ {
		key += 1
		elem += 1
		m.Put(typ, unsafe.Pointer(&key), unsafe.Pointer(&elem))

		if maps.DebugLog {
			fmt.Printf("After put %d: %v\n", key, m)
		}
	}

	got := make(map[uint32]uint64)

	it := new(maps.Iter)
	it.Init(typ, m)
	for {
		it.Next()
		keyPtr, elemPtr := it.Key(), it.Elem()
		if keyPtr == nil {
			break
		}

		key := *(*uint32)(keyPtr)
		elem := *(*uint64)(elemPtr)
		got[key] = elem
	}

	if len(got) != 31 {
		t.Errorf("Iteration got %d entries, want 31: %+v", len(got), got)
	}

	key = uint32(0)
	elem = uint64(256 + 0)

	for i := 0; i < 31; i++ {
		key += 1
		elem += 1
		gotElem, ok := got[key]
		if !ok {
			t.Errorf("Iteration missing key %d", key)
			continue
		}
		if gotElem != elem {
			t.Errorf("Iteration key %d got elem %d want %d", key, gotElem, elem)
		}
	}
}

// Deleted keys shouldn't be visible in iteration.
func TestTableIterationDelete(t *testing.T) {
	m, typ := maps.NewTestMap[uint32, uint64](8)

	key := uint32(0)
	elem := uint64(256 + 0)

	for i := 0; i < 31; i++ {
		key += 1
		elem += 1
		m.Put(typ, unsafe.Pointer(&key), unsafe.Pointer(&elem))

		if maps.DebugLog {
			fmt.Printf("After put %d: %v\n", key, m)
		}
	}

	got := make(map[uint32]uint64)
	first := true
	deletedKey := uint32(1)
	it := new(maps.Iter)
	it.Init(typ, m)
	for {
		it.Next()
		keyPtr, elemPtr := it.Key(), it.Elem()
		if keyPtr == nil {
			break
		}

		key := *(*uint32)(keyPtr)
		elem := *(*uint64)(elemPtr)
		got[key] = elem

		if first {
			first = false

			// If the key we intended to delete was the one we just
			// saw, pick another to delete.
			if key == deletedKey {
				deletedKey++
			}
			m.Delete(typ, unsafe.Pointer(&deletedKey))
		}
	}

	if len(got) != 30 {
		t.Errorf("Iteration got %d entries, want 30: %+v", len(got), got)
	}

	key = uint32(0)
	elem = uint64(256 + 0)

	for i := 0; i < 31; i++ {
		key += 1
		elem += 1

		wantOK := true
		if key == deletedKey {
			wantOK = false
		}

		gotElem, gotOK := got[key]
		if gotOK != wantOK {
			t.Errorf("Iteration key %d got ok %v want ok %v", key, gotOK, wantOK)
			continue
		}
		if wantOK && gotElem != elem {
			t.Errorf("Iteration key %d got elem %d want %d", key, gotElem, elem)
		}
	}
}

// Deleted keys shouldn't be visible in iteration even after a grow.
func TestTableIterationGrowDelete(t *testing.T) {
	m, typ := maps.NewTestMap[uint32, uint64](8)

	key := uint32(0)
	elem := uint64(256 + 0)

	for i := 0; i < 31; i++ {
		key += 1
		elem += 1
		m.Put(typ, unsafe.Pointer(&key), unsafe.Pointer(&elem))

		if maps.DebugLog {
			fmt.Printf("After put %d: %v\n", key, m)
		}
	}

	got := make(map[uint32]uint64)
	first := true
	deletedKey := uint32(1)
	it := new(maps.Iter)
	it.Init(typ, m)
	for {
		it.Next()
		keyPtr, elemPtr := it.Key(), it.Elem()
		if keyPtr == nil {
			break
		}

		key := *(*uint32)(keyPtr)
		elem := *(*uint64)(elemPtr)
		got[key] = elem

		if first {
			first = false

			// If the key we intended to delete was the one we just
			// saw, pick another to delete.
			if key == deletedKey {
				deletedKey++
			}

			// Double the number of elements to force a grow.
			key := uint32(32)
			elem := uint64(256 + 32)

			for i := 0; i < 31; i++ {
				key += 1
				elem += 1
				m.Put(typ, unsafe.Pointer(&key), unsafe.Pointer(&elem))

				if maps.DebugLog {
					fmt.Printf("After put %d: %v\n", key, m)
				}
			}

			// Then delete from the grown map.
			m.Delete(typ, unsafe.Pointer(&deletedKey))
		}
	}

	// Don't check length: the number of new elements we'll see is
	// unspecified.

	// Check values only of the original pre-iteration entries.
	key = uint32(0)
	elem = uint64(256 + 0)

	for i := 0; i < 31; i++ {
		key += 1
		elem += 1

		wantOK := true
		if key == deletedKey {
			wantOK = false
		}

		gotElem, gotOK := got[key]
		if gotOK != wantOK {
			t.Errorf("Iteration key %d got ok %v want ok %v", key, gotOK, wantOK)
			continue
		}
		if wantOK && gotElem != elem {
			t.Errorf("Iteration key %d got elem %d want %d", key, gotElem, elem)
		}
	}
}

func testTableIterationGrowDuplicate(t *testing.T, grow int) {
	m, typ := maps.NewTestMap[uint32, uint64](8)

	key := uint32(0)
	elem := uint64(256 + 0)

	for i := 0; i < 31; i++ {
		key += 1
		elem += 1
		m.Put(typ, unsafe.Pointer(&key), unsafe.Pointer(&elem))

		if maps.DebugLog {
			fmt.Printf("After put %d: %v\n", key, m)
		}
	}

	got := make(map[uint32]uint64)
	it := new(maps.Iter)
	it.Init(typ, m)
	for i := 0; ; i++ {
		it.Next()
		keyPtr, elemPtr := it.Key(), it.Elem()
		if keyPtr == nil {
			break
		}

		key := *(*uint32)(keyPtr)
		elem := *(*uint64)(elemPtr)
		if elem != 256+uint64(key) {
			t.Errorf("iteration got key %d elem %d want elem %d", key, elem, 256+uint64(key))
		}
		if _, ok := got[key]; ok {
			t.Errorf("iteration got key %d more than once", key)
		}
		got[key] = elem

		// Grow halfway through iteration.
		if i == 16 {
			key := uint32(32)
			elem := uint64(256 + 32)

			for i := 0; i < grow; i++ {
				key += 1
				elem += 1
				m.Put(typ, unsafe.Pointer(&key), unsafe.Pointer(&elem))

				if maps.DebugLog {
					fmt.Printf("After put %d: %v\n", key, m)
				}
			}
		}
	}

	// Don't check length: the number of new elements we'll see is
	// unspecified.
}

// Grow should not allow duplicate keys to appear.
func TestTableIterationGrowDuplicate(t *testing.T) {
	// Small grow, only enough to cause table grow.
	t.Run("grow", func(t *testing.T) { testTableIterationGrowDuplicate(t, 32) })

	// Large grow, to cause table split.
	t.Run("split", func(t *testing.T) { testTableIterationGrowDuplicate(t, 2*maps.MaxTableCapacity) })
}

func TestAlignUpPow2(t *testing.T) {
	tests := []struct {
		in       uint64
		want     uint64
		overflow bool
	}{
		{
			in:   0,
			want: 0,
		},
		{
			in:   3,
			want: 4,
		},
		{
			in:   4,
			want: 4,
		},
		{
			in:   1 << 63,
			want: 1 << 63,
		},
		{
			in:   (1 << 63) - 1,
			want: 1 << 63,
		},
		{
			in:       (1 << 63) + 1,
			overflow: true,
		},
	}

	for _, tc := range tests {
		got, overflow := maps.AlignUpPow2(tc.in)
		if got != tc.want {
			t.Errorf("alignUpPow2(%d) got %d, want %d", tc.in, got, tc.want)
		}
		if overflow != tc.overflow {
			t.Errorf("alignUpPow2(%d) got overflow %v, want %v", tc.in, overflow, tc.overflow)
		}
	}
}

// Verify that a map with zero-size slot is safe to use.
func TestMapZeroSizeSlot(t *testing.T) {
	m, typ := maps.NewTestMap[struct{}, struct{}](16)

	key := struct{}{}
	elem := struct{}{}

	m.Put(typ, unsafe.Pointer(&key), unsafe.Pointer(&elem))

	if maps.DebugLog {
		fmt.Printf("After put %d: %v\n", key, m)
	}

	got, ok := m.Get(typ, unsafe.Pointer(&key))
	if !ok {
		t.Errorf("Get(%d) got ok false want true", key)
	}
	gotElem := *(*struct{})(got)
	if gotElem != elem {
		t.Errorf("Get(%d) got elem %d want %d", key, gotElem, elem)
	}

	tab := m.TableFor(typ, unsafe.Pointer(&key))
	start := tab.GroupsStart()
	length := tab.GroupsLength()
	end := unsafe.Pointer(uintptr(start) + length*typ.GroupSize - 1) // inclusive to ensure we have a valid pointer
	if uintptr(got) < uintptr(start) || uintptr(got) > uintptr(end) {
		t.Errorf("elem address outside groups allocation; got %p want [%p, %p]", got, start, end)
	}
}

func TestMapIndirect(t *testing.T) {
	type big [abi.MapMaxKeyBytes + abi.MapMaxElemBytes]byte

	m, typ := maps.NewTestMap[big, big](8)

	key := big{}
	elem := big{}
	elem[0] = 128

	for i := 0; i < 31; i++ {
		key[0] += 1
		elem[0] += 1
		m.Put(typ, unsafe.Pointer(&key), unsafe.Pointer(&elem))

		if maps.DebugLog {
			fmt.Printf("After put %v: %v\n", key, m)
		}
	}

	if m.Used() != 31 {
		t.Errorf("Used() used got %d want 31", m.Used())
	}

	key = big{}
	elem = big{}
	elem[0] = 128

	for i := 0; i < 31; i++ {
		key[0] += 1
		elem[0] += 1
		got, ok := m.Get(typ, unsafe.Pointer(&key))
		if !ok {
			t.Errorf("Get(%v) got ok false want true", key)
		}
		gotElem := *(*big)(got)
		if gotElem != elem {
			t.Errorf("Get(%v) got elem %v want %v", key, gotElem, elem)
		}
	}
}

// Delete should clear element. See https://go.dev/issue/25936.
func TestMapDeleteClear(t *testing.T) {
	m, typ := maps.NewTestMap[int64, int64](8)

	key := int64(0)
	elem := int64(128)

	m.Put(typ, unsafe.Pointer(&key), unsafe.Pointer(&elem))

	if maps.DebugLog {
		fmt.Printf("After put %d: %v\n", key, m)
	}

	got, ok := m.Get(typ, unsafe.Pointer(&key))
	if !ok {
		t.Errorf("Get(%d) got ok false want true", key)
	}
	gotElem := *(*int64)(got)
	if gotElem != elem {
		t.Errorf("Get(%d) got elem %d want %d", key, gotElem, elem)
	}

	m.Delete(typ, unsafe.Pointer(&key))

	gotElem = *(*int64)(got)
	if gotElem != 0 {
		t.Errorf("Delete(%d) failed to clear element. got %d want 0", key, gotElem)
	}
}

var alwaysFalse bool
var escapeSink any

func escape[T any](x T) T {
	if alwaysFalse {
		escapeSink = x
	}
	return x
}

const (
	belowMax = abi.MapGroupSlots * 3 / 2                                          // 1.5 * group max = 2 groups @ 75%
	atMax    = (2 * abi.MapGroupSlots * maps.MaxAvgGroupLoad) / abi.MapGroupSlots // 2 groups at 7/8 full.
)

func TestTableGroupCount(t *testing.T) {
	// Test that maps of different sizes have the right number of
	// tables/groups.

	type mapCount struct {
		tables int
		groups uint64
	}

	type mapCase struct {
		initialLit  mapCount
		initialHint mapCount
		after       mapCount
	}

	var testCases = []struct {
		n      int     // n is the number of map elements
		escape mapCase // expected values for escaping map
	}{
		{
			n: -(1 << 30),
			escape: mapCase{
				initialLit:  mapCount{0, 0},
				initialHint: mapCount{0, 0},
				after:       mapCount{0, 0},
			},
		},
		{
			n: -1,
			escape: mapCase{
				initialLit:  mapCount{0, 0},
				initialHint: mapCount{0, 0},
				after:       mapCount{0, 0},
			},
		},
		{
			n: 0,
			escape: mapCase{
				initialLit:  mapCount{0, 0},
				initialHint: mapCount{0, 0},
				after:       mapCount{0, 0},
			},
		},
		{
			n: 1,
			escape: mapCase{
				initialLit:  mapCount{0, 0},
				initialHint: mapCount{0, 0},
				after:       mapCount{0, 1},
			},
		},
		{
			n: abi.MapGroupSlots,
			escape: mapCase{
				initialLit:  mapCount{0, 0},
				initialHint: mapCount{0, 0},
				after:       mapCount{0, 1},
			},
		},
		{
			n: abi.MapGroupSlots + 1,
			escape: mapCase{
				initialLit:  mapCount{0, 0},
				initialHint: mapCount{1, 2},
				after:       mapCount{1, 2},
			},
		},
		{
			n: belowMax, // 1.5 group max = 2 groups @ 75%
			escape: mapCase{
				initialLit:  mapCount{0, 0},
				initialHint: mapCount{1, 2},
				after:       mapCount{1, 2},
			},
		},
		{
			n: atMax, // 2 groups at max
			escape: mapCase{
				initialLit:  mapCount{0, 0},
				initialHint: mapCount{1, 2},
				after:       mapCount{1, 2},
			},
		},
		{
			n: atMax + 1, // 2 groups at max + 1 -> grow to 4 groups
			escape: mapCase{
				initialLit:  mapCount{0, 0},
				initialHint: mapCount{1, 4},
				after:       mapCount{1, 4},
			},
		},
		{
			n: 2 * belowMax, // 3 * group max = 4 groups @75%
			escape: mapCase{
				initialLit:  mapCount{0, 0},
				initialHint: mapCount{1, 4},
				after:       mapCount{1, 4},
			},
		},
		{
			n: 2*atMax + 1, // 4 groups at max + 1 -> grow to 8 groups
			escape: mapCase{
				initialLit:  mapCount{0, 0},
				initialHint: mapCount{1, 8},
				after:       mapCount{1, 8},
			},
		},
	}

	testMap := func(t *testing.T, m map[int]int, n int, initial, after mapCount) {
		mm := *(**maps.Map)(unsafe.Pointer(&m))

		gotTab := mm.TableCount()
		if gotTab != initial.tables {
			t.Errorf("initial TableCount got %d want %d", gotTab, initial.tables)
		}

		gotGroup := mm.GroupCount()
		if gotGroup != initial.groups {
			t.Errorf("initial GroupCount got %d want %d", gotGroup, initial.groups)
		}

		for i := 0; i < n; i++ {
			m[i] = i
		}

		gotTab = mm.TableCount()
		if gotTab != after.tables {
			t.Errorf("after TableCount got %d want %d", gotTab, after.tables)
		}

		gotGroup = mm.GroupCount()
		if gotGroup != after.groups {
			t.Errorf("after GroupCount got %d want %d", gotGroup, after.groups)
		}
	}

	t.Run("mapliteral", func(t *testing.T) {
		for _, tc := range testCases {
			t.Run(fmt.Sprintf("n=%d", tc.n), func(t *testing.T) {
				t.Run("escape", func(t *testing.T) {
					m := escape(map[int]int{})
					testMap(t, m, tc.n, tc.escape.initialLit, tc.escape.after)
				})
			})
		}
	})
	t.Run("nohint", func(t *testing.T) {
		for _, tc := range testCases {
			t.Run(fmt.Sprintf("n=%d", tc.n), func(t *testing.T) {
				t.Run("escape", func(t *testing.T) {
					m := escape(make(map[int]int))
					testMap(t, m, tc.n, tc.escape.initialLit, tc.escape.after)
				})
			})
		}
	})
	t.Run("makemap", func(t *testing.T) {
		for _, tc := range testCases {
			t.Run(fmt.Sprintf("n=%d", tc.n), func(t *testing.T) {
				t.Run("escape", func(t *testing.T) {
					m := escape(make(map[int]int, tc.n))
					testMap(t, m, tc.n, tc.escape.initialHint, tc.escape.after)
				})
			})
		}
	})
	t.Run("makemap64", func(t *testing.T) {
		for _, tc := range testCases {
			t.Run(fmt.Sprintf("n=%d", tc.n), func(t *testing.T) {
				t.Run("escape", func(t *testing.T) {
					m := escape(make(map[int]int, int64(tc.n)))
					testMap(t, m, tc.n, tc.escape.initialHint, tc.escape.after)
				})
			})
		}
	})
}

func testTombstoneGrow[K comparable, V any](t *testing.T, tableSize, initialElems, iters int, makeKey func(int) K, checkAllocs bool) {
	capacity := tableSize * 7 / 8
	maxGrowths := 1
	if initialElems == capacity {
		maxGrowths = 2
	}
	maxGroups := uint64(tableSize/abi.MapGroupSlots) << maxGrowths

	var gotTables int
	var gotGroups uint64
	run := func() {
		// Fill the map with elements.
		m := escape(make(map[K]V, capacity))
		mm := *(**maps.Map)(unsafe.Pointer(&m))
		var zero V
		for i := range initialElems {
			m[makeKey(i)] = zero
		}

		// This is the heart of our test.
		// Loop over the map repeatedly, deleting a key then adding a not-yet-seen key
		// while keeping the map at a ~constant number of elements (+/-1).
		nextKey := initialElems
		for range iters {
			for k := range m {
				delete(m, k)
				break
			}
			m[makeKey(nextKey)] = zero
			nextKey++
			if len(m) != initialElems {
				t.Fatal("len(m) should remain constant")
			}
		}

		gotTables = mm.TableCount()
		gotGroups = mm.GroupCount()
	}

	if checkAllocs {
		allocs := testing.AllocsPerRun(1, run)

		// The make has 4 allocs (map, directory, table, groups).
		// Each growth has 2 allocs (table, groups).
		// We allow two growths if we start full, 1 otherwise.
		// Fail (somewhat arbitrarily) if there are more than that.
		allowed := float64(4 + maxGrowths*2)
		if allocs > allowed {
			t.Fatalf("got %v allocations, allowed %v", allocs, allowed)
		}
	} else {
		run()
	}

	if gotTables > 1 {
		t.Fatalf("got %d tables, want at most 1", gotTables)
	}
	if gotGroups > maxGroups {
		t.Fatalf("got %d groups, allowed at most %d", gotGroups, maxGroups)
	}
}

func TestTombstoneGrow(t *testing.T) {
	tableSizes := []int{16, 32, 64, 128, 256}
	for _, tableSize := range tableSizes {
		for _, load := range []string{"low", "mid", "high"} {
			capacity := tableSize * 7 / 8
			var initialElems int
			switch load {
			case "low":
				initialElems = capacity / 8
			case "mid":
				initialElems = capacity / 2
			case "high":
				initialElems = capacity
			}
			t.Run(fmt.Sprintf("tableSize=%d/elems=%d/load=%0.3f", tableSize, initialElems, float64(initialElems)/float64(tableSize)), func(t *testing.T) {
				testTombstoneGrow[int, int](t, tableSize, initialElems, 100000, func(i int) int { return i }, true)
			})
		}
	}
}

// TestTombstoneGrowTypes checks that tombstone pruning prevents unbounded
// growth across all mapassign dispatch paths, indirect key/elem layouts,
// NaN keys, reflect.Value.SetMapIndex, and direct Map.Put calls.
func TestTombstoneGrowTypes(t *testing.T) {
	const (
		tableSize = 64
		capacity  = tableSize * 7 / 8
		iters     = 10000
	)
	loads := []struct {
		name         string
		initialElems int
	}{
		{"mid", capacity / 2},
		{"high", capacity},
	}

	type ptrStructKey struct {
		p *int
		n int
	}

	totalKeys := capacity + iters
	backing := make([]int, totalKeys)
	strKeys := make([]string, totalKeys)
	for i := range strKeys {
		strKeys[i] = strconv.Itoa(i)
	}

	for _, load := range loads {
		initialElems := load.initialElems
		maxGrowths := 1
		if initialElems == capacity {
			maxGrowths = 2
		}
		maxGroups := uint64(tableSize/abi.MapGroupSlots) << maxGrowths

		t.Run(load.name, func(t *testing.T) {
			t.Run("uint32", func(t *testing.T) {
				testTombstoneGrow[uint32, int](t, tableSize, initialElems, iters, func(i int) uint32 {
					return uint32(i)
				}, true)
			})
			t.Run("uint64", func(t *testing.T) {
				testTombstoneGrow[uint64, int](t, tableSize, initialElems, iters, func(i int) uint64 {
					return uint64(i)
				}, true)
			})
			t.Run("ptr", func(t *testing.T) {
				testTombstoneGrow[*int, int](t, tableSize, initialElems, iters, func(i int) *int {
					return &backing[i]
				}, true)
			})
			t.Run("string", func(t *testing.T) {
				testTombstoneGrow[string, int](t, tableSize, initialElems, iters, func(i int) string {
					return strKeys[i]
				}, true)
			})
			t.Run("array16", func(t *testing.T) {
				testTombstoneGrow[[16]byte, int](t, tableSize, initialElems, iters, func(i int) [16]byte {
					return [16]byte{byte(i), byte(i >> 8), byte(i >> 16), byte(i >> 24)}
				}, true)
			})
			t.Run("ptrStruct", func(t *testing.T) {
				testTombstoneGrow[ptrStructKey, int](t, tableSize, initialElems, iters, func(i int) ptrStructKey {
					return ptrStructKey{p: &backing[i], n: i}
				}, true)
			})
			t.Run("float64_NaN", func(t *testing.T) {
				const nanKeys = 4
				var gotTables, gotNaNs int
				var gotGroups uint64
				allocs := testing.AllocsPerRun(1, func() {
					m := escape(make(map[float64]int, capacity))
					mm := *(**maps.Map)(unsafe.Pointer(&m))
					for range nanKeys {
						m[math.NaN()] = -1
					}
					for i := range initialElems - nanKeys {
						m[float64(i)] = i
					}
					nextKey := initialElems - nanKeys
					for range iters {
						for k := range m {
							if k != k {
								continue // NaN keys cannot be deleted by value.
							}
							delete(m, k)
							break
						}
						m[float64(nextKey)] = nextKey
						nextKey++
						if len(m) != initialElems {
							t.Fatal("len(m) should remain constant")
						}
					}
					gotTables = mm.TableCount()
					gotGroups = mm.GroupCount()
					gotNaNs = 0
					for k := range m {
						if k != k {
							gotNaNs++
						}
					}
				})
				allowed := float64(4 + maxGrowths*2)
				if allocs > allowed {
					t.Fatalf("got %v allocations, allowed %v", allocs, allowed)
				}
				if gotTables > 1 {
					t.Fatalf("got %d tables, want at most 1", gotTables)
				}
				if gotGroups > maxGroups {
					t.Fatalf("got %d groups, allowed at most %d", gotGroups, maxGroups)
				}
				if gotNaNs != nanKeys {
					t.Fatalf("got %d NaN keys, want %d", gotNaNs, nanKeys)
				}
			})
			t.Run("indirectKey", func(t *testing.T) {
				testTombstoneGrow[[256]byte, int](t, tableSize, initialElems, iters, func(i int) [256]byte {
					return [256]byte{byte(i), byte(i >> 8), byte(i >> 16), byte(i >> 24)}
				}, false)
			})
			t.Run("indirectElem", func(t *testing.T) {
				testTombstoneGrow[int, [256]byte](t, tableSize, initialElems, iters, func(i int) int {
					return i
				}, false)
			})
			t.Run("reflect", func(t *testing.T) {
				m := escape(make(map[int]int, capacity))
				mm := *(**maps.Map)(unsafe.Pointer(&m))
				rv := reflect.ValueOf(m)
				for i := range initialElems {
					rv.SetMapIndex(reflect.ValueOf(i), reflect.ValueOf(i))
				}
				nextKey := initialElems
				for range iters {
					for k := range m {
						rv.SetMapIndex(reflect.ValueOf(k), reflect.Value{})
						break
					}
					rv.SetMapIndex(reflect.ValueOf(nextKey), reflect.ValueOf(nextKey))
					nextKey++
					if len(m) != initialElems {
						t.Fatal("len(m) should remain constant")
					}
				}
				if got := mm.TableCount(); got > 1 {
					t.Fatalf("got %d tables, want at most 1", got)
				}
				if got := mm.GroupCount(); got > maxGroups {
					t.Fatalf("got %d groups, allowed at most %d", got, maxGroups)
				}
			})
			t.Run("MapPut", func(t *testing.T) {
				m, typ := maps.NewTestMap[[16]byte, int](uintptr(capacity))
				makeKey := func(i int) [16]byte {
					return [16]byte{byte(i), byte(i >> 8), byte(i >> 16), byte(i >> 24)}
				}
				for i := range initialElems {
					k, v := makeKey(i), i
					m.Put(typ, unsafe.Pointer(&k), unsafe.Pointer(&v))
				}
				nextKey := initialElems
				for range iters {
					var it maps.Iter
					it.Init(typ, m)
					it.Next()
					k := *(*[16]byte)(it.Key())
					m.Delete(typ, unsafe.Pointer(&k))

					nk, nv := makeKey(nextKey), nextKey
					m.Put(typ, unsafe.Pointer(&nk), unsafe.Pointer(&nv))
					nextKey++
					if int(m.Used()) != initialElems {
						t.Fatal("m.Used() should remain constant")
					}
				}
				if got := m.TableCount(); got > 1 {
					t.Fatalf("got %d tables, want at most 1", got)
				}
				if got := m.GroupCount(); got > maxGroups {
					t.Fatalf("got %d groups, allowed at most %d", got, maxGroups)
				}
			})
		})
	}
}

// growTo must give every split table full headroom: dividing capacity
// evenly across dirSize tables would leave no margin for hash
// imbalance, and uncheckedPutSlot has no fallback if a table fills up.
func TestMapGrowNearFullTable(t *testing.T) {

	m, typ := maps.NewTestMap[uint32, uint64](0)

	// Fill a single table right up to its load-factor threshold without
	// triggering an organic grow/split.
	const n = 896 // maxTableCapacity(1024) * maxAvgGroupLoad(7) / GroupSlots(8)
	for i := uint32(0); i < n; i++ {
		key, elem := i, uint64(i)
		m.Put(typ, unsafe.Pointer(&key), unsafe.Pointer(&elem))
	}
	if m.TableCount() > 1 {
		t.Fatalf("test setup: map already split before Grow, TableCount() = %d", m.TableCount())
	}

	m.Grow(typ, 1)

	if m.Used() != n {
		t.Fatalf("Used() got %d want %d", m.Used(), n)
	}
	for i := uint32(0); i < n; i++ {
		key := i
		got, ok := m.Get(typ, unsafe.Pointer(&key))
		if !ok {
			t.Fatalf("Get(%d) got ok false want true", key)
		}
		if gotElem := *(*uint64)(got); gotElem != uint64(i) {
			t.Fatalf("Get(%d) got elem %d want %d", key, gotElem, i)
		}
	}
}

// TestTableIterationGrowDelete's scenario, but growth is via Grow.
// growTo must mark replaced tables stale so a live iterator notices the
// swap instead of reading abandoned state.
func TestMapGrowDuringIteration(t *testing.T) {

	m, typ := maps.NewTestMap[uint32, uint64](8)

	key := uint32(0)
	elem := uint64(256 + 0)
	for i := 0; i < 31; i++ {
		key++
		elem++
		m.Put(typ, unsafe.Pointer(&key), unsafe.Pointer(&elem))
	}

	got := make(map[uint32]uint64)
	first := true
	deletedKey := uint32(1)
	it := new(maps.Iter)
	it.Init(typ, m)
	for {
		it.Next()
		keyPtr, elemPtr := it.Key(), it.Elem()
		if keyPtr == nil {
			break
		}

		key := *(*uint32)(keyPtr)
		elem := *(*uint64)(elemPtr)
		got[key] = elem

		if first {
			first = false

			// If the key we intended to delete was the one we just
			// saw, pick another to delete.
			if key == deletedKey {
				deletedKey++
			}

			m.Grow(typ, 1000)

			// Then delete from the grown map.
			m.Delete(typ, unsafe.Pointer(&deletedKey))
		}
	}

	// Don't check length: the number of new elements we'll see is
	// unspecified.

	key = uint32(0)
	elem = uint64(256 + 0)
	for i := 0; i < 31; i++ {
		key++
		elem++

		wantOK := key != deletedKey
		gotElem, gotOK := got[key]
		if gotOK != wantOK {
			t.Errorf("Iteration key %d got ok %v want ok %v", key, gotOK, wantOK)
			continue
		}
		if wantOK && gotElem != elem {
			t.Errorf("Iteration key %d got elem %d want %d", key, gotElem, elem)
		}
	}
}

// Exercises growTo's IndirectKey/IndirectElem unwrapping.
func TestMapGrowIndirect(t *testing.T) {
	type big [abi.MapMaxKeyBytes + abi.MapMaxElemBytes]byte

	m, typ := maps.NewTestMap[big, big](8)

	key := big{}
	elem := big{}
	elem[0] = 128

	const n = 31
	for i := 0; i < n; i++ {
		key[0]++
		elem[0]++
		m.Put(typ, unsafe.Pointer(&key), unsafe.Pointer(&elem))
	}

	m.Grow(typ, 5000)

	if m.Used() != n {
		t.Fatalf("Used() got %d want %d", m.Used(), n)
	}

	key = big{}
	elem = big{}
	elem[0] = 128
	for i := 0; i < n; i++ {
		key[0]++
		elem[0]++
		got, ok := m.Get(typ, unsafe.Pointer(&key))
		if !ok {
			t.Fatalf("Get(%v) got ok false want true", key)
		}
		if gotElem := *(*big)(got); gotElem != elem {
			t.Fatalf("Get(%v) got elem %v want %v", key, gotElem, elem)
		}
	}
}

// mapCapacityFor's failure path must leave m untouched, not half-applied.
func TestMapGrowTooLarge(t *testing.T) {
	m, typ := maps.NewTestMap[uint32, uint64](0)

	const n = 10
	for i := uint32(0); i < n; i++ {
		key, elem := i, uint64(i)
		m.Put(typ, unsafe.Pointer(&key), unsafe.Pointer(&elem))
	}

	beforeUsed := m.Used()
	beforeTables := m.TableCount()
	beforeGroups := m.GroupCount()

	// maxAlloc of 0 makes the memory check in mapCapacityFor fail for
	// any hint that needs real storage.
	m.GrowMaxAlloc(typ, 100000, 0)

	if got := m.Used(); got != beforeUsed {
		t.Fatalf("Used() changed: got %d want %d", got, beforeUsed)
	}
	if got := m.TableCount(); got != beforeTables {
		t.Fatalf("TableCount() changed: got %d want %d", got, beforeTables)
	}
	if got := m.GroupCount(); got != beforeGroups {
		t.Fatalf("GroupCount() changed: got %d want %d", got, beforeGroups)
	}
	for i := uint32(0); i < n; i++ {
		key := i
		got, ok := m.Get(typ, unsafe.Pointer(&key))
		if !ok {
			t.Fatalf("Get(%d) got ok false want true", key)
		}
		if gotElem := *(*uint64)(got); gotElem != uint64(i) {
			t.Fatalf("Get(%d) got elem %d want %d", key, gotElem, i)
		}
	}
}

// Exercises growTo's skip of ctrlDeleted slots. Fills to load-factor
// first (as in TestTombstoneGrow) so the deletes below leave real
// tombstones rather than ctrlEmpty.
func TestMapGrowWithTombstones(t *testing.T) {

	m, typ := maps.NewTestMap[uint32, uint64](0)

	const n = 896 // maxTableCapacity(1024) * maxAvgGroupLoad(7) / GroupSlots(8)
	for i := uint32(0); i < n; i++ {
		key, elem := i, uint64(i)
		m.Put(typ, unsafe.Pointer(&key), unsafe.Pointer(&elem))
	}

	deleted := make(map[uint32]bool)
	for i := uint32(0); i < n; i += 25 {
		key := i
		m.Delete(typ, unsafe.Pointer(&key))
		deleted[i] = true
	}

	wantUsed := uint64(n - len(deleted))
	if m.Used() != wantUsed {
		t.Fatalf("test setup: Used() got %d want %d", m.Used(), wantUsed)
	}

	m.Grow(typ, 5000)

	if m.Used() != wantUsed {
		t.Fatalf("Used() after Grow got %d want %d", m.Used(), wantUsed)
	}
	for i := uint32(0); i < n; i++ {
		key := i
		got, ok := m.Get(typ, unsafe.Pointer(&key))
		wantOK := !deleted[i]
		if ok != wantOK {
			t.Fatalf("Get(%d) after Grow got ok %v want %v", key, ok, wantOK)
		}
		if wantOK {
			if gotElem := *(*uint64)(got); gotElem != uint64(i) {
				t.Fatalf("Get(%d) after Grow got elem %d want %d", key, gotElem, i)
			}
		}
	}
}

func TestMapGrow(t *testing.T) {

	t.Run("zero is a no-op", func(t *testing.T) {
		m, typ := maps.NewTestMap[uint32, uint64](0)
		m.Grow(typ, 0)
		if m.Used() != 0 {
			t.Fatalf("Used() got %d want 0", m.Used())
		}
		if m.TableCount() != 0 {
			t.Fatalf("TableCount() got %d want 0", m.TableCount())
		}
	})

	t.Run("small map stays small below GroupSlots", func(t *testing.T) {
		m, typ := maps.NewTestMap[uint32, uint64](0)
		m.Grow(typ, abi.MapGroupSlots)
		if m.TableCount() != 0 {
			t.Fatalf("expected map to remain small, got TableCount() = %d", m.TableCount())
		}
	})

	t.Run("preserves entries in a small map", func(t *testing.T) {
		m, typ := maps.NewTestMap[uint32, uint64](0)

		const n = 5
		for i := uint32(0); i < n; i++ {
			key, elem := i, uint64(i)+1000
			m.Put(typ, unsafe.Pointer(&key), unsafe.Pointer(&elem))
		}

		m.Grow(typ, 5000)

		if m.Used() != n {
			t.Fatalf("Used() got %d want %d", m.Used(), n)
		}
		for i := uint32(0); i < n; i++ {
			key := i
			got, ok := m.Get(typ, unsafe.Pointer(&key))
			if !ok {
				t.Fatalf("Get(%d) got ok false want true", key)
			}
			want := uint64(i) + 1000
			if gotElem := *(*uint64)(got); gotElem != want {
				t.Fatalf("Get(%d) got elem %d want %d", key, gotElem, want)
			}
		}
	})

	t.Run("preserves entries across a directory with splits", func(t *testing.T) {
		m, typ := maps.NewTestMap[uint32, uint64](0)

		const n = 3000
		for i := uint32(0); i < n; i++ {
			key, elem := i, uint64(i)
			m.Put(typ, unsafe.Pointer(&key), unsafe.Pointer(&elem))
		}
		if m.TableCount() <= 1 {
			t.Fatalf("expected map to have split into multiple tables before Grow, got TableCount() = %d", m.TableCount())
		}

		m.Grow(typ, 5000)

		if m.Used() != n {
			t.Fatalf("Used() got %d want %d", m.Used(), n)
		}
		for i := uint32(0); i < n; i++ {
			key := i
			got, ok := m.Get(typ, unsafe.Pointer(&key))
			if !ok {
				t.Fatalf("Get(%d) got ok false want true", key)
			}
			if gotElem := *(*uint64)(got); gotElem != uint64(i) {
				t.Fatalf("Get(%d) got elem %d want %d", key, gotElem, i)
			}
		}
	})

	t.Run("never shrinks and is idempotent", func(t *testing.T) {
		m, typ := maps.NewTestMap[uint32, uint64](0)

		m.Grow(typ, 2000)
		grown := m.GroupCount()
		if grown == 0 {
			t.Fatal("expected Grow to allocate storage")
		}

		m.Grow(typ, 0)
		if got := m.GroupCount(); got != grown {
			t.Fatalf("Grow(0) changed GroupCount(): got %d want %d", got, grown)
		}

		// The map is still empty, with room reserved for 2000 entries,
		// so asking for 10 more must not shrink or reallocate.
		m.Grow(typ, 10)
		if got := m.GroupCount(); got != grown {
			t.Fatalf("Grow(10) with capacity already available changed GroupCount(): got %d want %d", got, grown)
		}
	})
}

// A NaN key rehashes differently every time, so only its old table's
// directory range keeps it on the correct side of a live iterator. An
// iterator that crosses growTo must see each NaN exactly once.
func TestMapGrowNaNDuringIteration(t *testing.T) {
	const groupsPerTable = 1024 / abi.MapGroupSlots

	tests := []struct {
		name     string
		nans     int
		extra    int     // non-NaN keys to add
		mixed    bool    // keep adding keys until tables have mixed depth
		firstN   uintptr // Grow(firstN) before the first key is read
		secondN  uintptr // if > 0, Grow(secondN) halfway through
		wantDirs int     // if > 0, TableCount after firstN
	}{
		{name: "small map", nans: 8, firstN: 5000},
		{name: "one table", nans: 64, extra: 100, firstN: 100000},
		{name: "many tables", nans: 64, extra: 5000, firstN: 100000},
		{name: "same directory size", nans: 64, mixed: true, firstN: 1000, wantDirs: 4},
		{name: "grow twice", nans: 64, extra: 5000, firstN: 20000, secondN: 200000},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m, typ := maps.NewTestMap[float64, int](0)
			for i := range tt.nans {
				key, elem := math.NaN(), i
				m.Put(typ, unsafe.Pointer(&key), unsafe.Pointer(&elem))
			}
			key, elem := float64(0), -1
			add := func() {
				key--
				m.Put(typ, unsafe.Pointer(&key), unsafe.Pointer(&elem))
			}
			for range tt.extra {
				add()
			}
			if tt.mixed {
				for m.TableCount() != 4 || m.GroupCount() != 3*groupsPerTable {
					add()
				}
			}

			seen := make([]int, tt.nans)
			steps := 0
			half := int(m.Used()) / 2
			it := new(maps.Iter)
			it.Init(typ, m)
			for {
				it.Next()
				keyPtr := it.Key()
				if keyPtr == nil {
					break
				}
				if k := *(*float64)(keyPtr); k != k {
					seen[*(*int)(it.Elem())]++
				}

				if steps == 0 {
					m.Grow(typ, tt.firstN)
					if tt.wantDirs > 0 && m.TableCount() != tt.wantDirs {
						t.Fatalf("TableCount() got %d want %d", m.TableCount(), tt.wantDirs)
					}
				}
				if steps == half && tt.secondN > 0 {
					m.Grow(typ, tt.secondN)
				}
				steps++
			}

			for i, n := range seen {
				if n != 1 {
					t.Errorf("NaN %d seen %d times, want 1", i, n)
				}
			}
		})
	}
}
