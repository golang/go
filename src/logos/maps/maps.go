// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

/*
The MIT License (Expat)

Copyright (c) Zig contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/

// Package maps provides an insertion-ordered map.
//
// Ordered keeps one entry per key in first-insertion order: updating a
// key replaces its value without moving it, and iteration visits keys in
// the order they were first inserted. The zero value is ready to use.
//
// Ported from Zig lib/std/array_hash_map.zig at revision 58e50735afef01380e7887c10d0ed4c0b95afbf1 under MIT.
package maps

import "iter"

type entry[K comparable, V any] struct {
	seq   uint64
	key   K
	value V
}

// Ordered is a map from K to V that remembers first-insertion order.
// Lookup is by hash table; order is a dense entry array indexed by a
// per-key position. It is not safe for concurrent use. The insertion
// identities and the clear/delete generations are 64-bit counters that
// do not wrap in practice.
type Ordered[K comparable, V any] struct {
	entries  []entry[K, V]
	index    map[K]int
	nextSeq  uint64
	clearGen uint64
	delGen   uint64
}

// Len reports the number of entries.
func (m *Ordered[K, V]) Len() int {
	return len(m.entries)
}

// Get returns the value stored under key.
func (m *Ordered[K, V]) Get(key K) (V, bool) {
	if i, ok := m.index[key]; ok {
		return m.entries[i].value, true
	}
	var zero V
	return zero, false
}

// Set stores value under key and returns the entry position and whether
// the key is new. Updating a key keeps its first-insertion position.
func (m *Ordered[K, V]) Set(key K, value V) (int, bool) {
	if i, ok := m.index[key]; ok {
		m.entries[i].value = value
		return i, false
	}
	if m.index == nil {
		m.index = make(map[K]int, 8)
	}
	i := len(m.entries)
	if cap(m.entries) == 0 {
		m.entries = make([]entry[K, V], 0, 4)
	}
	m.entries = append(m.entries, entry[K, V]{seq: m.nextSeq, key: key, value: value})
	m.nextSeq++
	m.index[key] = i
	return i, true
}

// Delete removes key and reports whether it was present. Remaining
// entries keep their relative order, so Delete costs O(n): entries after
// the hole shift left and their positions are rewritten.
func (m *Ordered[K, V]) Delete(key K) bool {
	i, ok := m.index[key]
	if !ok {
		return false
	}
	m.delGen++
	copy(m.entries[i:], m.entries[i+1:])
	var zero entry[K, V]
	m.entries[len(m.entries)-1] = zero
	m.entries = m.entries[:len(m.entries)-1]
	delete(m.index, key)
	for j := i; j < len(m.entries); j++ {
		if k := m.entries[j].key; k == k {
			m.index[k] = j
		}
	}
	return true
}

// Index returns the insertion position of key.
func (m *Ordered[K, V]) Index(key K) (int, bool) {
	i, ok := m.index[key]
	return i, ok
}

// At returns the key and value at insertion position i. It panics if i
// is out of range.
func (m *Ordered[K, V]) At(i int) (K, V) {
	e := &m.entries[i]
	return e.key, e.value
}

// All visits entries in insertion order. Mutation during a visit is defined:
// visits track current positions, so deleting the current key visits next the
// entry that slides into its position; deleting already-visited keys visits
// every survivor exactly once; entries appended or re-inserted during a visit
// are visited when the cursor reaches them; keys deleted before their visit
// are skipped. Clear during a visit stops it. No entry is visited twice
// unless it is deleted and re-inserted during the visit. Visits track entries
// by insertion identity, so non-reflexive keys such as NaN visit once, and
// Clear during a visit stops it even if the callback repopulates the map.
func (m *Ordered[K, V]) All() iter.Seq2[K, V] {
	return func(yield func(K, V) bool) {
		gen := m.clearGen
		dgen := m.delGen
		var last uint64
		for j := 0; m.clearGen == gen; {
			entries := m.entries
			if dgen != m.delGen {
				dgen = m.delGen
				j = min(j, len(entries))
				for j > 0 && entries[j-1].seq > last {
					j--
				}
			}
			if j >= len(entries) {
				return
			}
			e := &entries[j]
			last, j = e.seq, j+1
			if !yield(e.key, e.value) {
				return
			}
		}
	}
}

// Keys visits keys in insertion order under the rule documented at All.
func (m *Ordered[K, V]) Keys() iter.Seq[K] {
	if instrumented {
		return func(yield func(K) bool) { m.All()(func(k K, _ V) bool { return yield(k) }) }
	}
	return func(yield func(K) bool) {
		gen := m.clearGen
		dgen := m.delGen
		var last uint64
		for j := 0; m.clearGen == gen; {
			entries := m.entries
			if dgen != m.delGen {
				dgen = m.delGen
				j = min(j, len(entries))
				for j > 0 && entries[j-1].seq > last {
					j--
				}
			}
			if j >= len(entries) {
				return
			}
			e := &entries[j]
			last, j = e.seq, j+1
			if !yield(e.key) {
				return
			}
		}
	}
}

// Values visits values in insertion order under the rule documented at All.
func (m *Ordered[K, V]) Values() iter.Seq[V] {
	if instrumented {
		return func(yield func(V) bool) { m.All()(func(_ K, v V) bool { return yield(v) }) }
	}
	return func(yield func(V) bool) {
		gen := m.clearGen
		dgen := m.delGen
		var last uint64
		for j := 0; m.clearGen == gen; {
			entries := m.entries
			if dgen != m.delGen {
				dgen = m.delGen
				j = min(j, len(entries))
				for j > 0 && entries[j-1].seq > last {
					j--
				}
			}
			if j >= len(entries) {
				return
			}
			e := &entries[j]
			last, j = e.seq, j+1
			if !yield(e.value) {
				return
			}
		}
	}
}

// Clear drops every entry. The map stays usable.
func (m *Ordered[K, V]) Clear() {
	// Stop in-flight visits, even if the map is repopulated.
	m.clearGen++
	m.entries = nil
	m.index = nil
}
