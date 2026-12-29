// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package cache

import (
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestLogosOptionalHistoryEvictionOrderAndSpeed(t *testing.T) {
	dir := t.TempDir()
	const slots = 64
	const total = 320
	b := &optionalBudget{
		dir:  dir,
		ring: make([]ActionID, slots),
		seen: make(map[ActionID]struct{}, slots),
	}
	histDir := filepath.Join(dir, optionalHistoryDirName)
	if err := os.MkdirAll(histDir, 0o777); err != nil {
		t.Fatal(err)
	}
	base := time.Now().Add(-time.Hour)
	for i := 0; i < total-1; i++ {
		var k ActionID
		k[0] = byte(i)
		k[1] = byte(i >> 8)
		p := b.optionalHistoryPath(k)
		if err := os.WriteFile(p, nil, 0o666); err != nil {
			t.Fatal(err)
		}
		ts := base.Add(time.Duration(i) * time.Millisecond)
		if err := os.Chtimes(p, ts, ts); err != nil {
			t.Fatal(err)
		}
	}
	var newest ActionID
	newest[0] = 0xff
	newest[1] = 0xff
	b.noteOptionalHistory(newest)

	entries, err := os.ReadDir(histDir)
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != slots {
		t.Fatalf("history entries = %d, want %d", len(entries), slots)
	}
	if !b.optionalHistorySeen(newest) {
		t.Fatal("newest key evicted unexpectedly")
	}
	var oldest ActionID
	if b.optionalHistorySeen(oldest) {
		t.Fatalf("oldest key %x should have been evicted", oldest)
	}
}

// TestLogosOptionalHistoryRapidBurstOrder verifies that rapid back-to-back
// noteOptionalHistory calls within a single coarse kernel mtime tick preserve
// strict insertion/recency order rather than falling back to lexicographic
// ActionID tie-breaking.
func TestLogosOptionalHistoryRapidBurstOrder(t *testing.T) {
	dir := t.TempDir()
	const slots = 39
	b := &optionalBudget{
		dir:  dir,
		ring: make([]ActionID, slots),
		seen: make(map[ActionID]struct{}, slots),
	}

	// Insert keys in descending lexicographic order so a coarse-mtime tie
	// (which tie-breaks by ascending hex name) would wrongly evict the most
	// recently inserted smaller-hex keys instead of the oldest larger-hex keys.
	const total = 120
	for i := total; i >= 1; i-- {
		b.noteOptionalHistory(traceActionID(i))
	}

	for i := total; i > slots; i-- {
		if b.optionalHistorySeen(traceActionID(i)) {
			t.Fatalf("evicted key %d remained in optional history", i)
		}
	}
	for i := slots; i >= 1; i-- {
		if !b.optionalHistorySeen(traceActionID(i)) {
			t.Fatalf("recent key %d missing from optional history", i)
		}
	}

	// Also exercise the 40-key cyclic scan over 39 slots in a tight burst
	// without per-request filesystem walks: every arrival must miss.
	dir2 := t.TempDir()
	b2 := &optionalBudget{
		dir:  dir2,
		ring: make([]ActionID, slots),
		seen: make(map[ActionID]struct{}, slots),
	}
	admissionTrace(20, func(r admissionRequest) {
		id := traceActionID(r.key)
		if b2.optionalHistorySeen(id) {
			t.Fatalf("request %d (key %d): unexpected persistent history hit in 39-slot cyclic trace", r.number, r.key)
		}
		b2.noteOptionalHistory(id)
	})
}

// TestLogosOptionalHistoryCrossProcessBurstOrder verifies that when an earlier
// process burst advances optional-history mtimes ahead of wall clock while the
// directory remains at or below capacity, a subsequent optionalBudget instance
// seeds its monotonic clock from on-disk history rather than stamping newer
// entries behind the earlier burst.
func TestLogosOptionalHistoryCrossProcessBurstOrder(t *testing.T) {
	dir := t.TempDir()
	const slots = 16
	histDir := filepath.Join(dir, optionalHistoryDirName)
	if err := os.MkdirAll(histDir, 0o777); err != nil {
		t.Fatal(err)
	}

	b1 := &optionalBudget{
		dir:  dir,
		ring: make([]ActionID, slots),
		seen: make(map[ActionID]struct{}, slots),
	}
	futureBase := time.Now().Add(10 * time.Second).Truncate(time.Microsecond)
	for i := 1; i <= slots-1; i++ {
		p := b1.optionalHistoryPath(traceActionID(i))
		if err := os.WriteFile(p, nil, 0o666); err != nil {
			t.Fatal(err)
		}
		ts := futureBase.Add(time.Duration(i) * time.Microsecond)
		if err := os.Chtimes(p, ts, ts); err != nil {
			t.Fatal(err)
		}
	}

	// Simulate a second Go command attaching to the same cache directory while
	// len(entries) <= slots.
	b2 := &optionalBudget{
		dir:  dir,
		ring: make([]ActionID, slots),
		seen: make(map[ActionID]struct{}, slots),
	}
	b2.noteOptionalHistory(traceActionID(16)) // brings len(entries) to slots (<= slots)
	b2.noteOptionalHistory(traceActionID(1))  // refreshes key 1 while len(entries) == slots
	b2.noteOptionalHistory(traceActionID(17)) // exceeds slots -> must evict key 2 (oldest unrefreshed)

	if b2.optionalHistorySeen(traceActionID(2)) {
		t.Fatal("oldest unrefreshed key 2 should have been evicted")
	}
	for _, keep := range []int{1, 3, 15, 16, 17} {
		if !b2.optionalHistorySeen(traceActionID(keep)) {
			t.Fatalf("recent or refreshed key %d was prematurely evicted", keep)
		}
	}
}
