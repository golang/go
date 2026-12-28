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
