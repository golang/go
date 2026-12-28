// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"bytes"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"
)

func sample(t *testing.T, path string, data []byte) string {
	t.Helper()
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestWholeFileDuplicates(t *testing.T) {
	dir := t.TempDir()
	small := sample(t, filepath.Join(dir, "small"), make([]byte, threshold))
	large := sample(t, filepath.Join(dir, "large"), make([]byte, threshold+1))
	dup := sample(t, filepath.Join(dir, "copy"), make([]byte, threshold+1))
	got, err := measure([]string{small, small, large, dup})
	if err != nil {
		t.Fatal(err)
	}
	if got.Files != 2 || got.WholeBytes != 2*threshold+1 || got.EligibleBytes != threshold+1 {
		t.Fatalf("wrong whole-file baseline: %+v", got)
	}
	for _, tc := range []struct {
		width int
		model model
	}{{got.FixedWidth, got.Fixed}, {maxChunk, got.Gear}} {
		width, m := tc.width, tc.model
		unique := int64(width + (threshold+1)%width)
		if m.References != threshold/maxChunk+1 || m.UniqueBytes != unique || m.EstimatedBytes != threshold+unique+36*m.References {
			t.Fatalf("wrong repeated-chunk accounting: %+v", m)
		}
	}
}

func TestInsertedByte(t *testing.T) {
	data := make([]byte, 3<<20)
	rng := rand.New(rand.NewPCG(1, 2))
	for i := range data {
		data[i] = byte(rng.Uint32())
	}
	dir := t.TempDir()
	a := sample(t, filepath.Join(dir, "orig"), data)
	b := sample(t, filepath.Join(dir, "edit"), append([]byte{42}, data...))
	got, err := measure([]string{a, b})
	if err != nil {
		t.Fatal(err)
	}
	if got.Gear.UniqueBytes >= got.Fixed.UniqueBytes || got.Gear.UniqueBytes < int64(len(data)) {
		t.Fatalf("expected shared suffix only: %+v", got)
	}
	if got.Fixed.References > got.Gear.References || got.Gear.References-got.Fixed.References > 1 {
		t.Fatalf("unmatched chunk counts: %+v", got)
	}
}

func TestSmallFilesAndReadErrors(t *testing.T) {
	dir := t.TempDir()
	path := sample(t, filepath.Join(dir, "a"), []byte("hello"))
	got, err := measure([]string{path})
	if err != nil || got.Gear.EstimatedBytes != 5 || got.Fixed.EstimatedBytes != 5 || got.FixedWidth != 0 {
		t.Fatalf("got %+v, %v", got, err)
	}
	for _, bad := range []string{dir, filepath.Join(dir, "missing")} {
		if _, err := measure([]string{path, bad}); err == nil {
			t.Fatalf("accepted %s", bad)
		}
	}
}

func TestChunkBounds(t *testing.T) {
	for _, n := range []int{1, minChunk - 1, minChunk, maxChunk - 1, maxChunk} {
		data := bytes.Repeat([]byte{7}, n)
		if k := cut(data); k < min(n, minChunk) || k > n {
			t.Fatalf("cut(%d) = %d", n, k)
		}
	}
}
