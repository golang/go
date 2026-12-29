// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package cache

import (
	"bytes"
	"crypto/sha256"
	"internal/testenv"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestShardUsageTracksInPlacePayloadWrites(t *testing.T) {
	for _, kind := range []string{"archive", "executable", "hardlink"} {
		t.Run(kind, func(t *testing.T) {
			if kind == "hardlink" {
				testenv.MustHaveLink(t)
			}
			dir := t.TempDir()
			c, err := Open(dir)
			if err != nil {
				t.Fatal(err)
			}
			defer c.Close()
			data := bytes.Repeat([]byte("x"), 8193)
			out := OutputID(sha256.Sum256(data))
			path := c.fileName(out, "d")
			dirs := []string{filepath.Dir(path)}
			if kind == "executable" {
				if err := os.Mkdir(path, 0o777); err != nil {
					t.Fatal(err)
				}
				dirs = append(dirs, path)
				path = filepath.Join(path, "tool")
			}
			f, err := os.Create(path)
			if err != nil {
				t.Fatal(err)
			}
			defer f.Close()
			if kind == "hardlink" {
				alias := c.fileName(OutputID{out[0] ^ 2}, "d")
				if err := os.Link(path, alias); err != nil {
					t.Fatal(err)
				}
				dirs = append(dirs, filepath.Dir(alias))
			}
			quiescentTime := time.Now().Add(-time.Minute)
			for _, d := range dirs {
				if err := os.Chtimes(d, quiescentTime, quiescentTime); err != nil {
					t.Fatal(err)
				}
			}
			readerBudget := &optionalBudget{dir: dir}
			check := func(want int64) {
				t.Helper()
				if err := os.Chtimes(path, quiescentTime, quiescentTime); err != nil {
					t.Fatal(err)
				}
				used, exec, allocated, _, _, _, err := readerBudget.usageLocked(ActionID{out[0] ^ 1}, unknownOutputTag)
				if err != nil {
					t.Fatal(err)
				}
				var wantExec, wantAllocated int64
				if kind == "executable" {
					wantExec = want
				}
				if err := listManagedFiles(dir, func(f managedFile) { wantAllocated += f.size.allocated }); err != nil {
					t.Fatal(err)
				}
				if used != want || exec != wantExec || allocated != wantAllocated {
					t.Fatalf("usage (logical, executable, allocated) = (%d, %d, %d), want (%d, %d, %d)", used, exec, allocated, want, wantExec, wantAllocated)
				}
			}
			if _, err := f.Write(data[:1]); err != nil {
				t.Fatal(err)
			}
			check(1)
			if _, err := f.Write(data[1:]); err != nil {
				t.Fatal(err)
			}
			check(int64(len(data)))
			if err := f.Truncate(0); err != nil {
				t.Fatal(err)
			}
			check(0)
			if _, err := f.WriteAt(data, 0); err != nil {
				t.Fatal(err)
			}
			check(int64(len(data)))
		})
	}
}

func TestShardUsageCrossShardLateHardLink(t *testing.T) {
	testenv.MustHaveLink(t)
	dir := t.TempDir()
	c, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	data := bytes.Repeat([]byte("h"), 4096)
	out := OutputID(sha256.Sum256(data))
	out[0] = 0x00
	origPath := c.fileName(out, "d")
	if err := os.WriteFile(origPath, data, 0o666); err != nil {
		t.Fatal(err)
	}
	quiescent := time.Now().Add(-time.Minute)
	if err := os.Chtimes(origPath, quiescent, quiescent); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(filepath.Dir(origPath), quiescent, quiescent); err != nil {
		t.Fatal(err)
	}

	readerBudget := &optionalBudget{dir: dir}
	// Warm shard 00 while origPath still has links == 1.
	used, _, _, _, _, _, err := readerBudget.usageLocked(ActionID{0x10}, unknownOutputTag)
	if err != nil {
		t.Fatal(err)
	}
	if used != int64(len(data)) {
		t.Fatalf("initial logical usage = %d, want %d", used, len(data))
	}

	// Create a hard link in shard 02 without modifying shard 00's directory mtime.
	aliasID := out
	aliasID[0] = 0x02
	aliasPath := c.fileName(aliasID, "d")
	if err := os.Link(origPath, aliasPath); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(filepath.Dir(aliasPath), quiescent, quiescent); err != nil {
		t.Fatal(err)
	}

	used, _, _, _, _, _, err = readerBudget.usageLocked(ActionID{0x10}, unknownOutputTag)
	if err != nil {
		t.Fatal(err)
	}
	if used != int64(len(data)) {
		t.Fatalf("logical usage after late cross-shard hard link = %d, want %d (deduplicated)", used, len(data))
	}
}

func TestShardUsageZeroInodeMultiLinkDoesNotCollide(t *testing.T) {
	dir := t.TempDir()
	quiescent := time.Now().Add(-time.Minute)
	var b optionalBudget
	b.dir = dir

	for i, shard := range []string{"00", "01"} {
		shardDir := filepath.Join(dir, shard)
		if err := os.MkdirAll(shardDir, 0o777); err != nil {
			t.Fatal(err)
		}
		if err := os.Chtimes(shardDir, quiescent, quiescent); err != nil {
			t.Fatal(err)
		}
		meta, err := statShardPath(shardDir)
		if err != nil {
			t.Fatal(err)
		}
		b.shards[i] = cachedShardUsage{
			dirPath: shardDir,
			valid:   true,
			dirMeta: meta,
			files: []managedFile{
				{
					path:  filepath.Join(shardDir, "synthetic"),
					entry: filepath.Join(shardDir, "synthetic"),
					inode: fileID{},
					size:  fileMeasurement{links: 2, logical: 1024, allocated: 4096},
				},
			},
		}
	}

	var totalLogical, totalAlloc int64
	if err := b.listManagedCachedLocked(nil, func(f managedFile) {
		totalLogical += f.size.logical
		totalAlloc += f.size.allocated
	}); err != nil {
		t.Fatal(err)
	}
	if totalLogical != 2048 || totalAlloc != 8192 {
		t.Fatalf("zero-inode multi-link files collided: got (%d, %d), want (2048, 8192)", totalLogical, totalAlloc)
	}
}

func BenchmarkShardUsageWarmNoHardLinks(b *testing.B) {
	dir := b.TempDir()
	c, err := Open(dir)
	if err != nil {
		b.Fatal(err)
	}
	defer c.Close()

	quiescent := time.Now().Add(-time.Minute)
	payload := bytes.Repeat([]byte("p"), 256)
	const numShards = 64
	const filesPerShard = 8
	for s := range numShards {
		var shardDir string
		for f := range filesPerShard {
			var id OutputID
			id[0] = byte(s)
			id[1] = byte(f)
			id[2] = 1
			p := c.fileName(id, "d")
			shardDir = filepath.Dir(p)
			if err := os.WriteFile(p, payload, 0o666); err != nil {
				b.Fatal(err)
			}
			if err := os.Chtimes(p, quiescent, quiescent); err != nil {
				b.Fatal(err)
			}
		}
		if err := os.Chtimes(shardDir, quiescent, quiescent); err != nil {
			b.Fatal(err)
		}
	}

	readerBudget := &optionalBudget{dir: dir}
	wantLogical := int64(numShards * filesPerShard * len(payload))
	var warmLogical int64
	if err := readerBudget.listManagedCachedLocked(nil, func(f managedFile) {
		warmLogical += f.size.logical
	}); err != nil || warmLogical != wantLogical {
		b.Fatalf("warm scan = (%d, %v), want (%d, nil)", warmLogical, err, wantLogical)
	}

	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		var got int64
		if err := readerBudget.listManagedCachedLocked(nil, func(f managedFile) {
			got += f.size.logical
		}); err != nil || got != wantLogical {
			b.Fatalf("scan = (%d, %v), want (%d, nil)", got, err, wantLogical)
		}
	}
}
