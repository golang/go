// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"syscall"
	"testing"
)

// Write independent files on the same filesystem. Sync each file before
// sampling st_blocks so that delayed allocation has a chance to finish.
func storeFile(t *testing.T, path string, src io.Reader) int64 {
	t.Helper()
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if _, err := io.Copy(f, src); err != nil {
		t.Fatal(err)
	}
	if err := f.Sync(); err != nil {
		t.Fatal(err)
	}
	fi, err := f.Stat()
	if err != nil {
		t.Fatal(err)
	}
	return fi.Sys().(*syscall.Stat_t).Blocks * 512
}

type footprint struct {
	whole, loose, retained, logical int64
}

// Measure one whole-file baseline and one loose layout in a fresh tree.
// Keeping all eligible originals costs extra. Small files exist once.
func materialize(t *testing.T, paths []string, width int) footprint {
	t.Helper()
	dir := t.TempDir()
	whole := make(map[digest]bool)
	seen := make(map[digest]bool)
	var size footprint
	for _, path := range paths {
		id, n, chunks, err := scan(path, width)
		if err != nil {
			t.Fatal(err)
		}
		if whole[id] {
			continue
		}
		whole[id] = true
		f, err := os.Open(path)
		if err != nil {
			t.Fatal(err)
		}
		blocks := storeFile(t, filepath.Join(dir, fmt.Sprintf("whole-%x", id)), io.NewSectionReader(f, 0, n))
		size.whole += blocks
		if n <= threshold {
			size.loose += blocks
			size.logical += n
		} else {
			size.retained += blocks
			var manifest []byte
			var offset int64
			for _, c := range chunks {
				if !seen[c.id] {
					dst := filepath.Join(dir, fmt.Sprintf("%x", c.id))
					size.loose += storeFile(t, dst, io.NewSectionReader(f, offset, int64(c.size)))
					size.logical += int64(c.size)
					seen[c.id] = true
				}
				manifest = append(manifest, c.id[:]...)
				manifest = binary.LittleEndian.AppendUint32(manifest, uint32(c.size))
				offset += int64(c.size)
			}
			dst := filepath.Join(dir, fmt.Sprintf("refs-%x", id))
			size.loose += storeFile(t, dst, bytes.NewReader(manifest))
			size.logical += int64(len(manifest))
			verifyManifest(t, dst, id)
		}
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
	}
	size.retained += size.loose
	return size
}

// Read back the manifest and referenced payloads in order, including repeats.
func verifyManifest(t *testing.T, path string, want digest) {
	t.Helper()
	refs, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	const stride = sha256.Size + 4
	h := sha256.New()
	for len(refs) >= stride {
		dst := filepath.Join(filepath.Dir(path), fmt.Sprintf("%x", refs[:sha256.Size]))
		data, err := os.ReadFile(dst)
		if err != nil {
			t.Fatal(err)
		}
		if uint32(len(data)) != binary.LittleEndian.Uint32(refs[sha256.Size:stride]) {
			t.Fatalf("incorrect chunk length in %s", path)
		}
		h.Write(data)
		refs = refs[stride:]
	}
	if len(refs) != 0 || digest(h.Sum(nil)) != want {
		t.Fatalf("round trip failed for %s", path)
	}
}

func TestSnapshotBlocks(t *testing.T) {
	paths := flag.Args()
	if len(paths) == 0 {
		dir := t.TempDir()
		small := sample(t, filepath.Join(dir, "small"), []byte("small"))
		large := sample(t, filepath.Join(dir, "large"), make([]byte, threshold+1))
		paths = []string{small, large, large}
	}
	r, err := measure(paths)
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name  string
		width int
		model model
	}{{"fixed", r.FixedWidth, r.Fixed}, {"gear", 0, r.Gear}} {
		s := materialize(t, paths, tc.width)
		if s.logical != tc.model.EstimatedBytes || s.retained < s.loose || s.retained < s.whole {
			t.Fatalf("%s: inconsistent footprint %+v for %+v", tc.name, s, r)
		}
		t.Logf("%s files=%d logical=%d whole=%d loose=%d retained=%d", tc.name, r.Files, s.logical, s.whole, s.loose, s.retained)
	}
}
