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
