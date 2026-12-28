// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package clean_test

import (
	"errors"
	"internal/testenv"
	"io/fs"
	"os"
	"path/filepath"
	"testing"
)

func TestCleanCacheRemovesPersistentProbeAndGccIDCaches(t *testing.T) {
	testenv.MustHaveGoBuild(t)
	cacheDir := t.TempDir()
	subdirs := []string{
		"logos-gccid-v1",
		"logos-gccid-v2",
		"logos-linkprobe-v1",
		"logos-linkprobe-v2",
		"logos-linkprobe-v3",
		"logos-linkprobe-v4",
		"logos-linkprobe-v5",
	}
	for _, sub := range subdirs {
		d := filepath.Join(cacheDir, sub)
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(d, "entry.json"), []byte("{}"), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	cmd := testenv.Command(t, testenv.GoToolPath(t), "clean", "-cache")
	cmd.Env = append(os.Environ(), "GOCACHE="+cacheDir)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("go clean -cache failed: %v\n%s", err, out)
	}

	for _, sub := range subdirs {
		p := filepath.Join(cacheDir, sub)
		if _, err := os.Lstat(p); !errors.Is(err, fs.ErrNotExist) {
			t.Errorf("go clean -cache left %s behind (err=%v)", p, err)
		}
	}
}
