// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build darwin

package contraire

import (
	"internal/testenv"
	"path/filepath"
	"runtime"
	"testing"
)

func TestContraire(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping in short mode")
	}
	testenv.MustHaveGoBuild(t)

	dir := t.TempDir()

	// Build the binary for workers.
	exe := filepath.Join(dir, "exe")
	cmd := testenv.Command(t, testenv.GoToolPath(t), "build", "-o", exe, "main.go")
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("couldn't build worker binary: %v\n%s", err, out)
	}

	const trials = 1_000_000
	for _, std := range [...]bool{false, true} {
		out, err := RunDriver(exe, dir, trials, runtime.GOMAXPROCS(0), nil, std)
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("std=%v trials=%d successes=%d typeErrors=%d", std, out.TrialsDone, out.Successes, out.TypeErrors)

		if out.ParseErrors > 0 {
			t.Errorf("std=%v: got %d parse errors, want 0", std, out.ParseErrors)
		}
		if out.Panic != nil {
			t.Errorf("std=%v: panic:\n%s", std, out.Panic.Source)
		}
		if out.Crash != nil {
			t.Errorf("std=%v: crash:\n%s", std, out.Crash.Source)
		}
		if out.Hang != nil {
			t.Errorf("std=%v: hang:\n%s", std, out.Hang.Source)
		}
	}
}
