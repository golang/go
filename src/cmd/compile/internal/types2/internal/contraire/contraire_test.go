// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build darwin || linux

package contraire

import (
	"fmt"
	"internal/testenv"
	"maps"
	"path/filepath"
	"runtime"
	"slices"
	"testing"
	"time"
)

// Open issue links (e.g., "https://go.dev/issue/12345") for known failure modes.
// When non-empty, failures in that mode are logged instead of failing the test.
const (
	parseErrorIssue = ""
	panicIssue      = ""
	crashIssue      = "https://go.dev/issue/82831"
	hangIssue       = "https://go.dev/issue/83845"
	invariantIssue  = ""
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

	report := func(issue, format string, args ...any) {
		t.Helper()
		msg := fmt.Sprintf(format, args...)
		if issue != "" {
			t.Logf("ignoring (%s): %s", issue, msg)
		} else {
			t.Error(msg)
		}
	}

	out, err := RunDriver(exe, dir, 100_000, runtime.GOMAXPROCS(0), 1*time.Second, nil)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("trials=%d successes=%d typeErrors=%d", out.TrialsDone, out.Successes, out.TypeErrors)

	if out.ParseErrors > 0 {
		report(parseErrorIssue, "got %d parse errors, want 0", out.ParseErrors)
	}
	if out.Panic != nil {
		report(panicIssue, "panic:\n%s", out.Panic.Source)
	}
	if out.Crash != nil {
		report(crashIssue, "crash:\n%s", out.Crash.Source)
	}
	if out.Hang != nil {
		report(hangIssue, "hang:\n%s", out.Hang.Source)
	}
	for _, id := range slices.Sorted(maps.Keys(out.Invariants)) {
		report(invariantIssue, "invariant %s:\n%s", id, out.Invariants[id].Source)
	}
}
