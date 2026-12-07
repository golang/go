// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build darwin

package contraire

import (
	"fmt"
	"internal/testenv"
	"path/filepath"
	"runtime"
	"testing"
	"time"
)

// Open issue links (e.g., "https://go.dev/issue/12345") for known failure modes.
// When non-empty, failures in that mode are logged instead of failing the test.
const (
	parseErrorIssue = ""
	panicIssue      = ""
	crashIssue      = ""
	hangIssue       = "https://go.dev/issue/83845"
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

	for _, std := range [...]bool{false, true} {
		out, err := RunDriver(exe, dir, 100_000, runtime.GOMAXPROCS(0), 1*time.Second, nil, std)
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("std=%v trials=%d successes=%d typeErrors=%d", std, out.TrialsDone, out.Successes, out.TypeErrors)

		if out.ParseErrors > 0 {
			report(parseErrorIssue, "std=%v: got %d parse errors, want 0", std, out.ParseErrors)
		}
		if out.Panic != nil {
			report(panicIssue, "std=%v: panic:\n%s", std, out.Panic.Source)
		}
		if out.Crash != nil {
			report(crashIssue, "std=%v: crash:\n%s", std, out.Crash.Source)
		}
		if out.Hang != nil {
			report(hangIssue, "std=%v: hang:\n%s", std, out.Hang.Source)
		}
	}
}
