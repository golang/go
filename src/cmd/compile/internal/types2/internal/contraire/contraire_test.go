// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build darwin || linux

package contraire

import (
	"encoding/json"
	"fmt"
	"internal/testenv"
	"maps"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"testing"
	"time"
)

func TestIdleShard(t *testing.T) {
	s := newTestShard(t, "/bin/sleep", "60")
	const timeout = 100 * time.Millisecond
	for range 2 {
		state, _, err := s.poll(timeout)
		if err != nil {
			t.Fatal(err)
		}
		if state != shardRunning {
			t.Fatalf("idle worker state = %v, want running", state)
		}
		time.Sleep(timeout)
	}
}

func TestBusyShard(t *testing.T) {
	s := newTestShard(t, "/usr/bin/yes")
	const timeout = 100 * time.Millisecond
	deadline := time.Now().Add(10 * time.Second)
	for time.Now().Before(deadline) {
		state, _, err := s.poll(timeout)
		if err != nil {
			t.Fatal(err)
		}
		switch state {
		case shardHanging:
			return
		case shardRunning:
			time.Sleep(10 * time.Millisecond)
		default:
			t.Fatalf("busy worker state = %v, want running or hanging", state)
		}
	}
	t.Fatal("busy worker was not classified as hanging")
}

func newTestShard(t *testing.T, exe string, args ...string) *shard {
	t.Helper()
	testenv.MustHaveExecPath(t, exe)
	w := newWorker(0, t.TempDir(), exe)
	if err := w.initDir(); err != nil {
		t.Fatal(err)
	}
	// Simulate a worker that has started its first trial.
	data, err := json.Marshal(&Output{Next: &ScoredProg{}})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(w.outPath, data, 0644); err != nil {
		t.Fatal(err)
	}
	cmd := testenv.Command(t, exe, args...)
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	done := make(chan error, 1)
	waited := make(chan struct{})
	go func() {
		done <- cmd.Wait()
		close(waited)
	}()
	t.Cleanup(func() {
		cmd.Process.Kill()
		<-waited
	})
	return &shard{worker: w, size: 1, proc: cmd.Process, done: done, trialsDone: -1}
}

// Open issue links (e.g., "https://go.dev/issue/12345") for known failure modes.
// When non-empty, failures in that mode are logged instead of failing the test.
const (
	parseErrorIssue = ""
	panicIssue      = ""
	crashIssue      = "https://go.dev/issue/82831"
	hangIssue       = ""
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
