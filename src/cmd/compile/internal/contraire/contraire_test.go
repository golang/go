// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build darwin

package contraire

import (
	"flag"
	"fmt"
	"os"
	"runtime"
	"testing"
)

var (
	workerFlag = flag.Bool("worker", false, "run in worker mode")
	trialsFlag = flag.Int("trials", 0, "number of trials to run")
	cfgFlag    = flag.String("cfg", "", "path to config JSON file")
	outFlag    = flag.String("out", "", "path to output JSON file")
	lckFlag    = flag.String("lock", "", "path to lock file")
	stdFlag    = flag.Bool("std", false, "use go/types instead of types2")
)

func TestMain(m *testing.M) {
	flag.Parse()
	if *workerFlag {
		if err := runWorker(*trialsFlag, *cfgFlag, *outFlag, *lckFlag, *stdFlag); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		os.Exit(0)
	}
	os.Exit(m.Run())
}

func TestContraire(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping in short mode")
	}

	const trials = 1_000_000
	for _, std := range [...]bool{false, true} {
		out, err := runDriver(t.TempDir(), trials, runtime.GOMAXPROCS(0), nil, std)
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
