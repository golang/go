// Copyright 2018 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main_test

import (
	"internal/testenv"
	"strings"
	"sync/atomic"
	"testing"

	"cmd/go/internal/str"
)

// BenchmarkExecGoEnv measures how long it takes for 'go env GOARCH' to run.
// Since 'go' is executed, remember to run 'go install cmd/go' before running
// the benchmark if any changes were done.
func BenchmarkExecGoEnv(b *testing.B) {
	testenv.MustHaveExec(b)
	gotool, err := testenv.GoTool()
	if err != nil {
		b.Fatal(err)
	}

	// We collect extra metrics.
	var n, userTime, systemTime int64

	b.ResetTimer()
	b.RunParallel(func(pb *testing.PB) {
		for pb.Next() {
			cmd := testenv.Command(b, gotool, "env", "GOARCH")

			if err := cmd.Run(); err != nil {
				b.Fatal(err)
			}
			atomic.AddInt64(&n, 1)
			atomic.AddInt64(&userTime, int64(cmd.ProcessState.UserTime()))
			atomic.AddInt64(&systemTime, int64(cmd.ProcessState.SystemTime()))
		}
	})
	b.ReportMetric(float64(userTime)/float64(n), "user-ns/op")
	b.ReportMetric(float64(systemTime)/float64(n), "sys-ns/op")
}

// BenchmarkCachedToolLookup measures the cost of locating a previously built
// pprof executable, excluding the cost of running pprof itself.
func BenchmarkCachedToolLookup(b *testing.B) {
	testenv.MustHaveGoBuild(b)
	cmd := testenv.Command(b, testGo, "tool", "-n", "pprof")
	out, err := cmd.Output()
	if err != nil {
		b.Fatal(err)
	}
	if !str.HasFilePathPrefix(strings.TrimSpace(string(out)), testGOCACHE) {
		b.Skip("pprof is already installed in the tool directory")
	}

	var cpu int64
	for b.Loop() {
		cmd := testenv.Command(b, testGo, "tool", "-n", "pprof")
		if err := cmd.Run(); err != nil {
			b.Fatal(err)
		}
		cpu += int64(cmd.ProcessState.UserTime() + cmd.ProcessState.SystemTime())
	}
	b.ReportMetric(float64(cpu)/float64(b.N), "cpu-ns/op")
}
