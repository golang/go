// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package log_test

import (
	"io"
	"testing"

	logoslog "logos/log"
)

func BenchmarkLogEnabledInfo(b *testing.B) {
	l := logoslog.Scoped("http", logoslog.Info).WithOutput(io.Discard)
	l.Info("warmup")
	b.ReportAllocs()
	for b.Loop() {
		l.Info("accepted h3 connection from peer")
	}
}

func BenchmarkLogfEnabledInfo(b *testing.B) {
	l := logoslog.Scoped("http", logoslog.Info).WithOutput(io.Discard)
	l.Infof("warmup %d", 1)
	b.ReportAllocs()
	for b.Loop() {
		l.Infof("stream %d closed with status %d", 42, 200)
	}
}

func BenchmarkLogDisabledDebug(b *testing.B) {
	l := logoslog.Scoped("http", logoslog.Info).WithOutput(io.Discard)
	b.ReportAllocs()
	for b.Loop() {
		l.Debug("frame payload trace")
	}
}

func TestEnabledLogAllocatesNothingAfterWarmup(t *testing.T) {
	l := logoslog.Scoped("http", logoslog.Info).WithOutput(io.Discard)
	l.Info("warmup")
	if n := testing.AllocsPerRun(100, func() {
		l.Info("accepted h3 connection from peer")
	}); n != 0 {
		t.Fatalf("enabled Info allocated %v times per call after warmup, want 0", n)
	}
	// Oversized message writes whole and releases the temporary buffer.
	var sink []byte
	big := make([]byte, 8192)
	for i := range big {
		big[i] = 'x'
	}
	msg := string(big)
	w := writerFunc(func(p []byte) (int, error) {
		sink = append(sink[:0], p...)
		return len(p), nil
	})
	lw := l.WithOutput(w)
	lw.Error(msg)
	if want := "[error] (http): " + msg + "\n"; string(sink) != want {
		t.Fatalf("oversized log len = %d, want %d", len(sink), len(want))
	}
	lw.Info("after-oversized")
	if n := testing.AllocsPerRun(100, func() {
		lw.Info("steady-state")
	}); n != 0 {
		t.Fatalf("enabled Info after oversized release allocated %v times, want 0", n)
	}
}

type writerFunc func([]byte) (int, error)

func (f writerFunc) Write(p []byte) (int, error) { return f(p) }
