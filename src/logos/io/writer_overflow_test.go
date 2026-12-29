// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package io_test

import (
	"bytes"
	"math"
	"testing"

	logosio "logos/io"
)

func assertCommitPanics(t *testing.T, fn func()) {
	t.Helper()
	var got any
	func() {
		defer func() { got = recover() }()
		fn()
	}()
	if got != "io: Commit beyond reserved window" {
		t.Fatalf("Commit panic = %v, want %q", got, "io: Commit beyond reserved window")
	}
}

func TestWriterCommitOverflowDoesNotCorruptState(t *testing.T) {
	fw := logosio.NewFixedWriter(make([]byte, 8))
	copy(fw.Reserve(3), "abc")
	fw.Commit(3)
	assertCommitPanics(t, func() { fw.Commit(math.MaxInt) })
	assertCommitPanics(t, func() { fw.Commit(math.MaxInt - 1) })
	if string(fw.Buffered()) != "abc" {
		t.Fatalf("FixedWriter.Buffered after rejected overflow Commit = %q, want %q", fw.Buffered(), "abc")
	}

	var dst bytes.Buffer
	sw := logosio.NewWriter(&dst, make([]byte, 8))
	copy(sw.Reserve(3), "xyz")
	sw.Commit(3)
	assertCommitPanics(t, func() { sw.Commit(math.MaxInt) })
	assertCommitPanics(t, func() { sw.Commit(math.MaxInt - 1) })
	if err := sw.Flush(); err != nil {
		t.Fatalf("StreamWriter.Flush after rejected overflow Commit: %v", err)
	}
	if dst.String() != "xyz" {
		t.Fatalf("StreamWriter flushed %q, want %q", dst.String(), "xyz")
	}
}
