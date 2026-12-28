// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package wasm

import "testing"

func TestLogosWasmSegFlagsDefaults(t *testing.T) {
	if got := logosWasmSegmentOverhead(); got != 10 {
		t.Fatalf("default logosWasmSegmentOverhead() = %d, want 10", got)
	}
	if !logosWasmPackDataEnabled() {
		t.Fatal("default logosWasmPackDataEnabled() = false, want true")
	}
}
