// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build wasm.stackswitch

package sync_test

func init() {
	// TODO(#81963): remove once dead goroutines' continuations are pooled
	// across g's. Until then, each g gets its own continuation, and this
	// test's 100,000 goroutines exhaust engine memory.
	skipConcurrentCache = "continuations are not pooled across g's under GOWASM=stackswitch yet"
}
