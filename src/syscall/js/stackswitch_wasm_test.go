// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build js && wasm && wasm.stackswitch

package js_test

func init() {
	// TODO(#81963): remove once //go:wasmexport functions run in a
	// continuation. Until then, a //go:wasmexport function that switches
	// goroutines (as in testExport, or during garbage collection) traps,
	// because its $yield suspend has no handler.
	skipWasmExport = "//go:wasmexport functions can't switch goroutines under GOWASM=stackswitch yet"
}
