// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build wasm.stackswitch

package runtime

// wasmAbandonEvent is a no-op on wasip1, which has no js.FuncOf callbacks.
//
//go:nosplit
func wasmAbandonEvent(gp *g) {}
