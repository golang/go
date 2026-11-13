// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build wasm.stackswitch

package runtime

// wasmAbandonEvent pops the event of a js.FuncOf callback whose host level
// is being abandoned (see wasmHostLevel): handleEvent, which ran on gp, will
// never return to pop it.
//
//go:nosplit
func wasmAbandonEvent(gp *g) {
	n := len(events)
	if n == 0 || events[n-1].returned || events[n-1].gp != gp {
		throw("wasm: abandoned callback is not the current event")
	}
	events[n-1] = nil
	events = events[:n-1]
}
