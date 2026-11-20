// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build wasm.stackswitch

package runtime

import "internal/runtime/sys"

// wasmAbandonEvent pops the event of a js.FuncOf callback whose host level
// is being abandoned (see wasmHostLevel): wasmHandleEvent, which ran on gp,
// will never return to pop it.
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

// wasmHandleEvent is handleEvent under GOWASM=stackswitch, where
// wasm_export_resume runs it instead. Keep in sync with handleEvent. It
// copies handleEvent instead of calling it because
// pause(sys.GetCallerSP() - 16) assumes its caller is the entry frame.
//
// A callback nested in a call from Go to JavaScript (at host level 1 or
// deeper) returns to Go code that is still running, and runnable goroutines
// get to run from there. So if no later host call is still active, it pops
// its event and returns to JavaScript right after the handler, without
// waiting for every other goroutine to be idle. Only callbacks at host level
// 0, from the event loop, end an idle period.
func wasmHandleEvent() {
	depth := wasmHostDepth // 1 at host level 0; >1 when nested
	if depth <= 1 {
		sched.idleTime.Add(nanotime() - idleStart)
	}

	e := &event{
		gp:       getg(),
		returned: false,
	}
	events = append(events, e)

	if !eventHandler() {
		// If we did not handle a window event, the idle timeout was triggered, so we can clear it.
		clearIdleTimeout()
	}

	if depth > 1 && wasmHostDepth == depth {
		events[len(events)-1] = nil
		events = events[:len(events)-1]
		// pause pops 8 bytes on return and the host's next call pushes
		// an 8-byte return PC, so -16 makes that call look like it
		// comes from wasmHandleEvent's caller (see pause).
		pause(sys.GetCallerSP() - 16)
		return
	}

	// wait until all goroutines are idle
	e.returned = true
	gopark(nil, nil, waitReasonZero, traceBlockGeneric, 1)

	events[len(events)-1] = nil
	events = events[:len(events)-1]

	// return execution to JavaScript
	idleStart = nanotime()
	pause(sys.GetCallerSP() - 16) // -16: see above and pause.
}
