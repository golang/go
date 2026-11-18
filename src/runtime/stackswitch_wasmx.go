// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build (wasm && wasm.stackswitch) || (wasm32 && wasm32.stackswitch)

// Continuation table for WebAssembly stack switching (GOWASM=stackswitch).
//
// With stack switching, a g's WebAssembly execution stack is a continuation,
// a reference of type (ref null $cont). Reference values are opaque and
// cannot be stored in linear memory, so they cannot live in a g. Instead the
// linker declares a continuation table, wasm table wasmContTable, and every
// g owns one slot of it, recorded in g.wasmCont.index. A slot holds the g's
// suspended continuation, or null if it has none: the g has not started yet,
// or wasm_resume has taken the continuation out to resume it. (On js, a
// synchronous callback leaves its continuation in the slot of the g that
// called into JavaScript; see wasm_export_resume.)
//
// When a goroutine exits, its frames are abandoned and its continuation
// stays suspended in its g's slot. The next goroutine to run on that g
// resumes it and unwinds the dead frames to wasm_goentry, which starts the
// new goroutine on the same Wasm stack.
//
// m0.g0 has no continuation: its code runs on the Wasm stack of the
// goroutine that switched to it. m0.g0 is allocated statically rather than by
// malg, so its index is 0 and slot 0 is unused. malg gives every other g a
// slot of its own, starting at 1, which the g keeps permanently, including
// while the g is on a free list. Like the g's themselves, slots are never
// freed, so the table grows to the number of g's ever allocated.
//
// WebAssembly runs a single thread, so the allocation state below needs no locking.

package runtime

const (
	// wasmContTable is the index of the continuation table among the
	// module's wasm tables. It must match cmd/link/internal/wasm's
	// writeTableSec, which declares it with an initial size of
	// contTableInitialSize. Assembly refers to it as $const_wasmContTable.
	wasmContTable = 1

	// wasmYieldTag is the Wasm tag index for $yield, which Suspend and
	// Resume use to switch continuations. It must match
	// cmd/internal/obj/wasm.YieldTagIndex. Assembly refers to it as
	// $const_wasmYieldTag.
	wasmYieldTag = 0
)

// wasmContPerG is the per-g state of WebAssembly stack switching.
type wasmContPerG struct {
	// index is the g's slot in the continuation table, assigned by malg.
	// It is 0, an unused slot, for m0.g0.
	index int32
}

var (
	wasmContLast int32 // the highest slot assigned by wasmContAlloc so far
	wasmContSize int32 // the continuation table's size, as last read or grown
)

// wasmContAlloc gives gp, which malg just allocated, the next unused slot of
// the continuation table, growing the table if the slot does not fit.
func wasmContAlloc(gp *g) {
	slot := wasmContLast + 1
	if slot >= wasmContSize {
		wasmContGrow(slot)
	}
	wasmContLast = slot
	gp.wasmCont.index = slot
}

// wasmContGrow grows the continuation table so that it has slot n. It at
// least doubles the table and does not depend on the table's initial
// size, which the linker sets.
func wasmContGrow(n int32) {
	size := wasmContTableSize()
	if n >= size {
		delta := max(size, n+1-size)
		if wasmContTableGrow(delta) < 0 {
			throw("runtime: cannot grow WebAssembly continuation table")
		}
		size += delta
	}
	wasmContSize = size
}

// Implemented in stackswitch_wasm.s and stackswitch_wasm32.s.

// wasmContTableSize returns the size of the continuation table (table.size).
func wasmContTableSize() int32

// wasmContTableGrow appends delta null slots to the continuation table and
// returns its previous size, or -1 if it cannot grow (table.grow).
func wasmContTableGrow(delta int32) int32

// Called from stackswitch_wasm.s.

// wasmBadReturn calls throw when a function returns normally to wasm_goentry
// with a return address other than runtime.goexit+PCQuantum, unless a
// recovered panic restarted the goroutine mid-function and the return
// address is a resume point after a call.
//
//go:nosplit
func wasmBadReturn() {
	throw("wasm: unexpected return to wasm_goentry")
}

// wasmBadEntry calls throw when wasm_goentry sees a zero g.sched.pc or a
// non-zero PC_B (not a function entry).
//
//go:nosplit
func wasmBadEntry() {
	throw("wasm: goroutine start PC is not a function entry")
}

// wasmBadG calls throw when wasm_goentry runs with g == g.m.g0, which has no
// continuation.
//
//go:nosplit
func wasmBadG() {
	throw("wasm: wasm_goentry running on g0")
}

// wasmBadHostCall calls throw when a host callback enters Go while g is g0,
// which has no continuation (for example, from a host import called on the
// system stack).
//
//go:nosplit
func wasmBadHostCall() {
	throw("wasm: host called into Go while running on g0")
}
