// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build (wasm && wasm.stackswitch) || (wasm32 && wasm32.stackswitch)

// Continuation table for WebAssembly stack switching (GOWASM=stackswitch).
//
// With stack switching, a g's WebAssembly execution stack is a continuation,
// a reference of type (ref null $cont). Reference values are opaque and
// cannot be stored in linear memory, so they cannot live in a g. Instead the
// linker declares a continuation table, wasm table wasmContTable, and each
// live g whose goroutine has started owns one slot of it, recorded in
// g.wasmCont.index. A slot holds the g's suspended continuation, or null if
// it has none: the slot is new, or wasm_resume has taken the continuation
// out to resume it.
//
// When a goroutine exits, its frames are abandoned and its continuation
// stays suspended. It goes to a pool of continuations (wasmContFree), and
// the next goroutine that needs one, on any g, takes it from there and
// unwinds the dead frames to wasm_goentry, which starts the new goroutine
// on the same Wasm stack. So the number of continuations ever created stays
// close to the peak number of goroutines that have begun executing and not
// yet exited, not the number of g's, which can be far larger (a program may
// start many goroutines before any of them runs). That matters because each
// continuation holds an engine stack, which costs far more than a
// goroutine's starting Go stack, and engines can hold only so many.
// Continuations are never finished; like the g's, they live as long as the
// program.
//
// Index 0 means no slot, and slot 0 is unused. m0.g0 never has one: it has
// no continuation, and its code runs on the Wasm stack of the goroutine that
// switched to it. Other g's get a slot lazily, when wasm_scheduler_loop first
// resumes them (see wasmContStart): the slot of the most recently pooled
// continuation, which comes with it, or a new one. A dead g pools its
// continuation together with its slot and goes back to index 0. So the table
// holds only unused slot 0, slots owned by live goroutines that have
// started, slots in the pool, and null slots reserved for nested host
// callbacks (see wasmHostEnter), not one per g. Slots are never freed.
//
// WebAssembly runs a single thread, so the allocation state below needs no locking.

package runtime

import "unsafe"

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

	// wasmExitTag is the Wasm tag index for $exit, which Throw and TryTable
	// use to unwind to wasm_host_loop (or wasm_export_run during startup)
	// and return to the host. It must match cmd/internal/obj/wasm.ExitTagIndex.
	// Assembly refers to it as $const_wasmExitTag.
	wasmExitTag = 1
)

// wasmContPerG is the per-g state of WebAssembly stack switching.
type wasmContPerG struct {
	// index is the g's slot in the continuation table, or 0 if it has
	// none: m0.g0, a dead g that pooled its slot, or a g whose goroutine
	// has not run yet (see wasmContStart). A g keeps its slot from its
	// goroutine's first resume until it pools the slot on exit (see
	// POOL_PUSH).
	index int32

	// exports is the number of active //go:wasmexport calls running on
	// this g (see wasm_export_call). The goroutine must not exit while it
	// is non-zero: the calls could not return, and wasm_goentry and
	// wasm_host_loop identify a call by its g, which a new goroutine may
	// reuse. mcall throws if the goroutine calls it to exit:
	// mcall(goexit0), from runtime.Goexit, or mcall(coroswitch_m) from
	// coroexit, for a coroutine. On other architectures, gdestroy, which
	// both reach, throws for a goroutine that exits in a call from C into
	// Go, which locks it to its thread (cgocallbackg).
	exports int32
}

var (
	// wasmContFree holds the slots that no g owns. The first
	// wasmContPooled hold reusable continuations (the pool) from dead
	// goroutines and ended host callbacks; the rest are null slots.
	// A dead g pools its continuation with its own slot (POOL_PUSH inserts
	// it at wasmContFree[wasmContPooled], moving any null slot there to the
	// end), and a goroutine's first resume takes the most recently pooled
	// slot (wasmContStart). For a nested host callback (where g's slot is
	// null because g runs on an outer continuation), wasm_resume decrements
	// wasmContPooled if non-zero, takes the continuation out of
	// wasmContFree[wasmContPooled] (leaving that pool slot null), and
	// resumes it. When the callback ends, wasm_host_loop moves its
	// continuation from g's slot into the null slot
	// wasmContFree[wasmContPooled] and increments wasmContPooled.
	//
	// Neither pooling path overflows. cap(wasmContFree) is at least the
	// number of assigned slots (see wasmContNext), and each assigned slot
	// is either a g's or in wasmContFree, so POOL_PUSH has room.
	// wasmHostEnter keeps at least d null slots in wasmContFree while host
	// level d >= 1 is active, one for each active level 1..d to pool its
	// continuation when it ends: wasm_resume pops only add null slots,
	// POOL_PUSH and wasmContStart leave the null-slot count unchanged, and
	// only wasm_host_loop's pooling takes one. wasmContFree's backing array
	// is not in the GC heap (see wasmContNext), and assembly reads its
	// pointer, length, and capacity (and updates its length).
	wasmContFree   []int32
	wasmContPooled int32

	// wasmContCreated counts the continuations wasm_resume has created.
	wasmContCreated int32
)

var (
	wasmContLast int32 // the highest slot assigned by wasmContNext so far
	wasmContSize int32 // the continuation table's size, as last read or grown
)

// wasmContStart gives g a slot when wasm_scheduler_loop is about to resume
// it with none (its goroutine has not run yet): the most recently pooled
// continuation's slot, which wasm_resume then resumes, or else a new, null
// slot, for which wasm_resume creates a continuation. It runs outside any
// goroutine's continuation, so it must not switch goroutines or allocate
// from the GC heap.
//
//go:nosplit
func wasmContStart() {
	gp := getg()
	if p := wasmContPooled - 1; p >= 0 {
		// Fill wasmContFree[p] with the last entry, so that the null
		// slots stay after the pooled ones.
		n := len(wasmContFree) - 1
		gp.wasmCont.index = wasmContFree[p]
		wasmContFree[p] = wasmContFree[n]
		wasmContFree = wasmContFree[:n]
		wasmContPooled = p
		return
	}
	// systemstack overwrites gp.sched, which wasm_goentry reads.
	pc, sp := gp.sched.pc, gp.sched.sp
	var slot int32
	systemstack(func() { slot = wasmContNext() })
	gp.sched.pc, gp.sched.sp = pc, sp
	gp.wasmCont.index = slot
}

// wasmContNext returns the next unused slot of the continuation table,
// growing the table if the slot does not fit. It keeps cap(wasmContFree) at
// least the number of assigned slots (wasmContLast), so that pooling never
// allocates. wasmContFree is allocated with persistentalloc, so that host
// calls into Go and goroutine starts can grow it without triggering a
// garbage collection. Old arrays are not freed.
func wasmContNext() int32 {
	slot := wasmContLast + 1
	if slot >= wasmContSize {
		wasmContGrow(slot)
	}
	if n := cap(wasmContFree); int(slot) > n {
		c := max(2*n, 64)
		p := persistentalloc(uintptr(c)*4, 4, &memstats.other_sys)
		s := unsafe.Slice((*int32)(p), c)
		wasmContFree = s[:copy(s, wasmContFree)]
	}
	wasmContLast = slot
	return slot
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

// Host calls into Go.
//
// The host may call back into Go while Go runs a //go:wasmimport function
// (including gojs imports such as syscall/js.valueCall), via a js.FuncOf
// callback (wasm_export_resume) or a //go:wasmexport function
// (wasm_export_call). Each such call runs a nested wasm_host_loop on a new
// host level, on top of the native frames of the host and of the
// continuation that called the import.

var (
	// wasmHostDepth is the number of host calls into Go in progress.
	// wasm_host_loop restores it on every exit.
	wasmHostDepth int32
)

// wasmHostEnter starts a new host call level. Called by wasm_host_loop
// outside any goroutine continuation, it must not grow gp's stack or switch
// goroutines. At level d >= 1, it ensures wasmContFree has at least d null
// slots, one for each active level 1..d to pool its continuation when it
// ends (see wasmContFree).
//
//go:nosplit
func wasmHostEnter() {
	d := wasmHostDepth
	if len(wasmContFree)-int(wasmContPooled) < int(d) {
		// Grow on g0: wasmHostEnter is nosplit and runs outside any
		// continuation. systemstack overwrites gp.sched, whose PC the
		// caller of wasm_host_loop has set.
		gp := getg()
		pc, sp := gp.sched.pc, gp.sched.sp
		systemstack(wasmHostGrow)
		gp.sched.pc, gp.sched.sp = pc, sp
	}
	wasmHostDepth = d + 1
}

// wasmHostGrow appends a null slot to wasmContFree so the level being
// entered has a slot to pool its continuation when it ends. It does not
// allocate from the GC heap.
func wasmHostGrow() {
	slot := wasmContNext()
	n := len(wasmContFree)
	wasmContFree = wasmContFree[:n+1]
	wasmContFree[n] = slot
}

// wasmExportStop is the PC_F (function index) of the //go:wasmexport wrapper
// whose call wasm_export_call is running, or -1 if none (or if it just
// returned). wasmExportG is the goroutine the host called in on, and
// wasmExportSP is its g.stack.hi minus the wrapper's SP at the call, which
// stays the same if the stack moves. wasm_goentry ends the export call when
// the exported function returns to that wrapper on that g at that SP.
//
// The SP offset alone does not identify the call: goroutines started the
// same way can enter export calls at the same offset. Together, g and the
// offset do: nested export calls on the same g have distinct offsets, a g
// is never freed (allgs keeps every g reachable), and a goroutine cannot
// exit while running an export call (see wasmContPerG.exports), so its g
// cannot be reused while the call is active.
var (
	wasmExportStop int32 = -1
	wasmExportSP   int32
	wasmExportG    guintptr
)

// Called from stackswitch_wasm.s.

// wasmBadReturn calls throw when a function returns normally to wasm_goentry
// with a return address other than the active //go:wasmexport wrapper or
// runtime.goexit+PCQuantum, unless a recovered panic restarted the goroutine
// mid-function and the return address is a resume point after a call.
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

// wasmHostBadReturn calls throw when a nested host call into Go ends on a
// goroutine other than the one the host called in on: another goroutine
// paused instead of the call returning.
//
//go:nosplit
func wasmHostBadReturn() {
	throw("wasm: host call into Go ended on another goroutine")
}

// wasmBadPool calls throw when POOL_PUSH or POOL_CHECK finds no room in
// wasmContFree, which wasmContNext and wasmHostEnter should make impossible.
//
//go:nosplit
func wasmBadPool() {
	throw("wasm: continuation pool overflow")
}

// wasmBadHostCall calls throw when a host callback enters Go while g is g0,
// which has no continuation (for example, from a host import called on the
// system stack).
//
//go:nosplit
func wasmBadHostCall() {
	throw("wasm: host called into Go while running on g0")
}

// wasmBadExportExit calls throw when a goroutine exits (runtime.Goexit, or a
// coroutine's exit) while running a //go:wasmexport call (see
// wasmContPerG.exports).
//
//go:nosplit
func wasmBadExportExit() {
	throw("wasm: goroutine exited during a //go:wasmexport call")
}

// wasmBadPause calls throw when RESUME_AFTER_G0 or RESUME_AFTER_MCALL sees
// PAUSE set on return from g0. Under GOWASM=stackswitch, runtime.exit throws
// $exit instead of setting PAUSE, and runtime.pause runs only on non-g0
// goroutines.
//
//go:nosplit
func wasmBadPause() {
	throw("wasm: pause called on g0")
}

// wasmBadExportReturn calls throw when a //go:wasmexport function returns to
// the wrapper of the active export call on another goroutine or at another
// SP, or to another wrapper while its goroutine runs an export call: an
// outer export call returned before an inner one.
//
//go:nosplit
func wasmBadExportReturn() {
	throw("wasm: out-of-order //go:wasmexport return")
}

// wasmBadUnwindStop calls throw when a recovered panic's unwinding stops in
// a frame that doesn't resume at the PC runtime.recovery recorded
// (wasmUnwindTarget).
//
//go:nosplit
func wasmBadUnwindStop() {
	throw("wasm: recovered panic unwound to the wrong frame")
}

// wasmBadUnwindOff calls throw when wasmUnwindOff is non-zero while dead
// frames unwind after a goroutine switch (see RESUME_AFTER_G0).
//
//go:nosplit
func wasmBadUnwindOff() {
	throw("wasm: goroutine switch during a recovered panic's unwinding")
}

// wasmUnwindOff is non-zero while a recovered panic unwinds the Wasm frames
// above the recovering frame: it is the recovering frame's offset below the
// top of its goroutine's stack (g.stack.hi minus the frame's SP), which does
// not change if the stack moves. RESUME_AFTER_G0 sets it (wasmPrepareUnwind)
// and returns 1, as gogo does, and each frame above the recovering one
// returns 1 in turn. Functions calling runtime.deferreturn (and
// runtime.Goexit) record their own offset after the prologue, and their
// unwind handler compares the two when a call returns 1 (see
// cmd/internal/obj/wasm.appendUnwindHandler): the recovering frame clears
// wasmUnwindOff via wasm_unwind_stop and runs its exit sequence
// (deferreturn, or wasmGoexitResume for runtime.Goexit). Unwinding
// costs no stack walk, and returning 1 is what a goroutine switch did before
// GOWASM=stackswitch, so every call already checks for it.
//
// The recovering frame may have no live Wasm frame on the continuation that
// unwinds: a host callback (JavaScript or //go:wasmexport) may have run above
// it, leaving it on an outer continuation below the host's frames. The
// unwinding then reaches wasm_goentry, which clears wasmUnwindOff and
// restarts the goroutine at g.sched.pc (the recovering frame's deferreturn or
// Goexit resume point), as the port without stack switching does. As on that
// port, the interrupted host call and the outer continuation's Wasm frames
// from the recovering frame up to the import stay live: if the host returned
// into that call, Go frames that have already run would run again, on a Go
// stack that may have been reused.
//
// wasmUnwindOff is 0 at all other times. Unwinds that are not a recovery (of
// dead frames after a goroutine switch, see RESUME_AFTER_G0, or to pause to
// the host) rely on it: an unwind handler returns 1 unless its non-zero
// FRAMEOFF equals wasmUnwindOff, so a stale non-zero wasmUnwindOff could
// match a live frame and run its exit sequence instead.
//
// It is 32 bits, as FRAMEOFF is: linear memory addresses fit in 32 bits.
var wasmUnwindOff uint32

// wasmUnwindTarget is the PC that runtime.recovery resumes at. It is valid
// only while wasmUnwindOff is non-zero; wasm_unwind_stop checks that the
// unwind handler's target PC equals it.
var wasmUnwindTarget uintptr

// wasmGoexitResume continues runtime.Goexit when a panic that one of the
// deferred calls it runs recovered would unwind past Goexit's frame:
// runtime.recovery stops there instead, leaves Goexit's _panic in
// getg()._panic, and resumes Goexit where its call to _panic.start returns,
// at the loop that runs the deferred calls. Under GOWASM=stackswitch, the
// unwind handler of Goexit calls wasmGoexitResume instead of re-entering
// Goexit's body (see cmd/internal/obj/wasm.appendUnwindHandler): it runs the
// rest of that loop, which ends the goroutine. It never returns.
func wasmGoexitResume() {
	p := getg()._panic
	if p == nil || !p.goexit {
		throw("wasm: Goexit resumed without its panic")
	}
	// The rest of Goexit's loop. Keep in sync with Goexit.
	for {
		fn, ok := p.nextDefer()
		if !ok {
			break
		}
		fn()
	}
	goexit1()
}

// wasmPrepareUnwind sets wasmUnwindOff and wasmUnwindTarget for an unwinding
// that resumes gp at targetPC in its frame at targetSP, after
// runtime.recovery.
//
// It runs on g0's stack (see RESUME_AFTER_G0), called from assembly.
func wasmPrepareUnwind(gp *g, targetSP, targetPC uintptr) {
	wasmUnwindOff = uint32(gp.stack.hi - targetSP)
	wasmUnwindTarget = targetPC
}
