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

import (
	"internal/abi"
	"internal/runtime/sys"
	"unsafe"
)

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
// with a return address other than runtime.goexit+PCQuantum or an active
// //go:wasmexport wrapper.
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

// wasmBadUnwind calls throw when a recovered panic's unwind reaches the
// continuation's root function (wasm_goentry).
//
//go:nosplit
func wasmBadUnwind() {
	throw("wasm: recovered panic unwound past its continuation")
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
// Every Go frame between the switch to g0 and the recovering frame has a live
// Wasm frame on the continuation that unwinds. Frames below a host call into
// Go are on an outer continuation: wasmPrepareUnwind leaves a recovery into
// one of them pending, and the unwinding starts on that continuation when the
// host returns (see wasmPendingAtImport). A goroutine's Wasm frames are
// otherwise only discarded when it pauses, at its entry function, which has
// no Go frames below it. So the unwinding always stops at the recovering
// frame; if it reached wasm_goentry, wasm_goentry would throw (wasmBadUnwind).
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

// Host levels and pending unwinds.
//
// Go runs //go:wasmimport functions (including gojs imports such as
// syscall/js.valueCall) on the calling goroutine's continuation, and the
// host may call back into Go before returning: a js.FuncOf callback
// (wasm_export_resume) or a //go:wasmexport function (wasm_export_call). Each
// such call runs a nested scheduler loop (wasm_host_loop) on a new host
// level, on top of the native frames of the host and of the continuation that
// called the import. A goroutine that called an import keeps running in
// callbacks on its own Go stack (above the import's frame in call order, at
// lower stack addresses), but on a separate continuation.
//
// When a panic in a callback is recovered by a frame below the import, that
// frame is on an outer continuation: no unwinding can reach it, because the
// host's frames are in between. Instead the recovery is left pending: the
// callback's continuation is abandoned (by suspending with PAUSE set, so that
// its host level's wasm_host_loop pools the continuation and returns to the
// host as if the callback had returned), and when the host returns from the
// import into the outer continuation, the import wrapper sees the pending
// recovery (wasmUnwindPending) and unwinds from there, where the recovering
// frame is live.
//
// The pending action is recorded in the host level whose import the host
// returns to: unwind on the level that holds the recovering frame, and
// abandon the levels between it and the callback. A level the host enters
// later (it calls back into Go again before returning, for example from a
// JavaScript finally block) starts with no action, so its imports continue
// normally, and a recovery in it leaves the outer levels' actions alone,
// unless it unwinds past them too.
//
// The host sees an abandoned call return normally: a js.FuncOf callback
// returns undefined, and a //go:wasmexport function returns zero. JavaScript
// code may still call back into Go before returning to the import, even
// though the Go frames between the import and the recovering frame have run
// their deferred calls. The abandoned continuation suspends and goes to the
// pool, like a dead goroutine's: whoever reuses it unwinds it to
// wasm_goentry.

// A wasmHostLevel records a host call into Go. gp and actionG are 0 once
// that goroutine has exited (see wasmHostGoexit).
type wasmHostLevel struct {
	gp     guintptr // the goroutine running when the host called in, or 0
	spOff  uintptr  // gp.stack.hi minus the SP the host expects back
	event  bool     // a js.FuncOf callback, whose wasmHandleEvent pushed an event
	export bool     // a //go:wasmexport call (wasm_export_call)

	// action is what to do when the host returns to this level's import,
	// which actionG called: wasmPendingUnwind to unwind to the recovering
	// frame, which runtime.recovery resumes at pc, with SP at
	// actionG.stack.hi-frameOff; wasmPendingThrowExit to abandon this level
	// too; or wasmPendingGoexit to unwind actionG's dead frames and exit it
	// again (wasmGoexit0). It is 0 if no action is pending here.
	action   int32
	actionG  guintptr
	pc       uintptr
	frameOff uintptr

	// saved is the open-coded defer state that runtime.recovery left in
	// actionG.param for the recovering frame's deferreturn, if hasSaved.
	// It is kept here until the unwinding starts, because a callback the
	// host makes before returning to the import runs on actionG and may
	// use gp.param.
	saved    savedOpenDeferState
	hasSaved bool
}

// Kinds of host calls into Go, stored in wasmHostKind.
const (
	wasmHostStart    = 0 // the program's start
	wasmHostCallback = 1 // a js.FuncOf callback
	wasmHostExport   = 2 // a //go:wasmexport function
)

var (
	// wasmHostLevels[0:wasmHostDepth] is the stack of active host calls;
	// level 0 is the outermost active call (wasm_export_run,
	// _rt0_wasm_wasip1, an async wasm_export_resume, or a top-level
	// //go:wasmexport call). Its backing array is not in the GC heap (see
	// wasmHostGrow).
	wasmHostLevels []wasmHostLevel

	// wasmHostKind is the kind of host call wasm_host_loop is entering. A
	// caller other than the program's start stores it before calling
	// wasm_host_loop, and wasmHostEnter resets it.
	wasmHostKind int32

	// wasmUnwindPending is the number of host levels with a pending
	// action. The import wrappers check it when the host returns.
	wasmUnwindPending int32

	// wasmUnwindAction tells the code that called wasmPrepareUnwind,
	// wasmPendingAtImport, or wasmHostGoexit what to do, with SP set to
	// wasmUnwindSP: return 1 to unwind (wasmPendingUnwind), or suspend with
	// PAUSE set and return 1 when reused (wasmPendingThrowExit), to abandon
	// this host level's continuation (a callback or //go:wasmexport call)
	// and return to the host. 0 means continue normally. Assembly reads
	// wasmUnwindSP with an I32Load, the low half on little-endian Wasm:
	// linear memory addresses fit in 32 bits.
	wasmUnwindAction int32
	wasmUnwindSP     uintptr
)

// Pending actions, for wasmHostLevel.action and wasmUnwindAction.
const (
	wasmPendingUnwind    = 1
	wasmPendingThrowExit = 2

	// wasmPendingGoexit is a level's action only: actionG exited in a
	// callback at the level above (see wasmHostGoexit).
	wasmPendingGoexit = 3
)

// wasmHostEnter records a new host level. It is called by wasm_host_loop,
// outside any goroutine continuation, with the SP at the host's call as its
// caller's SP, so it must not grow gp's stack or switch goroutines.
//
//go:nosplit
func wasmHostEnter() {
	d := wasmHostDepth
	gp := getg()
	if int(d) >= len(wasmHostLevels) || len(wasmContFree)-int(wasmContPooled) < int(d) {
		// Grow on g0: wasmHostEnter is nosplit and runs outside any
		// continuation. systemstack overwrites gp.sched, whose PC the
		// caller of wasm_host_loop has set.
		pc, sp := gp.sched.pc, gp.sched.sp
		systemstack(wasmHostGrow)
		gp.sched.pc, gp.sched.sp = pc, sp
	}
	l := &wasmHostLevels[d]
	if l.action != 0 {
		// A previous level d ended without returning to its import.
		wasmUnwindPending--
	}
	*l = wasmHostLevel{}
	l.gp.set(gp)
	if gp.stack.hi != 0 {
		l.spOff = gp.stack.hi - sys.GetCallerSP()
		if wasmHostKind == wasmHostExport {
			// The wrapper of a //go:wasmexport function pushed its
			// return address before calling wasm_export_call. The host
			// expects SP back above it, where the exported function's RET
			// would have left it.
			l.spOff -= 8
		}
	}
	l.event = wasmHostKind == wasmHostCallback
	l.export = wasmHostKind == wasmHostExport
	wasmHostKind = wasmHostStart
	wasmHostDepth = d + 1
}

// wasmHostGrow makes room for host level wasmHostDepth: a record in
// wasmHostLevels, and, at a level d >= 1, a d-th null slot in wasmContFree,
// so that the pool has room for the continuation of each active level d'
// in 1..d when it ends (see wasmContFree). Neither allocates from the GC
// heap.
func wasmHostGrow() {
	d := int(wasmHostDepth)
	if len(wasmContFree)-int(wasmContPooled) < d {
		slot := wasmContNext()
		n := len(wasmContFree)
		wasmContFree = wasmContFree[:n+1]
		wasmContFree[n] = slot
	}
	if n := len(wasmHostLevels); d >= n {
		c := max(2*n, 16)
		p := persistentalloc(uintptr(c)*unsafe.Sizeof(wasmHostLevel{}), 8, &memstats.other_sys)
		s := unsafe.Slice((*wasmHostLevel)(p), c)
		copy(s, wasmHostLevels)
		wasmHostLevels = s
	}
}

// wasmHostBoundary returns the SP the host expects back at nested host level
// d (d >= 1) if gp was running when the host called in, or 0.
//
//go:nosplit
func wasmHostBoundary(gp *g, d int32) uintptr {
	l := &wasmHostLevels[d]
	if d == 0 || l.gp.ptr() != gp || l.spOff == 0 {
		return 0
	}
	return gp.stack.hi - l.spOff
}

// wasmSetPending records a pending action for when the host returns to host
// level d's import, which gp called.
//
//go:nosplit
func wasmSetPending(d int32, gp *g, action int32) {
	l := &wasmHostLevels[d]
	if l.action == 0 {
		wasmUnwindPending++
	}
	l.action = action
	l.actionG.set(gp)
	l.hasSaved = false
}

// wasmAbandonLevel prepares to abandon the innermost host level, which gp
// entered: it pops the event if the level is a js.FuncOf callback, marks the
// call done (wasmExportStop = -1) if it is a //go:wasmexport call, so that
// wasm_export_call returns instead of trapping, and sets wasmUnwindSP and
// wasmUnwindAction (wasmPendingThrowExit) for assembly to restore SP and
// suspend.
//
//go:nosplit
func wasmAbandonLevel(gp *g) {
	d := wasmHostDepth - 1
	l := &wasmHostLevels[d]
	b := wasmHostBoundary(gp, d)
	if b == 0 {
		throw("wasm: cannot abandon a host call into Go made by another goroutine")
	}
	if l.event {
		wasmAbandonEvent(gp)
	}
	if l.export {
		wasmExportStop = -1
	}
	wasmUnwindSP = b
	wasmUnwindAction = wasmPendingThrowExit
}

// wasmPendingAtImport is called by wasmImportPending, for the wrapper of a
// host import, when the host returns from it while an action is pending at
// some level. If one is pending at this import's level, it consumes it: it
// sets up the unwinding to the recovering frame (or, for wasmPendingGoexit,
// of gp's dead frames to wasmGoexit0) on this level's continuation, or
// abandons this level too. Otherwise it sets wasmUnwindAction to 0, and the
// import continues normally.
//
// It must not be preempted while a recovery is pending, so it is nosplit.
//
//go:nosplit
func wasmPendingAtImport() {
	l := &wasmHostLevels[wasmHostDepth-1]
	action := l.action
	if action == 0 {
		wasmUnwindAction = 0
		return
	}
	// Consume the action first: a throw below prints through imports,
	// whose wrappers would see it again.
	l.action = 0
	wasmUnwindPending--
	gp := getg()
	if gp != l.actionG.ptr() {
		throw("wasm: another goroutine returned from a host call while a recovery across host calls was pending")
	}
	if action == wasmPendingThrowExit {
		wasmAbandonLevel(gp)
		return
	}
	if action == wasmPendingGoexit {
		// Unwind gp's dead frames to wasm_goentry, which restarts at
		// wasmGoexit0: gp exits again, at this level.
		gp.sched.pc = abi.FuncPCABI0(wasmGoexit0)
		wasmUnwindSP = sys.GetCallerSP()
		wasmUnwindAction = wasmPendingUnwind
		return
	}
	if l.hasSaved {
		// runtime.recovery checked that gp.param was nil, and nothing
		// on gp sets it between there and here (see wasmHostLevel.saved).
		gp.param = unsafe.Pointer(&l.saved)
	}
	wasmUnwindOff = uint32(l.frameOff)
	wasmUnwindTarget = l.pc
	wasmUnwindSP = gp.stack.hi - l.frameOff
	wasmUnwindAction = wasmPendingUnwind
}

// wasmHostGoexit is called by mcall (wasmMcallGoexit) when gp is about to
// exit (mcall(goexit0)) inside a host callback (wasmHostDepth > 1). If the
// host called in on gp at the innermost level d >= 1, for a js.FuncOf
// callback, gp's frames below the callback are dead too: it prepares to end
// the level, returning to the host as if the callback had returned
// (wasmUnwindAction = wasmPendingThrowExit, on which wasmMcallGoexit
// abandons the continuation), and leaves a wasmPendingGoexit action at
// level d-1, so that gp exits again (wasmGoexit0) when the host returns to
// its import. Otherwise it sets wasmUnwindAction to 0, and gp exits here:
// it clears gp from every level that gp entered or has an action at, as
// gdestroy clears a dead g's references, so that a goroutine that reuses
// gp's g cannot match them. Such levels sit below another goroutine's
// innermost level; their callbacks never return, as without stack
// switching, and an action at one of them throws if it is ever reached
// (see wasmPendingAtImport).
//
// It runs on gp's stack before mcall switches to g0, so it must not grow
// the stack or switch goroutines.
//
//go:nosplit
func wasmHostGoexit() {
	wasmUnwindAction = 0
	gp := getg()
	d := wasmHostDepth - 1
	if d < 1 || !wasmHostLevels[d].event || wasmHostBoundary(gp, d) == 0 {
		for k := int32(0); k <= d; k++ {
			l := &wasmHostLevels[k]
			if l.gp.ptr() == gp {
				l.gp = 0
			}
			if l.actionG.ptr() == gp {
				l.actionG = 0
			}
		}
		return
	}
	// Goexit's _panic is in a frame that is being abandoned, which a
	// callback the host makes on gp before returning to the import would
	// overwrite. gp has run all its deferred calls and needs no _panic.
	gp._panic = nil
	wasmSetPending(d-1, gp, wasmPendingGoexit)
	wasmAbandonLevel(gp)
}

// wasmMcallGoexit is called by mcall inside a host callback, and calls
// wasmHostGoexit if the goroutine is exiting. Implemented in
// stackswitch_wasm.s.
func wasmMcallGoexit()

// wasmGoexit0 ends a goroutine whose exit wasmHostGoexit delayed, at the
// level whose import the host returned to: it calls mcall(goexit0), which
// may delay it again, without running goexit1 a second time.
// Implemented in stackswitch_wasm.s.
func wasmGoexit0()

// wasmImportPending is called by the wrapper of a host import when the host
// returns while a recovery across host calls is pending (see
// wasmPendingAtImport). Implemented in stackswitch_wasm.s.
func wasmImportPending()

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

// wasmPrepareUnwind sets wasmUnwindOff, wasmUnwindTarget, wasmUnwindSP, and
// wasmUnwindAction for an unwind that resumes gp at targetPC in its frame at
// targetSP after runtime.recovery.
//
// If the recovering frame is on an outer continuation, below a host call
// into Go, it leaves the recovery pending instead (see wasmHostLevel), and
// has RESUME_AFTER_G0 suspend with PAUSE set to abandon the current
// continuation. That requires gp to have entered every host level it
// abandons: abandoning a level another goroutine entered would return from
// that goroutine's host call, so it is a fatal error.
//
// It runs on g0's stack (see RESUME_AFTER_G0), called from assembly.
func wasmPrepareUnwind(gp *g, targetSP, targetPC uintptr) {
	// Find the host level whose continuation holds the recovering frame:
	// walk down while targetSP is greater than gp's boundary SP for the
	// level (the frame is below the host's call into it).
	d := wasmHostDepth - 1
	level := d
	for {
		k := level // gp's innermost host level at or below level
		for k > 0 && wasmHostLevels[k].gp.ptr() != gp {
			k--
		}
		if b := wasmHostBoundary(gp, k); b == 0 || targetSP <= b {
			break
		}
		if k != level {
			throw("wasm: cannot recover a panic across a host call while another goroutine's host call into Go is active")
		}
		level--
	}
	if level == d {
		wasmUnwindOff = uint32(gp.stack.hi - targetSP)
		wasmUnwindTarget = targetPC
		wasmUnwindAction = wasmPendingUnwind
		wasmUnwindSP = targetSP
		return
	}
	// The recovering frame is on an outer continuation: unwind to it when
	// the host returns to level's import, and abandon the levels in
	// between. This replaces any recovery pending at those levels, whose
	// frames this one unwinds.
	for k := level + 1; k < d; k++ {
		wasmSetPending(k, gp, wasmPendingThrowExit)
	}
	wasmSetPending(level, gp, wasmPendingUnwind)
	l := &wasmHostLevels[level]
	l.pc = targetPC
	l.frameOff = gp.stack.hi - targetSP
	if gp.param != nil {
		// Open-coded defer state for the recovering frame's deferreturn
		// (see wasmHostLevel.saved).
		l.saved = *(*savedOpenDeferState)(gp.param)
		l.hasSaved = true
		gp.param = nil
	}
	wasmAbandonLevel(gp)
}
