// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ld

import (
	"cmd/internal/objabi"
	"cmd/link/internal/loader"
	"strings"
)

var arenaOffHooks = []traceOffHook{
	{"runtime.logosArenaReject", "runtime.arenaOffReject"},
	{"runtime.logosArenaFlushP", "runtime.arenaOffP"},
	{"runtime.logosArenaScanStack", "runtime.arenaOffScan"},
	{"runtime.logosRegionScan", "runtime.arenaOffScan"},
	{"runtime.logosRegionUnwind", "runtime.arenaOffUnwind"},
	{"runtime.logosArenaPark", "runtime.arenaOffG"},
	{"runtime.logosArenaExit", "runtime.arenaOffG"},
}

var arenaOffControls = []string{
	"runtime.logosArenaAlloc",
	"runtime.logosArenaAllocScan",
	"runtime.logosArenaMakeSlice",
	"runtime.logosArenaSave",
	"runtime.logosArenaRestore",
	"runtime.logosArenaMarkSave",
	"runtime.logosArenaMarkRestore",
	"runtime.logosArenaRetSet",
	"runtime.logosArenaRetTake",
	"runtime.logosArenaPush",
	"runtime.logosRegionOpen",
	"runtime.logosRegionClose",
	"runtime.logosRegionBump",
	"runtime.logosRegionAllocNoscan",
	"runtime.logosRegionAllocScan",
	"runtime.logosRegionMakeSliceNoscan",
	"runtime.logosRegionMakeSliceScan",
	"runtime.logosRegionGrowSliceNoscan",
	"runtime.logosRegionGrowSliceScan",
	"runtime.logosRegionBytes",
}

var profOffHooks = []traceOffHook{
	{"runtime.mProf_NextCycle", "runtime.profOffVoid"},
	{"runtime.mProf_Flush", "runtime.profOffVoid"},
	{"runtime.mProf_PostSweep", "runtime.profOffVoid"},
	{"runtime.mProf_Malloc", "runtime.profOffMalloc"},
	{"runtime.mProf_Free", "runtime.profOffFree"},
	{"runtime.blockevent", "runtime.profOffEvent"},
	{"runtime.mutexevent", "runtime.profOffEvent"},
	{"runtime.tryRecordGoroutineProfile", "runtime.profOffGoroutine"},
	{"runtime.tryRecordGoroutineProfileWB", "runtime.profOffG"},
}

var profOffAnchors = []string{
	"runtime/pprof..inittask",
	"net/http/pprof..inittask",
	"runtime/metrics..inittask",
}

var profOffControls = []string{
	"runtime.MemProfile",
	"runtime.BlockProfile",
	"runtime.MutexProfile",
	"runtime.GoroutineProfile",
	"runtime.ThreadCreateProfile",
	"runtime.SetBlockProfileRate",
	"runtime.SetMutexProfileFraction",
	"runtime.SetCPUProfileRate",
	"runtime.CPUProfile",
	"runtime/debug.WriteHeapDump",
	"runtime.dumpmemprof",
	"runtime.iterate_memprof",
	"runtime.goroutineProfileWithLabels",
	"runtime.pprof_goroutineProfileWithLabels",
	"runtime.goroutineLeakProfileWithLabels",
	"runtime.pprof_goroutineLeakProfileWithLabels",
	"runtime.pprof_memProfileInternal",
	"runtime.pprof_blockProfileInternal",
	"runtime.pprof_mutexProfileInternal",
	"runtime.pprof_threadCreateInternal",
	"runtime.pprof_fpunwindExpand",
}

func buildHookPlan(ldr *loader.Loader, hooks []traceOffHook, anchors []string) *traceOffPlan {
	for _, a := range anchors {
		if ldr.Lookup(a, 0) != 0 || ldr.Lookup(a, abiInternalVer) != 0 {
			return nil
		}
	}
	plan := &traceOffPlan{stubs: make(map[loader.Sym]loader.Sym)}
	for _, h := range hooks {
		for _, version := range []int{0, abiInternalVer} {
			hook := ldr.Lookup(h.hook, version)
			if hook == 0 {
				continue
			}
			stub := ldr.Lookup(h.stub, version)
			if stub == 0 {
				stub = ldr.Lookup(h.stub, 0)
			}
			if stub == 0 {
				return nil
			}
			plan.stubs[hook] = stub
		}
	}
	if len(plan.stubs) == 0 {
		return nil
	}
	for i, n := 1, ldr.NSym(); i < n; i++ {
		s := loader.Sym(i)
		if !ldr.SymType(s).IsText() {
			continue
		}
		relocs := ldr.Relocs(s)
		for ri := 0; ri < relocs.Count(); ri++ {
			r := relocs.At(ri)
			if !r.Type().IsDirectCall() {
				continue
			}
			stub, isHook := plan.stubs[r.Sym()]
			if !isHook {
				continue
			}
			pkg := ldr.SymPkg(s)
			if pkg == "" {
				pkg, _, _ = strings.Cut(ldr.SymName(s), ".")
			}
			if pkg != "runtime" {
				return nil
			}
			if !r.Weak() && stub != 0 {
				plan.calls = append(plan.calls, traceOffCall{src: s, idx: ri, hook: r.Sym()})
			}
		}
	}
	return plan
}

func (d *deadcodePass) deferWasmSubsystems() {
	if d.ctxt.HeadType != objabi.Hjs && d.ctxt.HeadType != objabi.Hwasip1 {
		return
	}
	d.arenaOff = buildHookPlan(d.ldr, arenaOffHooks, nil)
	d.profOff = buildHookPlan(d.ldr, profOffHooks, profOffAnchors)
}

func (d *deadcodePass) isDeferredWasmHook(s loader.Sym) bool {
	if d.traceOff != nil {
		if _, ok := d.traceOff.stubs[s]; ok {
			return true
		}
	}
	if d.arenaOff != nil {
		if _, ok := d.arenaOff.stubs[s]; ok {
			return true
		}
	}
	if d.profOff != nil {
		if _, ok := d.profOff.stubs[s]; ok {
			return true
		}
	}
	return false
}

func hasAnyReachable(ldr *loader.Loader, names []string) bool {
	for _, name := range names {
		for _, version := range []int{0, abiInternalVer} {
			if s := ldr.Lookup(name, version); s != 0 && ldr.AttrReachable(s) {
				return true
			}
		}
	}
	return false
}

func (d *deadcodePass) applyHookPlan(plan *traceOffPlan, controls []string) {
	if plan == nil {
		return
	}
	ldr := d.ldr
	if hasAnyReachable(ldr, controls) {
		for _, call := range plan.calls {
			if ldr.AttrReachable(call.src) {
				d.mark(call.hook, call.src)
			}
		}
		return
	}
	var src loader.Sym
	var su *loader.SymbolBuilder
	for _, call := range plan.calls {
		if src != call.src {
			src = call.src
			su = ldr.MakeSymbolUpdater(src)
		}
		stub := plan.stubs[call.hook]
		su.SetRelocSym(call.idx, stub)
		if ldr.AttrReachable(src) {
			d.mark(stub, src)
		}
	}
}

func (d *deadcodePass) resolveWasmSubsystems() {
	if d.arenaOff != nil {
		plan := d.arenaOff
		d.arenaOff = nil
		d.applyHookPlan(plan, arenaOffControls)
	}
	if d.profOff != nil {
		plan := d.profOff
		d.profOff = nil
		d.applyHookPlan(plan, profOffControls)
	}
}
