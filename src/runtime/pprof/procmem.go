// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package pprof

import (
	"errors"
	"fmt"
	"internal/profilerecord"
	"io"
	"math/bits"
	"runtime"
	"slices"
)

// procmemVirtualFrame is a virtual frame name used in the procmem profile to represent
// memory categories. The bracketed names cannot collide with real Go function names.
type procmemVirtualFrame string

const (
	procmemFrameGoMemory         procmemVirtualFrame = "[Go Memory]"
	procmemFrameNonGoMemory      procmemVirtualFrame = "[Non-Go Memory]"
	procmemFrameFileShared       procmemVirtualFrame = "[File & Shared]"
	procmemFrameAnonymous        procmemVirtualFrame = "[Anonymous]"
	procmemFrameStacks           procmemVirtualFrame = "[Stacks]"
	procmemFrameGoroutineStacks  procmemVirtualFrame = "[Goroutine Stacks]"
	procmemFrameOSStacks         procmemVirtualFrame = "[OS Stacks]"
	procmemFrameRuntime          procmemVirtualFrame = "[Runtime]"
	procmemFrameMetadata         procmemVirtualFrame = "[Metadata]"
	procmemFrameMSpan            procmemVirtualFrame = "[MSpan]"
	procmemFrameInUseMSpans      procmemVirtualFrame = "[In-Use MSpans]"
	procmemFrameFreeMSpans       procmemVirtualFrame = "[Free MSpans]"
	procmemFrameMCache           procmemVirtualFrame = "[MCache]"
	procmemFrameInUseMCaches     procmemVirtualFrame = "[In-Use MCaches]"
	procmemFrameFreeMCaches      procmemVirtualFrame = "[Free MCaches]"
	procmemFrameOtherMetadata    procmemVirtualFrame = "[Other Metadata]"
	procmemFrameProfilingBuckets procmemVirtualFrame = "[Profiling Buckets]"
	procmemFrameOtherRuntime     procmemVirtualFrame = "[Other Runtime]"
	procmemFrameHeap             procmemVirtualFrame = "[Heap]"
	procmemFrameLiveHeap         procmemVirtualFrame = "[Live Heap]"
	procmemFrameDeadHeap         procmemVirtualFrame = "[Dead Heap]"
	procmemFrameUnusedHeap       procmemVirtualFrame = "[Unused Heap]"
	procmemFrameFreeHeap         procmemVirtualFrame = "[Free Heap]"
)

var procmemProfile = &Profile{
	name:  "procmem",
	count: countProcmem,
	write: writeProcmem,
}

func countProcmem() int { return 0 }

func writeProcmem(w io.Writer, debug int) error {
	if debug != 0 {
		return fmt.Errorf("procmem profile: only debug=0 is supported")
	}
	if !pprof_procmemProfileEnabled() {
		return errors.New("procmem profile: disabled by GODEBUG=procmemprofile=0")
	}
	p, metrics := readMemProfileWithMetrics()
	if err := validateProcmemMetrics(&metrics); err != nil {
		return fmt.Errorf("procmem profile: %w", err)
	}
	return writeProcmemProto(w, p, int64(runtime.MemProfileRate), &metrics)
}

func readMemProfileWithMetrics() ([]profilerecord.MemProfileRecord, profilerecord.MemProfileMetrics) {
	var p []profilerecord.MemProfileRecord
	var metrics profilerecord.MemProfileMetrics
	n, ok := pprof_memProfileInternalMetrics(nil, true, nil)
	for {
		p = make([]profilerecord.MemProfileRecord, n+50)
		n, ok = pprof_memProfileInternalMetrics(p, true, &metrics)
		if ok {
			return p[:n], metrics
		}
	}
}

func validateProcmemMetrics(m *profilerecord.MemProfileMetrics) error {
	leafSum := m.MemoryClassesHeapStacks + m.MemoryClassesOSStacks +
		m.MemoryClassesMetadataMSpanInuse + m.MemoryClassesMetadataMSpanFree +
		m.MemoryClassesMetadataMCacheInuse + m.MemoryClassesMetadataMCacheFree +
		m.MemoryClassesMetadataOther + m.MemoryClassesProfilingBuckets + m.MemoryClassesOther +
		m.MemoryClassesHeapFree + m.MemoryClassesHeapObjects + m.MemoryClassesHeapUnused +
		m.MemoryClassesHeapReleased
	if leafSum != m.MemoryClassesTotal {
		return fmt.Errorf("memory/classes leaf sum (%d) != total (%d)", leafSum, m.MemoryClassesTotal)
	}
	heapTotal := m.MemoryClassesHeapFree + m.MemoryClassesHeapObjects + m.MemoryClassesHeapUnused
	if m.HeapLive > heapTotal {
		return fmt.Errorf("heap live (%d) > heap total (%d)", m.HeapLive, heapTotal)
	}
	return nil
}

func writeProcmemProto(w io.Writer, p []profilerecord.MemProfileRecord, rate int64, m *profilerecord.MemProfileMetrics) error {
	b := newProfileBuilder(w)
	b.pbValueType(tagProfile_PeriodType, "space", "bytes")
	b.pb.int64Opt(tagProfile_Period, 1)
	b.pbValueType(tagProfile_SampleType, "procmem_space", "bytes")

	type heapWeights struct {
		live, dead int64
	}
	weights := make([]heapWeights, len(p))
	var liveWeightTotal, deadWeightTotal int64
	for i, r := range p {
		_, weights[i].live = scaleHeapSample(r.InUseObjects(), r.ObjectSize, rate)
		_, weights[i].dead = scaleHeapSample(r.FreedLastGC, r.ObjectSize, rate)
		if weights[i].live > 0 {
			liveWeightTotal += weights[i].live
		}
		if weights[i].dead > 0 {
			deadWeightTotal += weights[i].dead
		}
	}

	frames := []procmemVirtualFrame{
		procmemFrameGoMemory, procmemFrameNonGoMemory, procmemFrameFileShared, procmemFrameAnonymous,
		procmemFrameStacks, procmemFrameGoroutineStacks, procmemFrameOSStacks,
		procmemFrameRuntime, procmemFrameMetadata,
		procmemFrameMSpan, procmemFrameInUseMSpans, procmemFrameFreeMSpans,
		procmemFrameMCache, procmemFrameInUseMCaches, procmemFrameFreeMCaches,
		procmemFrameOtherMetadata, procmemFrameProfilingBuckets, procmemFrameOtherRuntime,
		procmemFrameHeap, procmemFrameLiveHeap, procmemFrameDeadHeap, procmemFrameUnusedHeap, procmemFrameFreeHeap,
	}
	vLoc := make(map[procmemVirtualFrame]uint64, len(frames))
	for _, frame := range frames {
		name := string(frame)
		funcID := b.reserveFuncID()
		fStart := b.pb.startMessage()
		b.pb.uint64Opt(tagFunction_ID, funcID)
		b.pb.int64Opt(tagFunction_Name, b.stringIndex(name))
		b.pb.int64Opt(tagFunction_SystemName, b.stringIndex(name))
		b.pb.int64Opt(tagFunction_Filename, b.stringIndex("[procmem profile]"))
		b.pb.endMessage(tagProfile_Function, fStart)
		locID := b.reserveLocID()
		lStart := b.pb.startMessage()
		b.pb.uint64Opt(tagLocation_ID, locID)
		b.pbLine(tagLocation_Line, funcID, 0)
		b.pb.endMessage(tagProfile_Location, lStart)
		vLoc[frame] = locID
	}

	var sampleLocs []uint64
	emitSample := func(value int64, vpath []procmemVirtualFrame, realLocs []uint64, size int64) {
		if value == 0 {
			return
		}
		sampleLocs = append(sampleLocs[:0], realLocs...)
		for _, v := range slices.Backward(vpath) {
			sampleLocs = append(sampleLocs, vLoc[v])
		}
		var labels func()
		if size > 0 {
			labels = func() { b.pbLabel(tagSample_Label, "bytes", "", size) }
		}
		// pbSample encodes the locations before returning, so the slice can be reused.
		b.pbSample([]int64{value}, sampleLocs, labels)
	}

	fixed := []struct {
		value uint64
		path  []procmemVirtualFrame
	}{
		{m.MemoryClassesHeapStacks, []procmemVirtualFrame{procmemFrameGoMemory, procmemFrameStacks, procmemFrameGoroutineStacks}},
		{m.MemoryClassesOSStacks, []procmemVirtualFrame{procmemFrameGoMemory, procmemFrameStacks, procmemFrameOSStacks}},
		{m.MemoryClassesMetadataMSpanInuse, []procmemVirtualFrame{procmemFrameGoMemory, procmemFrameRuntime, procmemFrameMetadata, procmemFrameMSpan, procmemFrameInUseMSpans}},
		{m.MemoryClassesMetadataMSpanFree, []procmemVirtualFrame{procmemFrameGoMemory, procmemFrameRuntime, procmemFrameMetadata, procmemFrameMSpan, procmemFrameFreeMSpans}},
		{m.MemoryClassesMetadataMCacheInuse, []procmemVirtualFrame{procmemFrameGoMemory, procmemFrameRuntime, procmemFrameMetadata, procmemFrameMCache, procmemFrameInUseMCaches}},
		{m.MemoryClassesMetadataMCacheFree, []procmemVirtualFrame{procmemFrameGoMemory, procmemFrameRuntime, procmemFrameMetadata, procmemFrameMCache, procmemFrameFreeMCaches}},
		{m.MemoryClassesMetadataOther, []procmemVirtualFrame{procmemFrameGoMemory, procmemFrameRuntime, procmemFrameMetadata, procmemFrameOtherMetadata}},
		{m.MemoryClassesProfilingBuckets, []procmemVirtualFrame{procmemFrameGoMemory, procmemFrameRuntime, procmemFrameProfilingBuckets}},
		{m.MemoryClassesOther, []procmemVirtualFrame{procmemFrameGoMemory, procmemFrameRuntime, procmemFrameOtherRuntime}},
	}
	for _, f := range fixed {
		emitSample(int64(f.value), f.path, nil, 0)
	}

	livePath := []procmemVirtualFrame{procmemFrameGoMemory, procmemFrameHeap, procmemFrameLiveHeap}
	deadPath := []procmemVirtualFrame{procmemFrameGoMemory, procmemFrameHeap, procmemFrameDeadHeap}
	goMemory := m.MemoryClassesTotal - m.MemoryClassesHeapReleased
	heapLive := int64(m.HeapLive)
	if heapLive == 0 {
		// TODO: this is a kludge. The metrics behind m.HeapLive aren't
		// updated until mark termination, so they'll be zero if we
		// haven't seen one yet. Use the profiler's own estimate of the
		// live heap here. Since m.HeapLive won't be included in
		// goMemory, but live heap allocations will likely contribute to
		// total RSS, add our estimation here to avoid double-counting
		// the live heap size in the samples we emit and in the non-Go
		// memory estimation.
		heapLive = liveWeightTotal
		goMemory += uint64(heapLive)
	}
	heapDead := max(int64(m.MemoryClassesHeapObjects)-heapLive, 0)
	if liveWeightTotal == 0 {
		emitSample(heapLive, livePath, nil, 0)
	}
	if deadWeightTotal == 0 {
		emitSample(heapDead, deadPath, nil, 0)
	}

	emitSample(int64(m.MemoryClassesHeapUnused), []procmemVirtualFrame{procmemFrameGoMemory, procmemFrameHeap, procmemFrameUnusedHeap}, nil, 0)
	emitSample(int64(m.MemoryClassesHeapFree), []procmemVirtualFrame{procmemFrameGoMemory, procmemFrameHeap, procmemFrameFreeHeap}, nil, 0)

	// Distribute each heap total in proportion to the sampled weights.
	// In words: The sampled values sum to W, and we want to scale them to
	// sum to W'. We could just multiply every value by (W'/W). But we want
	// to end up with an integer and can come up short of W' after rounding.
	// Instead, if we say S_N is the sum of the first N values's weights,
	// then we assign value N a new weight
	//     floor(S_N * W' / W) - floor(S_{N-1} * W' / W)
	// Note that if we drop the "floor"s in the expression we get exactly the
	// weight we want for value N if we allowed fractional values.
	// Since X - floor(X) is less than one, the absolute difference between
	// the weight we assign and the ideal weight is at most one for each value.
	// The last weight we assign is floor(W * W' / W) - floor(S_{N-1} * W' / W),
	// or W' - floor(S_{N-1} * W' / W). Working backwards we see that the total
	// weight assigned is W'.
	var liveCumWeight, deadCumWeight, liveAssigned, deadAssigned int64
	var realLocs []uint64
	for i, w := range weights {
		var liveValue, deadValue int64
		if w.live > 0 {
			liveCumWeight += w.live
			target := scaleHeapWeight(heapLive, liveCumWeight, liveWeightTotal)
			liveValue = target - liveAssigned
			liveAssigned = target
		}
		if w.dead > 0 {
			deadCumWeight += w.dead
			target := scaleHeapWeight(heapDead, deadCumWeight, deadWeightTotal)
			deadValue = target - deadAssigned
			deadAssigned = target
		}
		if liveValue == 0 && deadValue == 0 {
			continue
		}
		realLocs = b.appendLocsForStackWithoutRuntime(realLocs[:0], p[i].Stack)
		emitSample(liveValue, livePath, realLocs, p[i].ObjectSize)
		emitSample(deadValue, deadPath, realLocs, p[i].ObjectSize)
	}

	switch {
	case m.RSS == 0:
		b.pb.int64(tagProfile_Comment, b.stringIndex("RSS is unavailable on this system"))
	case m.RSSHasShared:
		// File-backed and shared memory pages are measured directly and
		// are never Go memory, so we always report them in full.
		// Anonymous non-Go memory is only an estimate: anonymous RSS
		// minus Go memory. Go memory includes memory the runtime has
		// mapped but that may not be resident, so the estimate can come
		// out negative. As in the RSS < goMemory case below, we leave a
		// comment rather than shrink measured values to fit RSS.
		emitSample(int64(m.RSSShared), []procmemVirtualFrame{procmemFrameNonGoMemory, procmemFrameFileShared}, nil, 0)
		if anon := m.RSS - m.RSSShared; anon >= goMemory {
			emitSample(int64(anon-goMemory), []procmemVirtualFrame{procmemFrameNonGoMemory, procmemFrameAnonymous}, nil, 0)
		} else {
			b.pb.int64(tagProfile_Comment, b.stringIndex(fmt.Sprintf("Some Go Memory is not resident: Go Memory (%d bytes) > Anonymous RSS (%d bytes). Anonymous Non-Go Memory not shown.", goMemory, anon)))
		}
	case m.RSS < goMemory:
		b.pb.int64(tagProfile_Comment, b.stringIndex(fmt.Sprintf("Some Go Memory is not resident: Go Memory (%d bytes) > RSS (%d bytes). Non-Go Memory not shown.", goMemory, m.RSS)))
	default:
		emitSample(int64(m.RSS-goMemory), []procmemVirtualFrame{procmemFrameNonGoMemory}, nil, 0)
	}
	return b.build()
}

// scaleHeapWeight returns floor(total * weight / weightTotal) using a 128-bit
// product to avoid overflow. It requires total >= 0, 0 <= weight <= weightTotal,
// and weightTotal > 0. The quotient is at most total, so it fits in int64.
func scaleHeapWeight(total, weight, weightTotal int64) int64 {
	hi, lo := bits.Mul64(uint64(total), uint64(weight))
	q, _ := bits.Div64(hi, lo, uint64(weightTotal))
	return int64(q)
}
