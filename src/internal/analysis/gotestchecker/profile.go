// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package gotestchecker

// This file defines the profiling of the analysis of one package,
// enabled by the go command's (undocumented) go test -debug-vetprofile flag.
//
// The tool records a CPU profile of its own process, labeling each
// phase of the work (parsing, type checking, facts, and the Run
// function of each analyzer) using runtime/pprof.Do. The "analyzer"
// label is the analyzer's index in the metadata (see describe.go),
// which, unlike its Name, is unique; the "name" label is its Name,
// for the convenience of pprof users. At the end it
// parses its own profile, sums the CPU time of the samples by label,
// and writes a JSON stats file that also records the wall time of
// each phase. The go command aggregates the stats files of all
// packages into a summary.
//
// Labels (not stack frames) are used to attribute CPU time, since
// analyzers run concurrently, share helper functions, and may start
// goroutines of their own (which inherit the labels).
//
// Determinism: profiling must not affect the tool's outputs (types
// and pass files), which are cached and content-addressed; the stats
// and profile files are separate, and are never cached. Nor may it
// affect the tool binary: the profiling code is always present,
// enabled by the request.

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"go/analysis"
	"internal/analysis/gotestchecker/protocol"
	"internal/profile"
	"maps"
	"os"
	"runtime/pprof"
	"slices"
	"strconv"
	"sync"
	"time"
)

// Phases of the analysis of one package (values of the "phase" label).
const (
	phaseParse     = "parse"     // parsing Go files
	phaseTypecheck = "typecheck" // type checking (including reading export data of imports)
	phaseExport    = "export"    // writing export data
	phaseFacts     = "facts"     // decoding and encoding an analyzer's facts (see "analyzer" label)
	phaseRun       = "run"       // an analyzer's Run function (see "analyzer" label)
	phaseWrite     = "write"     // writing pass files
	phaseOther     = "other"     // unlabeled samples (mostly GC workers and the scheduler; also startup)
)

// A profiler records the costs of one tool process.
// A nil *profiler is valid and does nothing.
type profiler struct {
	areq *protocol.AnalyzeRequest
	buf  bytes.Buffer // CPU profile

	analyzers []*analysis.Analyzer // by index

	mu   sync.Mutex
	segs map[profKey]*protocol.Segment // wall time and fact statistics, by (phase, analyzer)
}

// A profKey identifies a phase, perhaps of one analyzer (else -1).
type profKey struct {
	phase    string
	analyzer int
}

// startProfiler starts profiling if the request asks for it,
// and returns nil otherwise.
func startProfiler(areq *protocol.AnalyzeRequest) (*profiler, error) {
	if areq.Profile == "" {
		return nil, nil
	}
	p := &profiler{areq: areq, segs: make(map[profKey]*protocol.Segment)}
	if err := pprof.StartCPUProfile(&p.buf); err != nil {
		return nil, err
	}
	return p, nil
}

// seg returns the segment for a phase, perhaps of one analyzer.
// Precondition: p.mu is held.
func (p *profiler) seg(phase string, analyzer int) *protocol.Segment {
	k := profKey{phase, analyzer}
	seg := p.segs[k]
	if seg == nil {
		seg = &protocol.Segment{Phase: phase, Analyzer: analyzer}
		p.segs[k] = seg
	}
	return seg
}

// setAnalyzers records the analyzers of the tool, in index order.
func (p *profiler) setAnalyzers(analyzers []*analysis.Analyzer) {
	if p == nil {
		return
	}
	p.analyzers = analyzers
}

// do calls f, labeling its CPU samples with the specified phase and
// analyzer (if not -1), and recording its wall time.
func (p *profiler) do(phase string, analyzer int, f func()) {
	if p == nil {
		f()
		return
	}
	labels := make([]string, 0, 6)
	labels = append(labels, "phase", phase)
	if analyzer >= 0 {
		labels = append(labels, "analyzer", strconv.Itoa(analyzer), "name", p.analyzers[analyzer].Name)
	}
	start := time.Now()
	pprof.Do(context.Background(), pprof.Labels(labels...), func(context.Context) { f() })
	d := time.Since(start)

	p.mu.Lock()
	p.seg(phase, analyzer).Wall += d
	p.mu.Unlock()
}

// addFacts adds to the fact statistics of an analyzer.
func (p *profiler) addFacts(analyzer int, stats protocol.FactStats) {
	if p == nil {
		return
	}
	p.mu.Lock()
	p.seg(phaseFacts, analyzer).FactStats.Add(stats)
	p.mu.Unlock()
}

// factsOut records the facts encoded by an analyzer.
func (p *profiler) factsOut(analyzer int, own, deps, bytes int) {
	p.addFacts(analyzer, protocol.FactStats{Facts: own, DepFacts: deps, FactBytesOut: protocol.Bytes(bytes)})
}

// factsIn records the total size of the facts of the direct imports
// decoded for an analyzer.
func (p *profiler) factsIn(analyzer int, bytes int) {
	p.addFacts(analyzer, protocol.FactStats{FactBytesIn: protocol.Bytes(bytes)})
}

// factPassFile records the reading of a pass file of a direct import
// for an analyzer, and whether it was empty (no facts, no failure,
// and not skipped).
func (p *profiler) factPassFile(analyzer int, empty bool) {
	stats := protocol.FactStats{FactFilesIn: 1}
	if empty {
		stats.FactFilesNil = 1
	}
	p.addFacts(analyzer, stats)
}

// factsDecoded records the number of fact records read for an
// analyzer, and the number of those discarded.
func (p *profiler) factsDecoded(analyzer int, records, discarded int) {
	p.addFacts(analyzer, protocol.FactStats{FactsIn: records, FactsDropped: discarded})
}

// doErr is like do, but returns the error result of f.
func (p *profiler) doErr(phase string, analyzer int, f func() error) (err error) {
	p.do(phase, analyzer, func() { err = f() })
	return err
}

// finish stops profiling, writes the profile, and writes the stats
// file, attributing CPU time to labels.
func (p *profiler) finish() error {
	if p == nil {
		return nil
	}
	pprof.StopCPUProfile()
	if err := os.WriteFile(p.areq.Profile+".pprof", p.buf.Bytes(), 0666); err != nil {
		return err
	}
	prof, err := profile.Parse(bytes.NewReader(p.buf.Bytes()))
	if err != nil {
		return fmt.Errorf("parsing own CPU profile: %v", err)
	}
	cpuIndex := slices.IndexFunc(prof.SampleType, func(vt *profile.ValueType) bool {
		return vt.Type == "cpu"
	})
	if cpuIndex < 0 {
		return fmt.Errorf("CPU profile has no cpu values")
	}

	stats := &protocol.Stats{
		ID:       p.areq.ID,
		Reported: len(p.areq.Report) > 0,
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	for _, s := range prof.Sample {
		v := time.Duration(s.Value[cpuIndex]) // ns
		stats.CPU += v
		phase := phaseOther
		if l := s.Label["phase"]; len(l) > 0 {
			phase = l[0]
		}
		analyzer := -1
		if l := s.Label["analyzer"]; len(l) > 0 {
			analyzer, _ = strconv.Atoi(l[0])
		}
		p.seg(phase, analyzer).CPU += v
	}
	stats.Segments = slices.SortedFunc(maps.Values(p.segs), func(x, y *protocol.Segment) int {
		if c := cmp.Compare(x.Phase, y.Phase); c != 0 {
			return c
		}
		return cmp.Compare(x.Analyzer, y.Analyzer)
	})
	data, err := json.MarshalIndent(stats, "", "\t")
	if err != nil {
		return err
	}
	return os.WriteFile(p.areq.Profile+".stats.json", data, 0666)
}
