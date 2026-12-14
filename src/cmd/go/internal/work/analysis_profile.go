// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package work

// This file defines the output of the (undocumented) go test flag
// -debug-vetprofile, which profiles go test's analysis.
// Each analysis tool process writes a CPU profile and a JSON stats
// file (see [protocol.Stats]) to a fresh directory, DIR.
// After the build, PrintAnalysisProfile prints the table of analyzer
// names, then aggregates the stats files and
// prints a summary of the most expensive phases, analyzers, and
// packages.
// Packages whose analysis results are all cached are not analyzed,
// and thus not profiled; as with a build, use -a to measure the full cost.
//
// The numbers are nondeterministic, so none of them may be stored in
// the build cache or affect any cache key; and the summary is printed
// once, outside any cached output.

import (
	"cmp"
	"encoding/json"
	"fmt"
	"internal/analysis/gotestchecker/protocol"
	"io"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"text/tabwriter"
	"time"
)

// An analysisCost is the total cost of an analyzer, phase, or package.
type analysisCost struct {
	Name     string        // phase, analyzer label, package ID, or "package analyzer"
	CPU      time.Duration // sampled CPU time
	FactsCPU time.Duration // portion of CPU spent decoding and encoding facts (analyzers only)
	Wall     time.Duration // wall time (summed over packages)

	protocol.FactStats // (analyzers only) summed over packages
}

// analysisProfileSummary is the summary of the stats files.
type analysisProfileSummary struct {
	Packages  int                // number of profiled tool processes
	Reported  int                // number of those that reported diagnostics of some pass (root packages; others are dependencies)
	Cached    int                // number of packages not analyzed (so not profiled) because all their results were cached
	FactStats protocol.FactStats // fact statistics, over all analyzers
	CPU       time.Duration      // total sampled CPU time
	Phases    []*analysisCost    // by phase, in decreasing order of CPU
	Analyzer  []*analysisCost    // by analyzer, in decreasing order of CPU
	Package   []*analysisCost    // by package, in decreasing order of CPU
	Blocked   []*analysisCost    // (package analyzer) whose wall time greatly exceeds CPU time
}

// PrintAnalysisProfile prints the profile of go test's analysis: the
// table of analyzer names (static information, from the planner),
// followed by a summary of the stats files in dir, written by the
// analysis tool processes of go test -debug-vetprofile.
func (b *Builder) PrintAnalysisProfile(w io.Writer, dir string) error {
	if b.analysis.plan == nil {
		// No analysis ran (e.g. -vet=off), or the tool or
		// metadata query failed (reported elsewhere).
		fmt.Fprintf(w, "vet profile: no analyzer metadata\n")
		return nil
	}
	labels := b.analyzerLabels()
	b.printAnalyzerNames(w, labels)
	return printAnalysisSummary(w, dir, labels, int(b.analysis.cached.Load()))
}

// printAnalyzerNames prints a table of the analyzers linked into the
// tool, giving for each its display label and its Run function (by
// run-time symbol name), which distinguishes analyzers of the same
// name by different authors, and defines the number of each ambiguous
// label (see [analyzerLabels]). It then lists the fact types that
// package fob cannot encode, if any.
func (b *Builder) printAnalyzerNames(w io.Writer, labels []string) {
	if len(labels) == 0 {
		return
	}
	indexes := make([]int, len(labels))
	for i := range indexes {
		indexes[i] = i
	}
	slices.SortFunc(indexes, func(x, y int) int { return strings.Compare(labels[x], labels[y]) })
	fmt.Fprintf(w, "vet profile: analyzers:\n")
	tw := tabwriter.NewWriter(w, 0, 8, 2, ' ', 0)
	for _, h := range indexes {
		fmt.Fprintf(tw, "  %s\t%s\n", labels[h], b.analysis.plan.analyzers[h].RunFunc)
	}
	tw.Flush()

	// List the fact types that fall back to gob (typically few or none).
	header := false
	for _, h := range indexes {
		for _, gf := range b.analysis.plan.analyzers[h].GobFacts {
			if !header {
				fmt.Fprintf(w, "vet profile: gob-encoded fact types (slower, larger, nondeterministic):\n")
				header = true
			}
			fmt.Fprintf(w, "  %s: %s\n", labels[h], gf)
		}
	}
}

// printAnalysisSummary summarizes the stats files in dir, written by
// the analysis tool processes of go test -debug-vetprofile. Analyzers
// are identified by index in the stats, and by label in the
// display. cached is the number of packages not analyzed because all
// their results were cached.
func printAnalysisSummary(w io.Writer, dir string, labels []string, cached int) error {
	files, err := filepath.Glob(filepath.Join(dir, "*.stats.json"))
	if err != nil {
		return err
	}
	sum := analysisProfileSummary{Cached: cached}
	var (
		phases    = make(map[string]*analysisCost)
		analyzers = make(map[string]*analysisCost)
	)
	add := func(m map[string]*analysisCost, name string, cpu, wall time.Duration) *analysisCost {
		c := m[name]
		if c == nil {
			c = &analysisCost{Name: name}
			m[name] = c
		}
		c.CPU += cpu
		c.Wall += wall
		return c
	}
	for _, file := range files {
		data, err := os.ReadFile(file)
		if err != nil {
			return err
		}
		stats := new(protocol.Stats)
		if err := json.Unmarshal(data, stats); err != nil {
			return fmt.Errorf("%s: %v", file, err)
		}
		sum.Packages++
		if stats.Reported {
			sum.Reported++
		}
		sum.CPU += stats.CPU
		var pkgWall time.Duration
		for _, seg := range stats.Segments {
			add(phases, seg.Phase, seg.CPU, seg.Wall)
			pkgWall += seg.Wall
			if seg.Analyzer >= 0 {
				c := add(analyzers, labels[seg.Analyzer], seg.CPU, seg.Wall)
				if seg.Phase == "facts" {
					c.FactsCPU += seg.CPU
					c.FactStats.Add(seg.FactStats)
					sum.FactStats.Add(seg.FactStats)
				}
			}
			if seg.Phase == "run" {
				// A Run function whose wall time greatly exceeds
				// its CPU time may be blocked (e.g. on I/O).
				// (Contention also inflates wall time, hence
				// the generous thresholds.)
				if seg.Wall > 100*time.Millisecond && seg.Wall > 10*seg.CPU {
					sum.Blocked = append(sum.Blocked, &analysisCost{
						Name: stats.ID + " " + labels[seg.Analyzer],
						CPU:  seg.CPU,
						Wall: seg.Wall,
					})
				}
			}
		}
		sum.Package = append(sum.Package, &analysisCost{
			Name: stats.ID,
			CPU:  stats.CPU,
			Wall: pkgWall,
		})
	}
	// cachedNote describes the packages that were not profiled.
	cachedNote := ""
	if cached > 0 {
		cachedNote = fmt.Sprintf("cached: %d packages not analyzed; use -a to profile them", cached)
	}
	if sum.Packages == 0 {
		fmt.Fprintf(w, "vet profile: no packages were analyzed\n")
		if cachedNote != "" {
			fmt.Fprintf(w, "  %s\n", cachedNote)
		}
		return nil
	}

	// Sort deterministically: by decreasing cost, then by name.
	byCPU := func(x, y *analysisCost) int {
		if c := cmp.Compare(y.CPU, x.CPU); c != 0 {
			return c
		}
		return cmp.Compare(x.Name, y.Name)
	}
	byWall := func(x, y *analysisCost) int {
		if c := cmp.Compare(y.Wall, x.Wall); c != 0 {
			return c
		}
		return cmp.Compare(x.Name, y.Name)
	}
	sum.Phases = slices.SortedFunc(maps.Values(phases), byCPU)
	sum.Analyzer = slices.SortedFunc(maps.Values(analyzers), byCPU)
	slices.SortFunc(sum.Package, byCPU)
	slices.SortFunc(sum.Blocked, byWall)

	// Print the summary.
	ms := func(d time.Duration) time.Duration { return d.Round(time.Millisecond) }
	fmt.Fprintf(w, "vet profile: %d packages analyzed (%d vetted, %d dependencies), total CPU %v (sampled)\n",
		sum.Packages, sum.Reported, sum.Packages-sum.Reported, ms(sum.CPU))
	if cachedNote != "" {
		fmt.Fprintf(w, "  %s\n", cachedNote)
	}
	fmt.Fprintf(w, "  by phase:")
	for _, c := range sum.Phases {
		fmt.Fprintf(w, " %s %v;", c.Name, ms(c.CPU))
	}
	fmt.Fprintln(w)
	if fs := sum.FactStats; fs.Facts+fs.DepFacts > 0 {
		fmt.Fprintf(w, "  facts: %d exported (%d own, %d re-exported about dependencies), %s written; %d decoded (%d discarded), %s read\n",
			fs.Facts+fs.DepFacts, fs.Facts, fs.DepFacts, fs.FactBytesOut,
			fs.FactsIn, fs.FactsDropped, fs.FactBytesIn)
	}
	const top = 10
	// table prints the first rows of costs (those with nonzero
	// CPU, unless wall) as a table with the given column headings,
	// using row to format each row.
	table := func(title string, costs []*analysisCost, wall bool, headings string, row func(c *analysisCost) string) {
		var rows []string
		for _, c := range costs[:min(top, len(costs))] {
			if c.CPU == 0 && !wall {
				break // sorted, so the rest are zero too
			}
			rows = append(rows, row(c))
		}
		if len(rows) == 0 {
			return
		}
		fmt.Fprintf(w, "  %s:\n", title)
		tw := tabwriter.NewWriter(w, 0, 8, 2, ' ', 0)
		fmt.Fprintf(tw, "    %s\n", headings)
		for _, r := range rows {
			fmt.Fprintf(tw, "    %s\n", r)
		}
		tw.Flush()
	}
	// The columns of the analyzer table, summed over packages, are:
	//   - ANALYZER: the analyzer's label (see [analyzerLabels]);
	//   - CPU: CPU time of its Run function and its facts;
	//   - RUN: CPU time of its Run function;
	//   - FACTS: CPU time spent decoding and encoding its facts;
	//   - OWN: number of facts exported about the package itself;
	//   - RE-EXPORTED: number of facts re-exported about its dependencies;
	//   - WRITTEN: encoded size of the facts written;
	//   - DECODED: number of facts of direct imports decoded;
	//   - DISCARDED: number of those discarded (package or object not in the unit);
	//   - READ: encoded size of the facts of direct imports read;
	//   - FILES: number of pass files of direct imports read;
	//   - EMPTY: number of those with no facts (and no failure).
	// The fact columns are "-" for an analyzer that uses no facts.
	table("top analyzers by CPU", sum.Analyzer, false,
		"ANALYZER\tCPU\tRUN\tFACTS\tOWN\tRE-EXPORTED\tWRITTEN\tDECODED\tDISCARDED\tREAD\tFILES\tEMPTY",
		func(c *analysisCost) string {
			if c.FactsCPU == 0 && c.Facts+c.DepFacts+c.FactsIn == 0 {
				return fmt.Sprintf("%s\t%v\t%v\t-\t-\t-\t-\t-\t-\t-\t-\t-", c.Name, ms(c.CPU), ms(c.CPU))
			}
			return fmt.Sprintf("%s\t%v\t%v\t%v\t%d\t%d\t%s\t%d\t%d\t%s\t%d\t%d",
				c.Name, ms(c.CPU), ms(c.CPU-c.FactsCPU), ms(c.FactsCPU),
				c.Facts, c.DepFacts, c.FactBytesOut,
				c.FactsIn, c.FactsDropped, c.FactBytesIn,
				c.FactFilesIn, c.FactFilesNil)
		})
	table("top packages by CPU", sum.Package, false,
		"PACKAGE\tCPU",
		func(c *analysisCost) string { return fmt.Sprintf("%s\t%v", c.Name, ms(c.CPU)) })
	table("possibly blocked (wall time greatly exceeds CPU)", sum.Blocked, true,
		"PACKAGE ANALYZER\tWALL\tCPU",
		func(c *analysisCost) string { return fmt.Sprintf("%s\t%v\t%v", c.Name, ms(c.Wall), ms(c.CPU)) })
	fmt.Fprintf(w, "  profiles: %s\n", dir)
	fmt.Fprintf(w, "    view all:       go tool pprof -http=: %s\n", filepath.Join(dir, "*.pprof"))
	fmt.Fprintf(w, "    one analyzer:   go tool pprof -http=: -tagfocus=name=NAME %s\n", filepath.Join(dir, "*.pprof"))
	return nil
}
