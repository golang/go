// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build ignore

package main

import (
	"cmd/compile/internal/types2/internal/contraire"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"maps"
	"os"
	"runtime"
	"slices"
	"time"
)

var (
	// ============================= Driver Flags =============================

	// (Optional) Sets the number of workers that will generate programs in
	// parallel; each worker gets a process.
	workers = flag.Int("workers", runtime.GOMAXPROCS(0), "number of worker processes")

	// (Optional) Sets the CPU time a worker may consume without making
	// progress before the driver assumes it to be hanging.
	timeout = flag.Duration("timeout", 100*time.Millisecond, "worker CPU time progress timeout")

	// ============================= Shared Flags =============================

	// (Optional) Sets the number of programs to generate.
	//
	// To a driver, this means the sum of programs across all workers.
	// To a worker, this means the number of programs for this worker.
	trials = flag.Int("trials", 1_000_000, "number of trials to run")

	// (Optional) Sets the configuration controlling program generation
	// parameters.
	cfgPath = flag.String("cfg", "", "path to config JSON file")

	// (Optional) Write output to a file; otherwise print a summary.
	outPath = flag.String("out", "", "path to output JSON file")

	// ============================= Worker Flags =============================

	// Instructs the binary to execute in worker mode. If true, trials, outPath,
	// and lockPath are required.
	worker   = flag.Bool("worker", false, "run in worker mode")
	lockPath = flag.String("lock", "", "path to lock file")
)

func main() {
	log.SetFlags(0)
	log.SetPrefix("contraire: ")

	flag.Parse()

	if *worker {
		if err := contraire.RunWorker(*trials, *cfgPath, *outPath, *lockPath); err != nil {
			log.Fatal(err)
		}
		return
	}

	// Forward binary to workers.
	exe, err := os.Executable()
	if err != nil {
		log.Fatalf("couldn't find executable: %v", err)
	}

	// Load config (if provided).
	var cfg *contraire.Config
	if *cfgPath != "" {
		data, err := os.ReadFile(*cfgPath)
		if err != nil {
			log.Fatalf("couldn't read config %q: %v", *cfgPath, err)
		}
		cfg = new(contraire.Config)
		if err := json.Unmarshal(data, cfg); err != nil {
			log.Fatalf("couldn't decode config %q: %v", *cfgPath, err)
		}
	}

	out, err := contraire.RunDriver(exe, os.TempDir(), *trials, *workers, *timeout, cfg)
	if err != nil {
		log.Fatal(err)
	}

	// Write output (if provided).
	if *outPath != "" {
		data, err := json.MarshalIndent(out, "", "\t")
		if err != nil {
			log.Fatalf("couldn't encode output: %v", err)
		}
		data = append(data, '\n')
		if err := os.WriteFile(*outPath, data, 0644); err != nil {
			log.Fatalf("couldn't write output to %q: %v", *outPath, err)
		}
	} else {
		fmt.Printf("trials:       %d\n", out.TrialsDone)
		fmt.Printf("parse errors: %d\n", out.ParseErrors)
		fmt.Printf("type errors:  %d\n", out.TypeErrors)
		fmt.Printf("successes:    %d\n", out.Successes)
		if out.Panic != nil {
			fmt.Printf("panic:\n%s\n", out.Panic.Source)
		}
		if out.Crash != nil {
			fmt.Printf("crash:\n%s\n", out.Crash.Source)
		}
		if out.Hang != nil {
			fmt.Printf("hang:\n%s\n", out.Hang.Source)
		}
		for _, id := range slices.Sorted(maps.Keys(out.Invariants)) {
			fmt.Printf("invariant %s:\n%s\n", id, out.Invariants[id].Source)
		}
	}
}
