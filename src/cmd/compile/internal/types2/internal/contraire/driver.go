// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build darwin || linux

package contraire

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"
)

// RunDriver manages workers that generate and type-check programs. It returns a
// summary of the workers' outputs (or an error).
func RunDriver(workerExe, workDir string, trials, workers int, timeout time.Duration, cfg *Config) (*Output, error) {
	if trials < 1 {
		return nil, errors.New("trials must be positive")
	}
	if workers < 1 {
		return nil, errors.New("workers must be positive")
	}
	workers = min(workers, trials)
	if timeout < 1 {
		return nil, errors.New("timeout must be positive")
	}

	// Recreate the driver directory in case a prior run didn't exit cleanly.
	driverDir := filepath.Join(workDir, "contraire")
	if err := recreateDir(driverDir); err != nil {
		return nil, err
	}

	// Forward config to workers if provided.
	var cfgPath string
	if cfg != nil {
		data, err := json.Marshal(cfg)
		if err != nil {
			return nil, fmt.Errorf("couldn't encode config: %v", err)
		}
		cfgPath = filepath.Join(driverDir, "cfg.json")
		if err := os.WriteFile(cfgPath, data, 0644); err != nil {
			return nil, fmt.Errorf("couldn't write config to %q: %v", cfgPath, err)
		}
	}

	// Create workers and assign initial shards to them.
	active := make(map[int]*worker, workers)
	for i := range workers {
		active[i] = newWorker(i, driverDir, workerExe)
	}
	shardSize := trials / workers
	remainder := trials % workers
	for i, w := range active {
		trials := shardSize
		if i < remainder {
			trials++
		}
		if err := w.newShard(trials, cfgPath); err != nil {
			return nil, err
		}
	}

	// Monitor workers and reassign shards as-needed.
	ticker := time.NewTicker(timeout)
	defer ticker.Stop()

	acc := &Output{Invariants: make(map[string]*ScoredProg)}
	for len(active) > 0 {
		<-ticker.C
		for i, w := range active {
			out, err := w.poll(timeout)
			if err != nil {
				return nil, err
			}
			if out != nil {
				acc.merge(out)
				trialsLeft := w.shard.size - out.TrialsDone
				if trialsLeft == 0 {
					delete(active, i)
				} else {
					if err := w.newShard(trialsLeft, cfgPath); err != nil {
						return nil, err
					}
				}
			}
		}
	}
	return acc, nil
}

type worker struct {
	id        int    // set in newWorker
	driverDir string // set in newWorker
	workerExe string // set in newWorker
	outPath   string // set in initDir
	lockPath  string // set in initDir
	shard     *shard // set in newShard
}

func newWorker(id int, driverDir, workerExe string) *worker {
	return &worker{id: id, driverDir: driverDir, workerExe: workerExe}
}

func (w *worker) initDir() error {
	workerDir := filepath.Join(w.driverDir, fmt.Sprintf("w-%d", w.id))
	if err := recreateDir(workerDir); err != nil {
		return err
	}
	w.outPath = filepath.Join(workerDir, "out.json")
	data, err := json.Marshal(&Output{})
	if err != nil {
		return fmt.Errorf("couldn't encode output: %v", err)
	}
	if err := os.WriteFile(w.outPath, data, 0644); err != nil {
		return fmt.Errorf("couldn't write output to %q: %v", w.outPath, err)
	}
	w.lockPath = filepath.Join(workerDir, "out.lock")
	if err := os.WriteFile(w.lockPath, nil, 0644); err != nil {
		return fmt.Errorf("couldn't create lock file %q: %v", w.lockPath, err)
	}
	return nil
}

type shard struct {
	*worker
	size            int          // immutable
	proc            *os.Process  // immutable
	done            <-chan error // immutable
	trialsDone      int          // mutable
	lastProgressCPU time.Duration
}

func (w *worker) newShard(trials int, cfgPath string) error {
	if err := w.initDir(); err != nil {
		return err
	}
	args := []string{
		"-worker",
		"-trials", strconv.Itoa(trials),
		"-out", w.outPath,
		"-lock", w.lockPath,
	}
	if cfgPath != "" {
		args = append(args, "-cfg", cfgPath)
	}
	cmd := exec.Command(w.workerExe, args...)
	if err := cmd.Start(); err != nil {
		return fmt.Errorf("couldn't start process: %v", err)
	}
	done := make(chan error, 1)
	go func() {
		done <- cmd.Wait()
	}()
	w.shard = &shard{
		worker:     w,
		size:       trials,
		proc:       cmd.Process,
		done:       done,
		trialsDone: -1, // Ensure the first trial gets the full deadline.
	}
	return nil
}

type shardState int

const (
	shardRunning shardState = iota
	shardDone
	shardCrashed
	shardHanging
)

func (w *worker) poll(timeout time.Duration) (*Output, error) {
	state, out, err := w.shard.poll(timeout)
	if err != nil {
		return nil, err
	}
	switch state {
	case shardRunning:
		return nil, nil
	case shardDone:
		// nothing to do
	case shardCrashed:
		out.TrialsDone++
		out.Crash = out.Next
		out.Next = nil
	case shardHanging:
		out.TrialsDone++
		out.Hang = out.Next
		out.Next = nil
	}
	return out, nil
}

func (s *shard) poll(timeout time.Duration) (shardState, *Output, error) {
	f, err := os.Open(s.lockPath)
	if err != nil {
		return 0, nil, fmt.Errorf("couldn't open lock file %q: %v", s.lockPath, err)
	}
	defer f.Close()
	if err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX); err != nil {
		return 0, nil, fmt.Errorf("couldn't acquire lock file %q: %v", s.lockPath, err)
	}
	defer syscall.Flock(int(f.Fd()), syscall.LOCK_UN)
	// Read the worker's output and check for completion.
	data, err := os.ReadFile(s.outPath)
	if err != nil {
		return 0, nil, fmt.Errorf("couldn't read output %q: %v", s.outPath, err)
	}
	out := &Output{}
	if err := json.Unmarshal(data, out); err != nil {
		return 0, nil, fmt.Errorf("couldn't decode output %q: %v", s.outPath, err)
	}
	if out.TrialsDone == s.size {
		return shardDone, out, nil
	}
	// If we're still in the startup phase, make sure it's alive.
	if out.Next == nil {
		select {
		case err := <-s.done:
			return 0, nil, fmt.Errorf("worker crashed during startup: %v", err)
		default:
			return shardRunning, nil, nil
		}
	}
	// Measure the worker's actual CPU time. A worker that has been
	// descheduled for most of a polling interval may not have had a chance
	// to complete another trial.
	cpuTime, err := processCPUTime(s.proc.Pid)
	select {
	case <-s.done:
		return shardCrashed, out, nil
	default:
	}
	if errors.Is(err, os.ErrProcessDone) {
		// The process disappeared before cmd.Wait reported its exit.
		return shardRunning, nil, nil
	}
	if err != nil {
		return 0, nil, err
	}
	if out.TrialsDone > s.trialsDone {
		s.trialsDone = out.TrialsDone
		s.lastProgressCPU = cpuTime
		return shardRunning, nil, nil
	}
	if cpuTime-s.lastProgressCPU < timeout {
		return shardRunning, nil, nil
	}
	// The worker consumed its CPU budget without making progress.
	select {
	case <-s.done:
		return shardCrashed, out, nil
	default:
		s.proc.Signal(syscall.SIGQUIT)
		<-s.done
		return shardHanging, out, nil
	}
}

// processCPUTime returns the accumulated user and system CPU time of a
// Darwin process. ps formats the time in minutes, seconds, and hundredths
// of a second (e.g. 3:12.34).
func processCPUTime(pid int) (time.Duration, error) {
	data, err := exec.Command("/bin/ps", "-p", strconv.Itoa(pid), "-o", "time=").Output()
	if err != nil {
		var exitErr *exec.ExitError
		if errors.As(err, &exitErr) && exitErr.ExitCode() == 1 && len(data) == 0 && len(exitErr.Stderr) == 0 {
			return 0, os.ErrProcessDone
		}
		return 0, fmt.Errorf("couldn't read CPU time of process %d: %w", pid, err)
	}
	minutes, seconds, ok := strings.Cut(strings.TrimSpace(string(data)), ":")
	if !ok {
		return 0, fmt.Errorf("unexpected CPU time for process %d: %q", pid, data)
	}
	d, err := time.ParseDuration(minutes + "m" + seconds + "s")
	if err != nil {
		return 0, fmt.Errorf("couldn't parse CPU time of process %d: %w", pid, err)
	}
	return d, nil
}

func recreateDir(dir string) error {
	if err := os.RemoveAll(dir); err != nil {
		return fmt.Errorf("couldn't delete directory %q: %v", dir, err)
	}
	if err := os.Mkdir(dir, 0755); err != nil {
		return fmt.Errorf("couldn't create directory %q: %v", dir, err)
	}
	return nil
}
