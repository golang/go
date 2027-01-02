// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package gotestchecker

// Detection of non-hermetic analyzers (go test -debug-vethermetic).
//
// The results of analysis are cached (keyed by source files,
// dependencies' types and facts, and so on), so an analyzer must not
// read other files: a change to such a file would not invalidate the
// cached results. For example, an analyzer that searches the ancestor
// directories of a package, or the user's home directory, for a
// configuration file is non-hermetic.
//
// The [protocol.AnalyzeRequest.Hermetic] flag causes the tool to bracket the
// analysis phase with a logger (using the [testlog.SetLogger]
// mechanism) that observes file access via os.Open and os.Stat. This
// phase encompasses analysis proper as well as calls to user-defined
// Fact decoding/encoding methods.
//
// File accesses are audited and cause analysis of the package to fail
// unless the file is:
//
//   - one of the package's files (or its directory),
//     under its name as given or with symbolic links resolved;
//   - beneath [os.TempDir]; or
//   - an ancestor directory of one of the above, and is merely
//     statted (as by [filepath.EvalSymlinks]).
//
// Calls to os.Getenv (except of PWD and TMPDIR, as used by os.Getwd
// and os.TempDir) and os.Chdir are similarly disallowed.
//
// A disallowed access is blamed on the pass that made it, which
// fails, if the stack identifies it: the function called by
// [runPass] must be the Run function of exactly one analyzer.
// Otherwise (e.g. an access during the encoding or decoding of facts,
// by a goroutine started by an analyzer, or by an analyzer whose Run
// function is a method value, whose wrapper does not appear on the
// stack), the whole run of the tool fails. Either way, the message
// includes the stack, which shows the analyzer's code.
//
// Other accesses, from background goroutines, or that bypass the os
// package, are not reported, nor is os.Setenv; this is a means of
// detecting mistakes, not a sandbox.
//
// Accesses by the CPU profiler's goroutine (see profile.go) are the
// tool's own, not an analyzer's, and are ignored: on platforms other
// than Darwin and Windows, it reads /proc/self/maps and the mapped
// executables, and since it starts asynchronously, it may do so
// after the logger has been installed.

import (
	"fmt"
	"go/analysis"
	"internal/testlog"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"runtime/debug"
	"slices"
	"sync"
	"sync/atomic"

	"internal/analysis/gotestchecker/protocol"
)

// startHermetic installs and returns a logger that checks the file
// accesses of the specified analyzers, if the request asks for it.
// Otherwise it returns nil, a valid logger that reports nothing.
func startHermetic(areq *protocol.AnalyzeRequest, analyzers map[*analysis.Analyzer]bool) *hermeticLogger {
	if !areq.Hermetic {
		return nil
	}
	l := &hermeticLogger{
		allowed:   make(map[string]bool),
		ancestors: make(map[string]bool),
		runs:      make(map[uintptr][]*analysis.Analyzer),
		errs:      make(map[*analysis.Analyzer]error),
	}
	for a := range analyzers {
		pc := reflect.ValueOf(a.Run).Pointer()
		l.runs[pc] = append(l.runs[pc], a)
	}

	// The allowed files are the package's own files and the files
	// that the tool itself reads while the logger is active (the
	// facts of dependencies).
	allow := func(file string) {
		l.allowed[cleanAbs(file)] = true
	}
	for _, files := range areq.Facts {
		for _, file := range files {
			allow(file)
		}
	}

	// addAncestors records that dir (a clean absolute name)
	// and its ancestors may be stat'ed.
	addAncestors := func(dir string) {
		for !l.ancestors[dir] {
			l.ancestors[dir] = true
			parent := filepath.Dir(dir)
			if parent == dir {
				break // reached the root ("/", `C:\`, etc.)
			}
			dir = parent
		}
	}

	resolved := make(map[string]string) // memo of resolved directory names
	resolveDir := func(dir string) string {
		rdir, ok := resolved[dir]
		if !ok {
			rdir = evalSymlinks(dir)
			resolved[dir] = rdir
			addAncestors(dir)
			addAncestors(rdir)
		}
		return rdir
	}

	// The package's files and directory are allowed under their
	// given names as well as with the canonical name of their parent dir.
	// (The list of files should match the go test cache key.)
	for _, file := range slices.Concat(areq.GoFiles, areq.NonGoFiles, areq.IgnoredFiles, areq.ExtraInputs) {
		file = cleanAbs(file)
		allow(file)
		allow(filepath.Join(resolveDir(filepath.Dir(file)), filepath.Base(file)))
	}
	dir := cleanAbs(areq.Dir)
	allow(dir)
	allow(resolveDir(dir))

	// Temporary files are allowed, and the ancestors of the
	// temporary directory may be stat'ed.
	tmp := cleanAbs(os.TempDir())
	l.tmpDirs = []string{tmp, evalSymlinks(tmp)}
	for _, dir := range l.tmpDirs {
		addAncestors(dir)
	}

	testlog.SetLogger(l)
	return l
}

// passErr returns the error for the first disallowed access by the
// pass of analyzer a, if any. It is called after the pass returns.
func (l *hermeticLogger) passErr(a *analysis.Analyzer) error {
	if l == nil {
		return nil
	}
	l.errMu.Lock()
	defer l.errMu.Unlock()
	return l.errs[a]
}

// stop stops checking accesses, and returns the error for the first
// disallowed access that could not be blamed on a pass, if any.
func (l *hermeticLogger) stop() error {
	if l == nil {
		return nil
	}
	// Calling SetLogger(nil) would not prevent delayed events,
	// so we use an atomic flag to indicate the end.
	l.stopped.Store(true)

	l.errMu.Lock()
	defer l.errMu.Unlock()
	return l.err
}

// A hermeticLogger observes the file accesses of analyzers.
type hermeticLogger struct {
	allowed   map[string]bool                  // files that may be accessed (clean absolute names)
	ancestors map[string]bool                  // directories that may be stat'ed (clean absolute names)
	tmpDirs   []string                         // temporary directory, as given and resolved
	runs      map[uintptr][]*analysis.Analyzer // entry PC of Run function -> analyzers
	stopped   atomic.Bool                      // accesses are no longer checked (see stop)

	errMu sync.Mutex
	errs  map[*analysis.Analyzer]error // first disallowed access by each pass, if any
	err   error                        // first disallowed access not blamed on a pass, if any
}

var _ testlog.Interface = (*hermeticLogger)(nil)

func (l *hermeticLogger) Open(name string) { l.checkFile(name, false) }
func (l *hermeticLogger) Stat(name string) { l.checkFile(name, true) }

func (l *hermeticLogger) Getenv(key string) {
	switch key {
	case "PWD", "TMPDIR":
		// Read by os.Getwd and os.TempDir (on some platforms),
		// which are permitted (see top of file).
		return
	}
	l.report("analyzer behavior must not depend on arbitrary environment variables, such as " + key)
}

func (l *hermeticLogger) Chdir(string) {
	l.report("analyzers must not change the working directory")
}

// cleanAbs returns the clean absolute form of name. (Unlike joining
// the working directory to a name that is not [filepath.IsAbs],
// [filepath.Abs] correctly handles names such as \x and C:x on
// Windows, which are neither absolute nor relative.)
func cleanAbs(name string) string {
	if abs, err := filepath.Abs(name); err == nil {
		return abs // (already clean)
	}
	return filepath.Clean(name)
}

// evalSymlinks returns the clean absolute name of the file, with
// symbolic links resolved, or the name itself if that fails.
func evalSymlinks(name string) string {
	if resolved, err := filepath.EvalSymlinks(name); err == nil {
		return cleanAbs(resolved)
	}
	return name
}

func (l *hermeticLogger) checkFile(name string, stat bool) {
	if l.stopped.Load() {
		return // stop has been called
	}

	name = cleanAbs(name)
	if l.allowed[name] ||
		stat && l.ancestors[name] ||
		slices.ContainsFunc(l.tmpDirs, func(dir string) bool { return inDir(name, dir) }) {
		return
	}

	l.report("analyzers must not access files other than their inputs, such as " + name)
}

// report records a disallowed access, described by msg.
func (l *hermeticLogger) report(msg string) {
	if l.stopped.Load() {
		return // stop has been called
	}
	if onProfilerGoroutine() {
		return // the tool's own access (see top of file)
	}

	err := fmt.Errorf("%s (use -debug-vethermetic=false to skip check)\n%s",
		msg, trimStack(debug.Stack(), runPass))
	a := l.culprit()

	l.errMu.Lock()
	defer l.errMu.Unlock()
	if a != nil {
		if l.errs[a] == nil {
			l.errs[a] = err
		}
	} else if l.err == nil {
		l.err = err
	}
}

// inDir reports whether file is dir or is beneath it.
func inDir(file, dir string) bool {
	rel, err := filepath.Rel(dir, file)
	return err == nil && filepath.IsLocal(rel)
}

// culprit returns the analyzer whose pass made the current file
// access, or nil if it cannot be identified (e.g. because the
// function called by runPass is not the Run function of exactly one
// analyzer, or the call occurs in a background goroutine).
func (l *hermeticLogger) culprit() *analysis.Analyzer {
	// Get the whole stack: runPass is near the bottom.
	pcs := callers()

	// Walk the stack looking for the Analyzer.Run function
	// called directly by the runPass wrapper.
	var (
		runPassEntry = reflect.ValueOf(runPass).Pointer()
		frames       = runtime.CallersFrames(pcs)
		callee       uintptr // entry PC of current frame's function
	)
	for {
		frame, more := frames.Next()
		if frame.Entry == runPassEntry {
			if as := l.runs[callee]; len(as) == 1 {
				return as[0] // unique analyzer
			}
			return nil // Run is shared, or is a wrapper (not on the stack)
		}
		if !more {
			return nil // not beneath runPass
		}
		callee = frame.Entry
	}
}

// callers returns the PCs of the whole stack of the calling
// goroutine, excluding callers itself.
func callers() []uintptr {
	pcs := make([]uintptr, 64)
	for {
		n := runtime.Callers(2, pcs) // skip Callers and callers
		if n < len(pcs) {
			return pcs[:n]
		}
		pcs = make([]uintptr, 2*len(pcs))
	}
}

// onProfilerGoroutine reports whether the calling goroutine is the
// CPU profile writer started by [pprof.StartCPUProfile] (see
// profile.go). Its accesses are the tool's own, not an analyzer's,
// but it starts asynchronously and so may make them (e.g. reading
// /proc/self/maps on Linux) after the logger has been installed.
func onProfilerGoroutine() bool {
	// The writer function is the goroutine's entry point, so it
	// is at the bottom of the stack. (It is unexported, so we
	// must identify it by name.)
	const profileWriter = "runtime/pprof.profileWriter"
	frames := runtime.CallersFrames(callers())
	for {
		frame, more := frames.Next()
		if frame.Function == profileWriter {
			return true
		}
		if !more {
			return false
		}
	}
}
