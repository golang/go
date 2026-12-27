// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package lsp

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"internal/logosfile"
	"io"
	"maps"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"

	"cmd/go/internal/cfg"
	"cmd/go/internal/logos/hints"
	"cmd/go/internal/logos/settings"
	"cmd/go/internal/str"
)

type compiledPkg struct {
	ImportPath string
	Dir        string
	Standard   bool
	DepOnly    bool
	GoFiles    []string
	LogosFiles []compiledFile
	LogosHints json.RawMessage
	LogosDiags []json.RawMessage
	Error      *compiledPkgError
	DepsErrors []*compiledPkgError
}

type compiledPkgError struct {
	Pos string `json:"Pos"`
	Err string `json:"Err"`
}

type compiledFile struct {
	File         string
	LogosLowered string
	LogosEditMap json.RawMessage
}

type listRun struct {
	key   string
	dir   string
	pkgs  []compiledPkg
	back  map[string]string
	diags map[string][]Diagnostic
}

const maxToolchainRuns = 32

type inflightRun struct {
	done    chan struct{}
	run     *listRun
	err     error
	cancel  context.CancelFunc
	waiters int
}

type toolchain struct {
	exe      string
	pedantic string
	loadHook func(ctx context.Context, dir string, buffers map[string][]byte) (*listRun, error)

	mu         sync.Mutex
	last       *listRun
	cache      []*listRun
	inflight   map[string]*inflightRun
	generation uint64
}

func newToolchain(exe string) *toolchain {
	pedantic := ""
	if settings.CommandLine.PedanticSet {
		if settings.CommandLine.Pedantic {
			pedantic = "--pedantic"
		} else {
			pedantic = "--pedantic=false"
		}
	}
	return &toolchain{exe: exe, pedantic: pedantic}
}

func (t *toolchain) DiskChanged() {
	t.mu.Lock()
	t.last = nil
	clear(t.cache)
	t.cache = t.cache[:0]
	t.generation++
	t.mu.Unlock()
}

func (t *toolchain) retireDir(dir string) {
	if dir == "" {
		return
	}
	dir = canonicalPath(dir)
	t.mu.Lock()
	defer t.mu.Unlock()
	t.cache = slices.DeleteFunc(t.cache, func(entry *listRun) bool {
		if entry == nil || sameDir(entry.dir, dir) {
			return true
		}
		return slices.ContainsFunc(entry.pkgs, func(p compiledPkg) bool {
			return p.Dir != "" && sameDir(p.Dir, dir)
		})
	})
	if len(t.cache) == 0 {
		t.last = nil
	} else {
		t.last = t.cache[len(t.cache)-1]
	}
	t.generation++
}

type overlay struct {
	json string
	back map[string]string
}

func newOverlay(buffers map[string][]byte) (*overlay, error) {
	root, err := os.MkdirTemp("", "logoslsp")
	if err != nil {
		return nil, err
	}
	ov := &overlay{json: filepath.Join(root, "overlay.json"), back: make(map[string]string, len(buffers))}
	replace := make(map[string]string, len(buffers))
	for i, path := range slices.Sorted(maps.Keys(buffers)) {
		dir := filepath.Join(root, strconv.Itoa(i))
		if err := os.MkdirAll(dir, 0o700); err != nil {
			return nil, errors.Join(err, os.RemoveAll(root))
		}
		backing := filepath.Join(dir, filepath.Base(path))
		if err := os.WriteFile(backing, buffers[path], 0o600); err != nil {
			return nil, errors.Join(err, os.RemoveAll(root))
		}
		cpath := canonicalPath(path)
		replace[cpath] = backing
		replace[lowerDrivePath(cpath)] = backing
		ov.back[canonicalPath(backing)] = cpath
	}
	data, err := json.Marshal(map[string]map[string]string{"Replace": replace})
	if err != nil {
		return nil, errors.Join(err, os.RemoveAll(root))
	}
	if err := os.WriteFile(ov.json, data, 0o600); err != nil {
		return nil, errors.Join(err, os.RemoveAll(root))
	}
	return ov, nil
}

func (ov *overlay) release() error {
	return os.RemoveAll(filepath.Dir(ov.json))
}

func (ov *overlay) source(file string) string {
	file = canonicalPath(file)
	if path, ok := ov.back[file]; ok {
		return path
	}
	return file
}

func resolvedPath(path string) string {
	abs, err := filepath.Abs(path)
	if err != nil {
		return filepath.Clean(path)
	}
	parent, err := filepath.EvalSymlinks(filepath.Dir(abs))
	if err != nil {
		return abs
	}
	return filepath.Join(parent, filepath.Base(abs))
}

func canonicalDir(dir string) string {
	abs, err := filepath.Abs(dir)
	if err != nil {
		return filepath.Clean(dir)
	}
	if resolved, err := filepath.EvalSymlinks(abs); err == nil {
		return resolved
	}
	parent, err := filepath.EvalSymlinks(filepath.Dir(abs))
	if err != nil {
		return abs
	}
	return filepath.Join(parent, filepath.Base(abs))
}

// virtualGoMod returns a virtual go.mod for a module-free directory containing
// loGo/s sources. cmd/go supports an overlay-only go.mod, so the real directory,
// its siblings and assets stay in place.
func virtualGoMod(dir string, buffers map[string][]byte, force bool) (string, []byte, bool, error) {
	absDir, err := filepath.Abs(dir)
	if err != nil {
		absDir = filepath.Clean(dir)
	}
	cleanDir := canonicalDir(dir)
	hasLogos := false
	for path := range buffers {
		canonical := resolvedPath(path)
		canonicalDir := filepath.Dir(canonical)
		base := filepath.Base(canonical)
		if base == "go.mod" || base == "go.work" && !force {
			prefix := canonicalDir
			if !strings.HasSuffix(prefix, string(filepath.Separator)) {
				prefix += string(filepath.Separator)
			}
			if canonicalDir == cleanDir || strings.HasPrefix(cleanDir, prefix) {
				return "", nil, false, nil
			}
		}
		if canonicalDir == cleanDir && logosfile.Is(base) {
			hasLogos = true
		}
	}
	if !hasLogos {
		entries, err := os.ReadDir(absDir)
		if err != nil {
			return "", nil, false, err
		}
		for _, entry := range entries {
			if entry.IsDir() {
				continue
			}
			if logosfile.Is(entry.Name()) {
				hasLogos = true
			}
		}
	}
	if !hasLogos {
		return "", nil, false, nil
	}
	if found, err := enclosingGoMod(absDir); err != nil {
		return "", nil, false, err
	} else if found {
		return "", nil, false, nil
	}
	if found, err := enclosingGoMod(cleanDir); err != nil {
		return "", nil, false, err
	} else if found {
		return "", nil, false, nil
	}
	return filepath.Join(absDir, "go.mod"), []byte("module logoslsp.local\n\ngo " + logosGoVersionLine() + "\n"), true, nil
}

func enclosingGoMod(dir string) (bool, error) {
	abs := filepath.Clean(dir)
	for {
		if _, err := os.Lstat(filepath.Join(abs, "go.mod")); err == nil {
			return true, nil
		} else if !os.IsNotExist(err) {
			return false, err
		}
		parent := filepath.Dir(abs)
		if parent == abs {
			return false, nil
		}
		abs = parent
	}
}

func moduleRunDir(dir string, buffers map[string][]byte) (string, map[string][]byte, map[string]string) {
	canonical := canonicalDir(dir)
	if dirHasModuleContext(dir) || gopathAutoPreserve(dir) || !dirHasModuleContext(canonical) {
		return dir, buffers, nil
	}
	lexical := filepath.Clean(dir)
	spelled := map[string]string{canonical: lexical}
	rekeyed := make(map[string][]byte, len(buffers))
	for _, path := range slices.Sorted(maps.Keys(buffers)) {
		target := resolvedPath(path)
		parent := filepath.Dir(path)
		if _, ok := rekeyed[target]; ok && parent != lexical {
			continue
		}
		rekeyed[target] = buffers[path]
		if _, ok := spelled[filepath.Dir(target)]; !ok {
			spelled[filepath.Dir(target)] = parent
		}
	}
	return canonical, rekeyed, spelled
}

func (r *listRun) respell(spelled map[string]string) {
	for i := range r.pkgs {
		if to, ok := spelled[filepath.Clean(r.pkgs[i].Dir)]; ok {
			r.pkgs[i].Dir = to
		}
	}
	diags := make(map[string][]Diagnostic, len(r.diags))
	for dir, list := range r.diags {
		if to, ok := spelled[dir]; ok {
			dir = to
			for i := range list {
				list[i].File = filepath.Join(to, filepath.Base(list[i].File))
				list[i].Raw = remapRawFile(list[i].Raw, list[i].File)
			}
		}
		diags[dir] = append(diags[dir], list...)
	}
	r.diags = diags
	for backing, path := range r.back {
		if to, ok := spelled[filepath.Dir(path)]; ok {
			r.back[backing] = filepath.Join(to, filepath.Base(path))
		}
	}
}

func (t *toolchain) run(ctx context.Context, dir string, args ...string) (stdout, stderr []byte, err error) {
	return t.runWithEnv(ctx, dir, nil, args...)
}

func (t *toolchain) runWithEnv(ctx context.Context, dir string, extra []string, args ...string) (stdout, stderr []byte, err error) {
	cmd := exec.CommandContext(ctx, t.exe, args...)
	cmd.Args[0] = "logos"
	cmd.Dir = dir
	cmd.Env = append(cfg.SelfEnv(cmd.Environ()), extra...)
	var so, se bytes.Buffer
	cmd.Stdout, cmd.Stderr = &so, &se
	err = cmd.Run()
	return so.Bytes(), se.Bytes(), err
}

func runKey(dir string, buffers map[string][]byte) string {
	return runKeyWithFlags(dir, buffers, "")
}

func runKeyWithFlags(dir string, buffers map[string][]byte, pedantic string) string {
	h := sha256.New()
	if pedantic != "" {
		h.Write([]byte(pedantic))
		h.Write([]byte{0})
	}
	h.Write([]byte(dir))
	h.Write([]byte{0})
	for _, path := range slices.Sorted(maps.Keys(buffers)) {
		h.Write([]byte(path))
		h.Write([]byte{0})
		h.Write(fmt.Appendf(nil, "%d:", len(buffers[path])))
		h.Write(buffers[path])
	}
	return string(h.Sum(nil))
}

func isLogosTest(path string) bool {
	stem, _, ok := logosfile.Split(path)
	return ok && strings.HasSuffix(stem, "_test")
}

func isGoTest(path string) bool {
	return strings.HasSuffix(path, "_test.go")
}

func canonicalBuffers(buffers map[string][]byte) map[string][]byte {
	for path := range buffers {
		if canonicalPath(path) != path {
			out := make(map[string][]byte, len(buffers))
			for _, path := range slices.Sorted(maps.Keys(buffers)) {
				out[canonicalPath(path)] = buffers[path]
			}
			return out
		}
	}
	return buffers
}

func dirHasModuleContext(dir string) bool {
	if strings.EqualFold(cfg.Getenv("GO111MODULE"), "off") {
		return true
	}
	if strings.Contains(cfg.Getenv("GOFLAGS"), "-modfile") {
		return true
	}
	searchWork := true
	switch cfg.Getenv("GOWORK") {
	case "off":
		searchWork = false
	case "", "auto":
		// Keep searching upward for a go.work file.
	default:
		return true
	}
	abs, err := filepath.Abs(dir)
	if err != nil {
		return true
	}
	for {
		if _, err := os.Stat(filepath.Join(abs, "go.mod")); err == nil {
			return true
		} else if !os.IsNotExist(err) {
			return true
		}
		if searchWork {
			if _, err := os.Stat(filepath.Join(abs, "go.work")); err == nil {
				return true
			} else if !os.IsNotExist(err) {
				return true
			}
		}
		parent := filepath.Dir(abs)
		if parent == abs {
			return false
		}
		abs = parent
	}
}

func dirWithin(dir, root string) bool {
	dir = filepath.Clean(dir)
	root = filepath.Clean(root)
	if dir == root {
		return true
	}
	prefix := root
	if !strings.HasSuffix(prefix, string(filepath.Separator)) {
		prefix += string(filepath.Separator)
	}
	return strings.HasPrefix(dir, prefix)
}

func workspaceOnlyContext(dir string) bool {
	if strings.EqualFold(cfg.Getenv("GO111MODULE"), "off") {
		return false
	}
	if strings.Contains(cfg.Getenv("GOFLAGS"), "-modfile") {
		return false
	}
	switch cfg.Getenv("GOWORK") {
	case "off":
		return false
	case "", "auto":
		// Keep searching upward for a go.work file.
	default:
		return true
	}
	abs, err := filepath.Abs(dir)
	if err != nil {
		return false
	}
	for {
		if _, err := os.Stat(filepath.Join(abs, "go.mod")); err == nil {
			return false
		} else if !os.IsNotExist(err) {
			return false
		}
		if _, err := os.Stat(filepath.Join(abs, "go.work")); err == nil {
			return true
		} else if !os.IsNotExist(err) {
			return false
		}
		parent := filepath.Dir(abs)
		if parent == abs {
			return false
		}
		abs = parent
	}
}

func inGopathSrc(dir string) bool {
	canonical := canonicalDir(dir)
	for _, gopath := range filepath.SplitList(cfg.Getenv("GOPATH")) {
		if gopath == "" {
			continue
		}
		src := filepath.Join(gopath, "src")
		canonicalSrc := canonicalDir(src)
		if dirWithin(dir, src) || dirWithin(canonical, src) || dirWithin(dir, canonicalSrc) || dirWithin(canonical, canonicalSrc) {
			return true
		}
	}
	return false
}

func gopathAutoPreserve(dir string) bool {
	return strings.EqualFold(cfg.Getenv("GO111MODULE"), "auto") && !dirHasModuleContext(dir) && inGopathSrc(dir)
}

func atTempRoot(dir string) bool {
	return canonicalDir(dir) == canonicalDir(os.TempDir())
}

func runQuality(last *listRun, dir string) (clean, found bool, logos int) {
	if last == nil {
		return false, false, 0
	}
	clean = true
	target := canonicalDir(dir)
	for _, p := range last.pkgs {
		logos += len(p.LogosFiles)
		if p.Standard {
			continue
		}
		if p.Error != nil && p.Error.Err != "" {
			clean = false
		}
		for _, depErr := range p.DepsErrors {
			if depErr != nil && depErr.Err != "" {
				clean = false
			}
		}
		if p.Dir == "" {
			continue
		}
		if canonicalDir(p.Dir) == target {
			found = true
		}
	}
	clean = clean && found
	return clean, found, logos
}

func usableRun(last *listRun, dir string) bool {
	if last == nil {
		return false
	}
	clean, _, _ := runQuality(last, dir)
	return clean
}

func betterRun(a, b *listRun, dir string) bool {
	aClean, aFound, aLogos := runQuality(a, dir)
	bClean, bFound, bLogos := runQuality(b, dir)
	if aClean != bClean {
		return aClean
	}
	if aFound != bFound {
		return aFound
	}
	return aLogos > bLogos
}

func logosGoVersionLine() string {
	v := strings.TrimSpace(runtime.Version())
	for {
		if strings.HasPrefix(v, "devel ") {
			v = strings.TrimSpace(strings.TrimPrefix(v, "devel "))
			continue
		}
		if strings.HasPrefix(v, "go") {
			v = strings.TrimPrefix(v, "go")
			continue
		}
		break
	}
	end := 0
	for end < len(v) && ((v[end] >= '0' && v[end] <= '9') || v[end] == '.') {
		end++
	}
	v = strings.Trim(v[:end], ".")
	parts := strings.Split(v, ".")
	if len(parts) < 2 || parts[0] == "" || parts[1] == "" {
		return "1.27"
	}
	return parts[0] + "." + parts[1]
}

type runAttempt struct {
	env             []string
	forceVirtual    bool
	suppressVirtual bool
}

func (t *toolchain) lookupCacheLocked(key string) *listRun {
	for i, entry := range t.cache {
		if entry.key == key {
			if i+1 < len(t.cache) {
				copy(t.cache[i:], t.cache[i+1:])
				t.cache[len(t.cache)-1] = entry
			}
			t.last = entry
			return entry
		}
	}
	if t.last != nil && t.last.key == key {
		t.insertCacheLocked(t.last)
		return t.last
	}
	return nil
}

func (t *toolchain) insertCacheLocked(entry *listRun) {
	for i, cur := range t.cache {
		if cur.key == entry.key {
			copy(t.cache[i:], t.cache[i+1:])
			t.cache[len(t.cache)-1] = entry
			t.last = entry
			return
		}
	}
	if len(t.cache) >= maxToolchainRuns {
		copy(t.cache, t.cache[1:])
		t.cache[len(t.cache)-1] = entry
	} else {
		t.cache = append(t.cache, entry)
	}
	t.last = entry
}

func (t *toolchain) runOnce(ctx context.Context, dir string, buffers map[string][]byte) (*listRun, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	dir = canonicalPath(dir)
	buffers = canonicalBuffers(buffers)
	key := runKeyWithFlags(dir, buffers, t.pedantic)

	t.mu.Lock()
	if hit := t.lookupCacheLocked(key); hit != nil {
		t.mu.Unlock()
		return hit, nil
	}
	if call := t.inflight[key]; call != nil {
		call.waiters++
		t.mu.Unlock()
		return t.awaitInflight(ctx, call)
	}
	if t.inflight == nil {
		t.inflight = make(map[string]*inflightRun)
	}
	runCtx, cancel := context.WithCancel(context.WithoutCancel(ctx))
	call := &inflightRun{
		done:    make(chan struct{}),
		cancel:  cancel,
		waiters: 1,
	}
	generation := t.generation
	t.inflight[key] = call
	loadFn := t.load
	if t.loadHook != nil {
		loadFn = t.loadHook
	}
	t.mu.Unlock()

	go func() {
		run, err := loadFn(runCtx, dir, buffers)
		cancel()
		if err == nil && run != nil {
			run.key = key
			run.dir = dir
		}
		t.mu.Lock()
		delete(t.inflight, key)
		call.run, call.err = run, err
		if err == nil && run != nil && t.generation == generation {
			t.insertCacheLocked(run)
		}
		close(call.done)
		t.mu.Unlock()
	}()

	return t.awaitInflight(ctx, call)
}

func (t *toolchain) awaitInflight(ctx context.Context, call *inflightRun) (*listRun, error) {
	select {
	case <-call.done:
		return call.run, call.err
	case <-ctx.Done():
		t.mu.Lock()
		call.waiters--
		stop := call.waiters == 0
		t.mu.Unlock()
		if stop {
			call.cancel()
		}
		return nil, ctx.Err()
	}
}

func (t *toolchain) load(ctx context.Context, dir string, buffers map[string][]byte) (*listRun, error) {
	runDir, runBuffers, spelled := moduleRunDir(dir, buffers)
	attempts := []runAttempt{{}}
	if atTempRoot(runDir) {
		attempts = append(attempts, runAttempt{env: []string{"GO111MODULE=off", "GOWORK=off"}, suppressVirtual: true})
	} else if workspaceOnlyContext(runDir) {
		attempts = append(attempts, runAttempt{env: []string{"GOWORK=off"}, forceVirtual: true})
	} else if gopathAutoPreserve(runDir) {
		attempts = append(attempts, runAttempt{forceVirtual: true})
	}
	var last *listRun
	var err error
	for _, att := range attempts {
		var run *listRun
		run, err = t.attemptRun(ctx, runDir, runBuffers, att)
		if err != nil {
			continue
		}
		if last == nil || betterRun(run, last, runDir) {
			last = run
		}
		if usableRun(run, runDir) {
			last = run
			break
		}
	}
	if last == nil {
		return nil, err
	}
	last.respell(spelled)
	return last, nil
}

func (t *toolchain) attemptRun(ctx context.Context, dir string, buffers map[string][]byte, att runAttempt) (*listRun, error) {
	overlayBuffers := buffers
	if !att.suppressVirtual && (att.forceVirtual || (!dirHasModuleContext(dir) && !gopathAutoPreserve(dir))) {
		path, data, ok, verr := virtualGoMod(dir, buffers, att.forceVirtual)
		if verr != nil {
			return nil, verr
		}
		if ok {
			overlayBuffers = make(map[string][]byte, len(buffers)+1)
			maps.Copy(overlayBuffers, buffers)
			if _, exists := overlayBuffers[path]; !exists {
				overlayBuffers[path] = data
			}
		}
	}
	ov, err := newOverlay(overlayBuffers)
	if err != nil {
		return nil, err
	}
	test := false
	for path := range buffers {
		if (isLogosTest(path) || isGoTest(path)) && filepath.Dir(path) == filepath.Clean(dir) {
			test = true
			break
		}
	}
	pkgs, stderr, err := t.list(ctx, dir, att.env, ov, test)
	if cleanupErr := ov.release(); cleanupErr != nil {
		return nil, errors.Join(err, cleanupErr)
	}
	if err != nil {
		return nil, err
	}
	last := &listRun{
		pkgs:  pkgs,
		back:  ov.back,
		diags: parseCompiledDiags(stderr, ov, pkgs),
	}
	return last, nil
}

func (t *toolchain) list(ctx context.Context, dir string, env []string, ov *overlay, test bool) ([]compiledPkg, []byte, error) {
	args := []string{"list", "-e", "-deps", "-export", "-compiled", "-buildvcs=false", "-json", "--json-diagnostics", "-overlay=" + ov.json}
	if t.pedantic != "" {
		args = append(args, t.pedantic)
	}
	if test {
		args = append(args, "-test")
	}
	stdout, stderr, err := t.runWithEnv(ctx, dir, env, append(args, ".")...)
	if err != nil {
		return nil, nil, fmt.Errorf("logos list: %w: %s", err, bytes.TrimSpace(stderr[:min(len(stderr), 1024)]))
	}
	root := canonicalPath(dir)
	var pkgs []compiledPkg
	var foundRoot bool
	var count int
	dec := json.NewDecoder(bytes.NewReader(stdout))
	for {
		var p compiledPkg
		if err := dec.Decode(&p); err == io.EOF {
			break
		} else if err != nil {
			return nil, nil, fmt.Errorf("decoding logos list -compiled output: %w", err)
		}
		count++
		if p.Dir == "" {
			if p.DepOnly && p.ImportPath != "" && p.Error != nil && p.Error.Err != "" {
				continue
			}
			return nil, nil, fmt.Errorf("decoding logos list -compiled output: package %d has no Dir", count)
		}
		p.Dir = canonicalPath(p.Dir)
		if !foundRoot && (sameDir(p.Dir, root) || canonicalDir(p.Dir) == canonicalDir(dir)) {
			foundRoot = true
		}
		pkgs = append(pkgs, p)
	}
	if !foundRoot {
		return nil, nil, fmt.Errorf("logos list printed no package for %s: %s", root, bytes.TrimSpace(stderr[:min(len(stderr), 1024)]))
	}
	return pkgs, stderr, nil
}

func sameDir(a, b string) bool {
	a = canonicalPath(a)
	b = canonicalPath(b)
	return str.HasFilePathPrefix(a, b) && str.HasFilePathPrefix(b, a)
}

func parseCompiledDiags(stderr []byte, ov *overlay, pkgs []compiledPkg) map[string][]Diagnostic {
	diags := make(map[string][]Diagnostic)
	add := func(line []byte) {
		d, ok := parseDiagnostic(line)
		if !ok {
			return
		}
		remapped := ov.source(d.File)
		if remapped != d.File {
			d.File = remapped
			d.Raw = remapRawFile(d.Raw, d.File)
		}
		dir := filepath.Dir(d.File)
		if hasDiagnostic(diags[dir], d) {
			return
		}
		diags[dir] = append(diags[dir], d)
	}
	for line := range bytes.SplitSeq(stderr, []byte("\n")) {
		add(line)
	}
	for _, p := range pkgs {
		for _, line := range p.LogosDiags {
			add(line)
		}
	}
	return diags
}

func hasDiagnostic(out []Diagnostic, d Diagnostic) bool {
	return slices.ContainsFunc(out, func(e Diagnostic) bool {
		return e.RuleID == d.RuleID && e.File == d.File && e.Span == d.Span && e.Severity == d.Severity && e.Message == d.Message
	})
}

func (t *toolchain) Lower(ctx context.Context, dir string, buffers map[string][]byte) (*Lowering, error) {
	buffers = canonicalBuffers(buffers)
	last, err := t.runOnce(ctx, dir, buffers)
	if err != nil {
		return nil, err
	}
	return last.lowering(buffers), nil
}

func (last *listRun) lowering(buffers map[string][]byte) *Lowering {
	low := &Lowering{}
	dirs := make(map[string]bool)
	mapped := make(map[string]bool)
	for _, p := range last.pkgs {
		if p.Standard {
			continue
		}
		if p.Error != nil && p.Error.Err != "" {
			low.UnresolvedImport = true
		}
		for _, depErr := range p.DepsErrors {
			if depErr != nil && depErr.Err != "" {
				low.UnresolvedImport = true
			}
		}
		dir := filepath.Clean(p.Dir)
		if !dirs[dir] {
			dirs[dir] = true
			low.Dirs = append(low.Dirs, dir)
		}
		names := make(map[string]compiledFile, len(p.LogosFiles))
		for _, f := range p.LogosFiles {
			names[f.File] = f
		}
		for _, name := range p.GoFiles {
			if !logosfile.Is(name) {
				continue
			}
			path := filepath.Join(p.Dir, name)
			if mapped[path] {
				continue
			}
			mapped[path] = false
			f, ok := names[name]
			if !ok {
				continue
			}
			file, err := compiledLoweredFile(path, f, buffers)
			if err != nil {
				continue
			}
			mapped[path] = true
			low.Files = append(low.Files, file)
		}
	}
	for path, ok := range mapped {
		if !ok {
			low.Missing = append(low.Missing, path)
		}
	}
	slices.Sort(low.Missing)
	return low
}

func compiledLoweredFile(path string, f compiledFile, buffers map[string][]byte) (LoweredFile, error) {
	var file LoweredFile
	var err error
	file.Out = []byte(f.LogosLowered)
	if err := json.Unmarshal(f.LogosEditMap, &file.Map); err != nil {
		return LoweredFile{}, err
	}
	file.Src, err = sourceText(path, buffers)
	if err != nil {
		return LoweredFile{}, err
	}
	file.Path = path
	return file, nil
}

func sourceText(path string, buffers map[string][]byte) ([]byte, error) {
	if data, ok := buffers[path]; ok {
		return data, nil
	}
	return os.ReadFile(path)
}

func (t *toolchain) Diagnose(ctx context.Context, dir string, buffers map[string][]byte) ([]Diagnostic, error) {
	last, err := t.runOnce(ctx, dir, buffers)
	if err != nil {
		return nil, err
	}
	return last.diags[canonicalPath(dir)], nil
}

func (t *toolchain) Hints(ctx context.Context, dir string, buffers map[string][]byte) (json.RawMessage, error) {
	last, err := t.runOnce(ctx, dir, buffers)
	if err != nil {
		return nil, err
	}
	return last.hints(dir)
}

func (last *listRun) hints(dir string) (json.RawMessage, error) {
	dir = filepath.Clean(dir)
	var reports []compiledPkg
	for _, p := range last.pkgs {
		if filepath.Clean(p.Dir) != dir || len(p.LogosHints) == 0 || bytes.Equal(p.LogosHints, []byte("null")) {
			continue
		}
		reports = append(reports, p)
	}
	if len(reports) == 0 {
		return nil, nil
	}
	if len(reports) == 1 {
		return reports[0].LogosHints, nil
	}
	return mergeHints(reports)
}

func mergeHints(pkgs []compiledPkg) (json.RawMessage, error) {
	var merged hints.Report
	var owner string
	seen := make(map[string]bool)
	for _, p := range pkgs {
		report, err := hints.Decode(p.LogosHints)
		if err != nil {
			return nil, fmt.Errorf("decoding hints for %s: %w", p.ImportPath, err)
		}
		if merged.Version == "" {
			merged.Version, merged.Package, owner = report.Version, report.Package, p.ImportPath
		} else if owner != p.ImportPath || merged.Package != report.Package {
			merged.Package = ""
		}
		appendUniqueHints(&merged, report, seen)
	}
	return json.Marshal(merged)
}

func appendUniqueHints(merged *hints.Report, report *hints.Report, seen map[string]bool) {
	for _, file := range report.Files {
		name := filepath.Base(file.File)
		if seen[name] {
			continue
		}
		seen[name] = true
		merged.Files = append(merged.Files, file)
	}
}
