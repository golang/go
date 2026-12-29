// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package cache

import (
	"bytes"
	"cmp"
	"encoding/hex"
	"errors"
	"fmt"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"cmd/go/internal/base"
	"cmd/go/internal/lockedfile"
)

const (
	cacheBudgetEnv     = "LOGOSCACHEBUDGET"
	maxAutoCacheBudget = 16 << 30

	sweepStateName     = "logos-sweep.txt"
	sweepActiveDirName = "logos-active"
	sweepIdle          = "idle"
	sweepBackedOff     = "backoff"
	sweepClaimed       = "claimed"
	sweepBackoff       = time.Hour
	sweepClaimLease    = 10 * time.Minute
	sweepSafetyWindow  = 24*time.Hour + mtimeInterval
)

type reuseSweeper struct {
	budget int64
	size   func(fileMeasurement) int64
	remove func(string) error

	mu      sync.Mutex
	running chan struct{}
}

func (s *reuseSweeper) trigger() int64 { return s.budget / 10 * 9 }

func (s *reuseSweeper) target() int64 { return s.budget / 4 * 3 }

func (s *reuseSweeper) wait() {
	s.mu.Lock()
	running := s.running
	s.mu.Unlock()
	if running != nil {
		<-running
	}
}

type sweepReport struct {
	Used, Protected, Reclaimed int64
	Removed                    int
}

type managedFile struct {
	path     string
	entry    string
	id       [HashSize]byte
	inode    fileID
	action   bool
	size     fileMeasurement
	modified time.Time
}

type managedLister struct {
	linked map[fileID]bool
	visit  func(managedFile)
}

func listManagedFiles(dir string, visit func(managedFile)) error {
	l := managedLister{linked: make(map[fileID]bool), visit: visit}
	for i := range 256 {
		shard := fmt.Sprintf("%02x", i)
		if err := l.shard(filepath.Join(dir, shard), shard); err != nil && !errors.Is(err, fs.ErrNotExist) {
			return err
		}
	}
	return nil
}

func (l *managedLister) shard(dir, shard string) error {
	root, err := os.OpenRoot(dir)
	if err != nil {
		return err
	}
	defer root.Close()
	entries, err := readRootDir(root)
	if err != nil {
		return err
	}
	for _, e := range entries {
		f, ok := parseManagedName(dir, shard, e.Name())
		if !ok {
			continue
		}
		if err := l.entry(root, e.Name(), f); err != nil && !errors.Is(err, fs.ErrNotExist) {
			return err
		}
	}
	return nil
}

func parseManagedName(dir, shard, name string) (managedFile, bool) {
	if len(name) != hexSize+2 || name[:2] != shard || !lowerHex(name[:hexSize]) {
		return managedFile{}, false
	}
	kind := name[hexSize:]
	f := managedFile{entry: filepath.Join(dir, name), action: kind == "-a"}
	hex.Decode(f.id[:], []byte(name[:hexSize]))
	return f, f.action || kind == "-d"
}

func (l *managedLister) entry(root *os.Root, name string, f managedFile) error {
	info, err := root.Lstat(name)
	if err != nil {
		return err
	}
	f.modified = info.ModTime()
	if info.IsDir() && !f.action {
		return l.executable(root, name, f)
	}
	f.path = f.entry
	return l.file(root, info, f)
}

func (l *managedLister) executable(parent *os.Root, name string, f managedFile) error {
	root, err := parent.OpenRoot(name)
	if err != nil {
		return err
	}
	defer root.Close()
	entries, err := readRootDir(root)
	if err != nil {
		return err
	}
	for _, e := range entries {
		info, err := root.Lstat(e.Name())
		if err != nil {
			return err
		}
		f.path = filepath.Join(f.entry, e.Name())
		if err := l.file(root, info, f); err != nil {
			return err
		}
	}
	return nil
}

func (l *managedLister) file(root *os.Root, info fs.FileInfo, f managedFile) error {
	if !info.Mode().IsRegular() {
		return nil
	}
	id, m, err := measureFile(root, info)
	if err != nil {
		return err
	}
	if m.links > 1 {
		if l.linked[id] {
			m.logical, m.allocated = 0, 0
		}
		l.linked[id] = true
	}
	f.inode = id
	f.size = m
	l.visit(f)
	return nil
}

func readRootDir(root *os.Root) ([]fs.DirEntry, error) {
	f, err := root.Open(".")
	if err != nil {
		return nil, err
	}
	defer f.Close()
	return f.ReadDir(-1)
}

func (c *DiskCache) ensureSweepLease() error {
	if c.sweepLease != "" {
		return nil
	}
	dir := filepath.Join(c.dir, sweepActiveDirName)
	if err := os.MkdirAll(dir, 0o777); err != nil {
		return err
	}
	f, err := os.CreateTemp(dir, strconv.Itoa(os.Getpid())+".")
	if err != nil {
		return err
	}
	now := c.now()
	if err := cmp.Or(f.Close(), os.Chtimes(f.Name(), now, now)); err != nil {
		os.Remove(f.Name())
		return err
	}
	c.sweepLease = f.Name()
	return nil
}

func (c *DiskCache) enableReuseSweep(budget int64) error {
	if err := c.ensureSweepLease(); err != nil {
		return err
	}
	c.sweep = &reuseSweeper{
		budget: budget,
		size:   func(m fileMeasurement) int64 { return m.allocated },
		remove: os.RemoveAll,
	}
	return nil
}

func (c *DiskCache) releaseSweepLease() {
	os.Remove(c.sweepLease)
	c.sweepLease = ""
}

func (c *DiskCache) keepReused(out OutputID) {
	if c.sweep != nil {
		c.markUsed(c.fileName(out, "d"))
	}
}

func (c *DiskCache) noteFootprint(used int64) {
	s := c.sweep
	if s == nil || used <= s.trigger() {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.running != nil {
		select {
		case <-s.running:
		default:
			return
		}
	}
	done := make(chan struct{})
	s.running = done
	go func() {
		defer close(done)
		c.sweepUnderPressure()
	}()
}

// FinishReuseSweep completes budget maintenance when a command uses the cache
// without closing it.
func (c *DiskCache) FinishReuseSweep() {
	c.finishReuseSweep()
}

func (c *DiskCache) finishReuseSweep() {
	c.postCleanedOnExit.Store(true)
	c.cleanPostCompilationJunk()
	if c.sweep == nil {
		return
	}
	c.sweep.wait()
	c.sweepDue()
}

func (c *DiskCache) sweepDue() (sweepReport, bool) {
	return c.sweepPreempting("")
}

func (c *DiskCache) sweepUnderPressure() (sweepReport, bool) {
	return c.sweepPreempting(sweepIdle)
}

var errSweepNotDue = errors.New("cache sweep not due")

func sweepState(next time.Time, kind string) []byte {
	return fmt.Appendf(nil, "%d %s\n", next.UnixNano(), kind)
}

func sweepPending(state []byte, now time.Time, preemptable string) bool {
	fields := strings.Fields(string(state))
	if len(fields) != 2 || fields[1] == preemptable {
		return false
	}
	next, err := strconv.ParseInt(fields[0], 10, 64)
	if err != nil {
		return false
	}
	wait := time.Unix(0, next).Sub(now)
	return wait > 0 && wait <= sweepBackoff
}

func (c *DiskCache) sweepPreempting(preemptable string) (sweepReport, bool) {
	now := c.now()
	statePath := filepath.Join(c.dir, sweepStateName)
	if err := lockedfile.Transform(statePath, func(state []byte) ([]byte, error) {
		if sweepPending(state, now, preemptable) {
			return nil, errSweepNotDue
		}
		return sweepState(now.Add(sweepClaimLease), sweepClaimed), nil
	}); err != nil {
		return sweepReport{}, false
	}
	report, err := c.reclaim(now)
	kind := sweepIdle
	if err != nil || report.Used-report.Reclaimed > c.sweep.trigger() {
		kind = sweepBackedOff
	}
	lockedfile.Transform(statePath, func([]byte) ([]byte, error) {
		return sweepState(now.Add(sweepBackoff), kind), nil
	})
	if DebugTest && (err != nil || report.Used > c.sweep.trigger()) {
		fmt.Fprintf(os.Stderr, "cache sweep: used=%d budget=%d protected=%d reclaimed=%d removed=%d err=%v\n",
			report.Used, c.sweep.budget, report.Protected, report.Reclaimed, report.Removed, err)
	}
	return report, true
}

func (c *DiskCache) reclaim(now time.Time) (sweepReport, error) {
	var report sweepReport
	var files []managedFile
	if err := listManagedFiles(c.dir, func(f managedFile) {
		files = append(files, f)
		report.Used = satAddInt64(report.Used, c.sweep.size(f.size))
	}); err != nil {
		return report, err
	}
	if report.Used <= c.sweep.trigger() {
		return report, nil
	}
	cutoff, err := c.protectionCutoff(now)
	if err != nil {
		return report, err
	}
	links := hardlinkState{remaining: make(map[fileID]int64), external: make(map[fileID]int64), bytes: make(map[fileID]int64)}
	for _, f := range files {
		if f.size.links <= 1 {
			continue
		}
		links.remaining[f.inode]++
		links.external[f.inode] = int64(f.size.links)
		if charge := c.sweep.size(f.size); charge != 0 {
			links.bytes[f.inode] = charge
		}
	}
	for id, count := range links.remaining {
		links.external[id] -= count
	}
	var eligible []*outputGroup
	for _, g := range c.groupOutputs(files) {
		if g.lastUsed.Before(cutoff) {
			eligible = append(eligible, g)
		} else {
			report.Protected = satAddInt64(report.Protected, g.bytes)
		}
	}
	slices.SortFunc(eligible, compareEviction)
	c.sweep.evict(eligible, cutoff, &report, &links)
	if report.Removed > 0 {
		if b := c.budget.Load(); b != nil {
			for i := range b.dirtyShards {
				b.dirtyShards[i].Store(true)
			}
		}
	}
	return report, nil
}

func (c *DiskCache) protectionCutoff(now time.Time) (time.Time, error) {
	cutoff := now.Add(-sweepSafetyWindow)
	oldest, err := c.oldestActiveStart(now)
	if err != nil || oldest.IsZero() {
		return cutoff, err
	}
	if active := oldest.Add(-mtimeInterval); active.Before(cutoff) {
		return active, nil
	}
	return cutoff, nil
}

type hardlinkState struct {
	remaining map[fileID]int64
	external  map[fileID]int64
	bytes     map[fileID]int64
}

type outputGroup struct {
	id       OutputID
	actions  []string
	payloads []string
	files    []managedFile
	linked   map[fileID]int64
	bytes    int64
	lastUsed time.Time
	reused   bool
}

func (c *DiskCache) groupOutputs(files []managedFile) map[OutputID]*outputGroup {
	groups := make(map[OutputID]*outputGroup)
	for _, f := range files {
		id := OutputID(f.id)
		var recorded time.Time
		if f.action {
			entry, err := readManagedAction(f.path, ActionID(f.id))
			if err != nil {
				continue
			}
			id, recorded = entry.OutputID, entry.Time
		}
		g := groups[id]
		if g == nil {
			g = &outputGroup{id: id}
			groups[id] = g
		}
		if f.action {
			g.reused = g.reused || len(g.actions) > 0 || f.modified.Sub(recorded) >= mtimeInterval
			g.actions = append(g.actions, f.entry)
		} else {
			g.payloads = append(g.payloads, f.entry)
		}
		g.files = append(g.files, f)
		if f.size.links > 1 {
			if g.linked == nil {
				g.linked = make(map[fileID]int64)
			}
			g.linked[f.inode]++
		}
		g.bytes = satAddInt64(g.bytes, c.sweep.size(f.size))
		if f.modified.After(g.lastUsed) {
			g.lastUsed = f.modified
		}
	}
	return groups
}

func compareEviction(a, b *outputGroup) int {
	if a.reused != b.reused {
		if a.reused {
			return 1
		}
		return -1
	}
	return cmp.Or(a.lastUsed.Compare(b.lastUsed), bytes.Compare(a.id[:], b.id[:]))
}

func (s *reuseSweeper) evict(eligible []*outputGroup, cutoff time.Time, report *sweepReport, links *hardlinkState) {
	for _, g := range eligible {
		if report.Used-report.Reclaimed <= s.target() {
			return
		}
		if reclaimed, ok := s.removeGroup(g, cutoff, links); ok {
			report.Reclaimed = satAddInt64(report.Reclaimed, reclaimed)
			report.Removed++
		}
	}
}

func (s *reuseSweeper) removeGroup(g *outputGroup, cutoff time.Time, links *hardlinkState) (int64, bool) {
	paths := slices.Concat(g.actions, g.payloads)
	for _, path := range paths {
		info, err := os.Lstat(path)
		if errors.Is(err, fs.ErrNotExist) {
			continue
		}
		if err != nil || !info.ModTime().Before(cutoff) {
			return 0, false
		}
	}
	for _, path := range paths {
		if err := s.remove(path); err != nil && !errors.Is(err, fs.ErrNotExist) {
			return 0, false
		}
	}
	var reclaimed int64
	for _, f := range g.files {
		if f.size.links <= 1 {
			reclaimed = satAddInt64(reclaimed, s.size(f.size))
		}
	}
	for id, count := range g.linked {
		if links.external[id] == 0 && links.remaining[id] == count {
			reclaimed = satAddInt64(reclaimed, links.bytes[id])
		}
		links.remaining[id] -= count
	}
	return reclaimed, true
}

func readManagedAction(path string, id ActionID) (parsedEntry, error) {
	f, err := os.Open(path)
	if err != nil {
		return parsedEntry{}, err
	}
	defer f.Close()
	return readActionEntry(f, id)
}

func (c *DiskCache) oldestActiveStart(now time.Time) (time.Time, error) {
	dir := filepath.Join(c.dir, sweepActiveDirName)
	entries, err := os.ReadDir(dir)
	if errors.Is(err, fs.ErrNotExist) {
		return time.Time{}, nil
	}
	if err != nil {
		return time.Time{}, err
	}
	var oldest time.Time
	for _, e := range entries {
		info, err := e.Info()
		if errors.Is(err, fs.ErrNotExist) {
			continue
		}
		if err != nil {
			return time.Time{}, err
		}
		if optionalOwnerGone(e.Name()) {
			os.Remove(filepath.Join(dir, e.Name()))
			continue
		}
		start := info.ModTime()
		if now.Sub(start) > trimLimit {
			continue
		}
		if oldest.IsZero() || start.Before(oldest) {
			oldest = start
		}
	}
	return oldest, nil
}

func parseCacheBudget(value string, capacity func() (uint64, bool)) (int64, error) {
	switch value {
	case "off":
		return 0, nil
	case "", "auto":
		total, ok := capacity()
		if !ok {
			return 0, nil
		}
		return int64(min(total/20, maxAutoCacheBudget)), nil
	}
	number, unit := value, int64(1)
	for _, u := range []struct {
		suffix string
		bytes  int64
	}{{"GiB", 1 << 30}, {"MiB", 1 << 20}, {"KiB", 1 << 10}, {"B", 1}} {
		if rest, ok := strings.CutSuffix(value, u.suffix); ok {
			number, unit = rest, u.bytes
			break
		}
	}
	n, err := strconv.ParseInt(number, 10, 64)
	if err != nil || n <= 0 || n > math.MaxInt64/unit {
		return 0, fmt.Errorf("invalid %s value %q: want off, auto, or a size such as 6GiB", cacheBudgetEnv, value)
	}
	return n * unit, nil
}

func (c *DiskCache) configureCacheBudgetFromEnv() {
	limit, err := parseCacheBudget(os.Getenv(cacheBudgetEnv), func() (uint64, bool) {
		return diskCapacityBytes(c.dir)
	})
	if err != nil {
		base.Fatalf("go: %v", err)
	}
	if limit == 0 {
		return
	}
	if err := c.enableReuseSweep(limit); err != nil {
		fmt.Fprintf(os.Stderr, "go: cache budget disabled: %v\n", err)
		return
	}
	base.AtExit(func() {
		c.sweep.wait()
		c.releaseSweepLease()
	})
	c.configureOptionalBudgetTrial(limit, 0, nil)
	c.setOptionalExecutableAllowance(limit)
}
