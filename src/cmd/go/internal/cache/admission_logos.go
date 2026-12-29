// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package cache

import (
	"encoding/hex"
	"fmt"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"cmd/go/internal/lockedfile"
)

const (
	defaultTrialHistorySlots       = 4096
	maxTrialHistorySlots           = 1 << 20
	maxSmallOptionalBytes          = int64(4 << 20)
	maxOptionalExecutableAllowance = int64(1 << 30)
	maxSharedOptionalBudgets       = 32
	optionalPendingDirName         = "optional-pending"
	optionalHistoryDirName         = "optional-history"
	optionalBudgetLockName         = "optional-budget.lock"
	optionalOutputLockDirName      = "optional-output-locks"
	optionalOutputLockStripes      = 256
	optionalPendingTTL             = 45 * time.Second
	unknownOutputTag               = "x"
	optionalOutputFileSuffix       = "-d"
	optionalCommittedToken         = "committed"
)

type optionalCopyKind int

const (
	optionalCopyArchive optionalCopyKind = iota
	optionalCopyExecutable
	optionalCopySighting
)

type optionalMeasure func(visit func(path string, size int64)) error

type optionalBudget struct {
	mu              sync.Mutex
	dir             string
	lock            *lockedfile.Mutex
	outputLocks     [optionalOutputLockStripes]lockedfile.Mutex
	limit           int64
	execLimit       int64
	measure         optionalMeasure
	pending         int
	seen            map[ActionID]struct{}
	ring            []ActionID
	ringHead        int
	lastHistoryNano atomic.Int64
	historySeeded   atomic.Bool
	shards          [256]cachedShardUsage
	dirtyShards     [256]atomic.Bool
}

var (
	optionalBudgetRegistryMu sync.Mutex
	optionalBudgetRegistry   = make(map[string]*optionalBudget)
	anyOptionalTrial         atomic.Bool
)

func releaseOptionalNoop(bool, int64) {}

func canonicalCacheDir(dir string) string {
	abs, err := filepath.Abs(dir)
	if err != nil {
		return filepath.Clean(dir)
	}
	abs = filepath.Clean(abs)
	cur := abs
	var suffix []string
	for {
		if resolved, err := filepath.EvalSymlinks(cur); err == nil {
			parts := append([]string{resolved}, suffix...)
			return filepath.Clean(filepath.Join(parts...))
		}
		parent := filepath.Dir(cur)
		if parent == cur {
			return abs
		}
		suffix = append([]string{filepath.Base(cur)}, suffix...)
		cur = parent
	}
}

func sharedOptionalBudget(dir string, create bool) *optionalBudget {
	key := canonicalCacheDir(dir)
	optionalBudgetRegistryMu.Lock()
	defer optionalBudgetRegistryMu.Unlock()
	if b := optionalBudgetRegistry[key]; b != nil || !create {
		return b
	}
	if len(optionalBudgetRegistry) >= maxSharedOptionalBudgets {
		for path, b := range optionalBudgetRegistry {
			b.mu.Lock()
			idle := b.pending == 0
			b.mu.Unlock()
			if idle {
				delete(optionalBudgetRegistry, path)
				break
			}
		}
	}
	b := &optionalBudget{dir: key, lock: lockedfile.MutexAt(filepath.Join(key, optionalBudgetLockName))}
	for i := range b.outputLocks {
		b.outputLocks[i].Path = filepath.Join(key, optionalOutputLockDirName, fmt.Sprintf("%02x", i))
	}
	optionalBudgetRegistry[key] = b
	return b
}

func (c *DiskCache) attachSharedOptionalBudget() {
	if b := sharedOptionalBudget(c.dir, false); b != nil {
		c.budget.Store(b)
	}
}

func (c *DiskCache) configureOptionalBudgetTrial(limit int64, historySlots int, measure optionalMeasure) bool {
	if limit <= 0 {
		return false
	}
	if historySlots <= 0 {
		historySlots = defaultTrialHistorySlots
	}
	historySlots = min(historySlots, maxTrialHistorySlots)
	b := sharedOptionalBudget(c.dir, true)
	b.mu.Lock()
	defer b.mu.Unlock()
	b.limit = limit
	b.execLimit = 0
	b.measure = measure
	if len(b.ring) != historySlots {
		b.seen = make(map[ActionID]struct{}, historySlots)
		b.ring = make([]ActionID, historySlots)
		b.ringHead = 0
	}
	anyOptionalTrial.Store(true)
	c.budget.Store(b)
	return true
}

func (c *DiskCache) setOptionalExecutableAllowance(limit int64) {
	if b := c.budget.Load(); b != nil {
		b.mu.Lock()
		b.execLimit = min(max(1, limit/8), maxOptionalExecutableAllowance)
		b.mu.Unlock()
	}
}

func isOptionalExecutableOutputPath(path string) bool {
	parent := filepath.Base(filepath.Dir(path))
	return len(parent) == hexSize+len(optionalOutputFileSuffix) &&
		strings.HasSuffix(parent, optionalOutputFileSuffix) &&
		lowerHex(parent[:hexSize])
}

func (c *DiskCache) optionalBudgetEnabled() bool {
	if c.budget.Load() == nil && anyOptionalTrial.Load() {
		c.attachSharedOptionalBudget()
	}
	return c.budget.Load() != nil
}

func satAddInt64(a, b int64) int64 {
	if b > math.MaxInt64-a {
		return math.MaxInt64
	}
	return a + b
}

func (b *optionalBudget) smallOptionalPayload() int64 {
	return min(max(1, b.limit/32), maxSmallOptionalBytes)
}

func (b *optionalBudget) rememberKeyLocked(key ActionID) bool {
	if _, ok := b.seen[key]; ok {
		return true
	}
	if len(b.seen) == len(b.ring) {
		delete(b.seen, b.ring[b.ringHead])
	}
	b.ring[b.ringHead] = key
	b.ringHead = (b.ringHead + 1) % len(b.ring)
	b.seen[key] = struct{}{}
	return false
}

func (b *optionalBudget) admitLocked(key ActionID, payload, charge, used int64, persistentSeen bool) bool {
	seen := b.rememberKeyLocked(key)
	return used <= b.limit-charge && (payload <= b.smallOptionalPayload() || seen || persistentSeen)
}

func (b *optionalBudget) optionalHistoryPath(key ActionID) string {
	return filepath.Join(b.dir, optionalHistoryDirName, hex.EncodeToString(key[:]))
}

func (b *optionalBudget) optionalHistorySeen(key ActionID) bool {
	info, err := os.Stat(b.optionalHistoryPath(key))
	return err == nil && info.Mode().IsRegular()
}

const optionalHistoryTimeStep = int64(time.Microsecond)

func (b *optionalBudget) nextOptionalHistoryTime(floorNano int64) time.Time {
	now := (time.Now().UnixNano() / optionalHistoryTimeStep) * optionalHistoryTimeStep
	if floorNano > 0 {
		floored := ((floorNano / optionalHistoryTimeStep) + 1) * optionalHistoryTimeStep
		now = max(now, floored)
	}
	for {
		prev := b.lastHistoryNano.Load()
		next := now
		if prev >= next {
			next = prev + optionalHistoryTimeStep
		}
		if b.lastHistoryNano.CompareAndSwap(prev, next) {
			return time.Unix(0, next)
		}
	}
}

// noteOptionalHistory records large writes best-effort. A later command can
// then recognize a repeated artifact after this process's in-memory ring is gone.
func (b *optionalBudget) noteOptionalHistory(key ActionID) {
	slots := len(b.ring)
	if slots == 0 {
		return
	}
	dir := filepath.Join(b.dir, optionalHistoryDirName)
	if err := os.MkdirAll(dir, 0o777); err != nil {
		return
	}
	keyName := hex.EncodeToString(key[:])
	path := filepath.Join(dir, keyName)
	ts := b.nextOptionalHistoryTime(0)
	if err := os.Chtimes(path, ts, ts); err != nil {
		if err := os.WriteFile(path, nil, 0o666); err != nil {
			return
		}
		if err := os.Chtimes(path, ts, ts); err != nil {
			return
		}
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return
	}
	if len(entries) <= slots {
		if !b.historySeeded.Swap(true) {
			var maxOtherNano int64
			for _, entry := range entries {
				if entry.Name() == keyName {
					continue
				}
				if info, err := entry.Info(); err == nil && info.Mode().IsRegular() {
					if n := info.ModTime().UnixNano(); n > maxOtherNano {
						maxOtherNano = n
					}
				}
			}
			if ts.UnixNano() <= maxOtherNano {
				ts = b.nextOptionalHistoryTime(maxOtherNano)
				_ = os.Chtimes(path, ts, ts)
			}
		}
		return
	}
	b.historySeeded.Store(true)
	type historyFile struct {
		name    string
		modtime time.Time
	}
	files := make([]historyFile, 0, len(entries))
	selfIdx := -1
	var maxOtherNano int64
	for _, entry := range entries {
		info, err := entry.Info()
		if err == nil && info.Mode().IsRegular() {
			mt := info.ModTime()
			if entry.Name() == keyName {
				selfIdx = len(files)
			} else if n := mt.UnixNano(); n > maxOtherNano {
				maxOtherNano = n
			}
			files = append(files, historyFile{entry.Name(), mt})
		}
	}
	if selfIdx >= 0 && files[selfIdx].modtime.UnixNano() <= maxOtherNano {
		ts = b.nextOptionalHistoryTime(maxOtherNano)
		if err := os.Chtimes(path, ts, ts); err == nil {
			files[selfIdx].modtime = ts
		}
	}
	if len(files) > slots {
		slices.SortFunc(files, func(a, b historyFile) int {
			if c := a.modtime.Compare(b.modtime); c != 0 {
				return c
			}
			return strings.Compare(a.name, b.name)
		})
		evict := len(files) - slots
		for i := 0; i < evict; i++ {
			os.Remove(filepath.Join(dir, files[i].name))
		}
	}
}

func optionalOutputTag(out *OutputID) string {
	if out == nil {
		return unknownOutputTag
	}
	return hex.EncodeToString(out[:])
}

func optionalOutputStripe(out OutputID) int {
	return int(out[0])
}

func (b *optionalBudget) lockOutput(out *OutputID) (func(), error) {
	if out == nil {
		return func() {}, nil
	}
	if err := os.MkdirAll(filepath.Join(b.dir, optionalOutputLockDirName), 0o777); err != nil {
		return nil, err
	}
	return b.outputLocks[optionalOutputStripe(*out)].Lock()
}

func parsePIDTokenFileName(name string) (int, bool) {
	pidStr, rest, ok := strings.Cut(name, ".")
	if !ok || !isASCIIDigits(pidStr) || pidStr[0] == '0' || rest == "" {
		return 0, false
	}
	pid, err := strconv.Atoi(pidStr)
	if err != nil || pid <= 0 {
		return 0, false
	}
	return pid, true
}

func optionalOwnerGone(token string) bool {
	pid, ok := parsePIDTokenFileName(token)
	if !ok {
		return true
	}
	return optionalProcessGone(pid)
}

func (b *optionalBudget) walkLocked(visit func(path string, size int64)) error {
	return b.walkUsageLocked(nil, func(path, _ string, logical, _ int64) {
		visit(path, logical)
	})
}

// entry identifies the cache record. For executables, path names a file
// inside that record and its base name is chosen by the caller.
func (b *optionalBudget) walkUsageLocked(forceRefresh *[256]bool, visit func(path, entry string, logical, allocated int64)) error {
	if b.measure != nil {
		return b.measure(func(path string, size int64) {
			entry := path
			if isOptionalExecutableOutputPath(path) {
				entry = filepath.Dir(path)
			}
			visit(path, entry, size, size)
		})
	}
	return b.listManagedCachedLocked(forceRefresh, func(f managedFile) {
		visit(f.path, f.entry, f.size.logical, f.size.allocated)
	})
}

type optionalMarker struct {
	key       ActionID
	tag       string
	payload   int64
	index     int64
	kind      optionalCopyKind
	committed bool
}

func (m optionalMarker) name(token string) string {
	return fmt.Sprintf("%x-%s-%d-%d-%d-%s", m.key, m.tag, m.payload, m.index, m.kind, token)
}

func isASCIIDigits(s string) bool {
	if s == "" {
		return false
	}
	for i := 0; i < len(s); i++ {
		if s[i] < '0' || s[i] > '9' {
			return false
		}
	}
	return true
}

func parseOptionalCharge(s string) (int64, error) {
	if !isASCIIDigits(s) || (len(s) > 1 && s[0] == '0') {
		return 0, fmt.Errorf("invalid optional charge %q", s)
	}
	n, err := strconv.ParseInt(s, 10, 64)
	if err != nil || n < 0 {
		return 0, fmt.Errorf("invalid optional charge %q", s)
	}
	return n, nil
}

func parseOptionalMarkerName(name string) (m optionalMarker, token string, err error) {
	var parts [5]string
	token = name
	for i := range parts {
		var ok bool
		parts[i], token, ok = strings.Cut(token, "-")
		if !ok {
			return m, "", fmt.Errorf("invalid optional reservation %q", name)
		}
	}
	if len(parts[0]) != hexSize || !lowerHex(parts[0]) {
		return m, "", fmt.Errorf("invalid optional reservation %q", name)
	}
	if parts[1] != unknownOutputTag && (len(parts[1]) != hexSize || !lowerHex(parts[1])) {
		return m, "", fmt.Errorf("invalid optional reservation %q", name)
	}
	if _, err := hex.Decode(m.key[:], []byte(parts[0])); err != nil {
		return m, "", err
	}
	m.tag = parts[1]
	if m.payload, err = parseOptionalCharge(parts[2]); err != nil {
		return m, "", err
	}
	if m.index, err = parseOptionalCharge(parts[3]); err != nil {
		return m, "", err
	}
	kind, err := strconv.Atoi(parts[4])
	if err != nil || kind < int(optionalCopyArchive) || kind > int(optionalCopySighting) || strconv.Itoa(kind) != parts[4] {
		return m, "", fmt.Errorf("invalid optional reservation %q", name)
	}
	m.kind = optionalCopyKind(kind)
	if (m.payload == 0 && m.index == 0) || m.payload > math.MaxInt64-m.index {
		return m, "", fmt.Errorf("invalid optional reservation %q", name)
	}
	if token == "" {
		return m, "", fmt.Errorf("invalid optional reservation %q", name)
	}
	m.committed = token == optionalCommittedToken
	return m, token, nil
}

func readOptionalMarker(dir string, e fs.DirEntry) (m optionalMarker, live bool, err error) {
	m, token, err := parseOptionalMarkerName(e.Name())
	if err != nil {
		return m, false, err
	}
	if m.committed {
		return m, true, nil
	}
	info, err := e.Info()
	if err != nil {
		return m, false, err
	}
	if time.Since(info.ModTime()) > optionalPendingTTL && optionalOwnerGone(token) {
		return m, false, os.Remove(filepath.Join(dir, e.Name()))
	}
	return m, true, nil
}

func (b *optionalBudget) usageLocked(key ActionID, tag string) (used, execUsed, allocated, same, present int64, sighted bool, err error) {
	dir := filepath.Join(b.dir, optionalPendingDirName)
	entries, err := os.ReadDir(dir)
	if err != nil && !os.IsNotExist(err) {
		return 0, 0, 0, 0, 0, false, err
	}
	type owner struct {
		key ActionID
		tag string
	}
	type charges struct {
		pendingPayload, pendingIndex     int64
		committedPayload, committedIndex int64
		executable                       bool
	}
	// Committed sightings own no bytes. Use the suffix only for sizing.
	// The parser below still validates and accounts for every marker.
	hint := len(entries)
	sightingSuffix := "-" + strconv.Itoa(int(optionalCopySighting)) + "-" + optionalCommittedToken
	for _, e := range entries {
		if strings.HasSuffix(e.Name(), sightingSuffix) {
			hint--
		}
	}
	owners := make(map[owner]charges, hint)
	stored := make(map[string]int64)
	if tag != unknownOutputTag {
		stored[tag] = 0
	}
	for _, e := range entries {
		m, live, err := readOptionalMarker(dir, e)
		if err != nil {
			return 0, 0, 0, 0, 0, false, err
		}
		if !live {
			continue
		}
		if m.kind == optionalCopySighting {
			if m.key == key {
				sighted = true
			}
			continue
		}
		o := owner{m.key, m.tag}
		c := owners[o]
		if m.kind == optionalCopyExecutable {
			c.executable = true
		}
		if m.committed {
			c.committedPayload = max(c.committedPayload, m.payload)
			c.committedIndex = max(c.committedIndex, m.index)
		} else {
			c.pendingPayload = max(c.pendingPayload, m.payload)
			c.pendingIndex = max(c.pendingIndex, m.index)
		}
		owners[o] = c
		if m.tag != unknownOutputTag {
			stored[m.tag] = 0
		}
	}
	var forceRefresh [256]bool
	forceRefresh[key[0]] = true
	if idx, ok := tagShardIndex(tag); ok {
		forceRefresh[idx] = true
	}
	for t := range stored {
		if idx, ok := tagShardIndex(t); ok {
			forceRefresh[idx] = true
		}
	}
	err = b.walkUsageLocked(&forceRefresh, func(path, entry string, logical, blocks int64) {
		used = satAddInt64(used, logical)
		if path != entry {
			execUsed = satAddInt64(execUsed, logical)
		}
		allocated = satAddInt64(allocated, blocks)
		if len(stored) == 0 || !strings.HasSuffix(entry, optionalOutputFileSuffix) {
			return
		}
		name := filepath.Base(entry)
		if len(name) == hexSize+len(optionalOutputFileSuffix) {
			t := name[:hexSize]
			if _, tracked := stored[t]; tracked {
				stored[t] = logical
			}
		}
	})
	if err != nil {
		return 0, 0, 0, 0, 0, false, err
	}
	for o, c := range owners {
		have := stored[o.tag]
		committed := satAddInt64(max(0, c.committedPayload-have), c.committedIndex)
		pending := satAddInt64(max(0, c.pendingPayload-have), c.pendingIndex)
		charge := max(pending, committed)
		used = satAddInt64(used, charge)
		if c.executable {
			execUsed = satAddInt64(execUsed, charge)
		}
		if o == (owner{key, tag}) {
			same = charge
		}
	}
	return used, execUsed, allocated, same, stored[tag], sighted, nil
}

func (c *DiskCache) reserveOptional(key ActionID, size int64, kind optionalCopyKind, out *OutputID) (settle func(bool, int64), admitted bool) {
	return c.reserveOptionalWithTrust(key, size, kind, out, false)
}

func (c *DiskCache) reserveOptionalWithTrust(key ActionID, size int64, kind optionalCopyKind, out *OutputID, trustedFirstSight bool) (settle func(bool, int64), admitted bool) {
	if !c.optionalBudgetEnabled() {
		return releaseOptionalNoop, true
	}
	if size > math.MaxInt64-entrySize {
		return releaseOptionalNoop, false
	}
	b := c.budget.Load()
	unlockOutput, err := b.lockOutput(out)
	if err != nil {
		return releaseOptionalNoop, false
	}
	r, admitted := c.admitOptional(b, optionalMarker{key: key, tag: optionalOutputTag(out), payload: max(size, 0), index: entrySize, kind: kind}, trustedFirstSight)
	if !admitted {
		unlockOutput()
		return releaseOptionalNoop, false
	}
	var settled atomic.Bool
	return func(committed bool, actual int64) {
		if !settled.CompareAndSwap(false, true) {
			return
		}
		defer unlockOutput()
		c.settleOptional(b, r, committed, actual)
	}, true
}

type optionalReservation struct {
	marker optionalMarker
	path   string
}

func (c *DiskCache) admitOptional(b *optionalBudget, m optionalMarker, trustedFirstSight bool) (optionalReservation, bool) {
	b.mu.Lock()
	defer b.mu.Unlock()
	unlock, err := b.lock.Lock()
	if err != nil {
		return optionalReservation{}, false
	}
	defer unlock()
	used, execUsed, allocated, same, present, sighted, err := b.usageLocked(m.key, m.tag)
	if err != nil {
		return optionalReservation{}, false
	}
	c.noteFootprint(allocated)
	if m.kind == optionalCopyExecutable && sighted {
		b.rememberKeyLocked(m.key)
	}
	missing := m.payload
	if m.tag != unknownOutputTag && m.kind != optionalCopyExecutable {
		if missing = max(0, m.payload-present); missing == 0 {
			m.payload = 0
		}
		if info, err := os.Stat(c.fileName(m.key, "a")); err == nil && info.Mode().IsRegular() && info.Size() == entrySize {
			m.index = 0
		}
	}
	charged, unshared := missing+m.index, m.payload
	if same > 0 {
		unshared = 0
	}
	netCharge := max(0, charged-same)
	large := unshared > b.smallOptionalPayload()
	persistentSeen := trustedFirstSight || (large && b.optionalHistorySeen(m.key))
	withinExecCap := m.kind != optionalCopyExecutable || b.execLimit <= 0 || execUsed <= b.execLimit-netCharge
	if !b.admitLocked(m.key, unshared, netCharge, used, persistentSeen) || !withinExecCap {
		if large {
			b.noteOptionalHistory(m.key)
		}
		return optionalReservation{}, false
	}
	if large {
		b.noteOptionalHistory(m.key)
	}
	r := optionalReservation{marker: m}
	if charged > 0 {
		if r.path, err = b.createPendingMarker(m); err != nil {
			return optionalReservation{}, false
		}
	}
	b.pending++
	return r, true
}

func (b *optionalBudget) createPendingMarker(m optionalMarker) (string, error) {
	dir := filepath.Join(b.dir, optionalPendingDirName)
	if err := os.MkdirAll(dir, 0o777); err != nil {
		return "", err
	}
	f, err := os.CreateTemp(dir, m.name(strconv.Itoa(os.Getpid())+"."))
	if err != nil {
		return "", err
	}
	if err := f.Close(); err != nil {
		os.Remove(f.Name())
		return "", err
	}
	return f.Name(), nil
}

func (c *DiskCache) settleOptional(b *optionalBudget, r optionalReservation, committed bool, actual int64) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.pending--
	if r.path == "" {
		return
	}
	unlock, err := b.lock.Lock()
	if err != nil {
		return
	}
	defer unlock()
	if !committed {
		os.Remove(r.path)
		return
	}
	c.postCleanedOnExit.Store(false)
	// The next admission measures the files and outstanding charges under
	// the same lock. A failed marker update leaves the reservation in place.
	if r.marker.kind == optionalCopyExecutable {
		b.removeSightingsLocked(r.marker.key)
	}
	_, err = os.Stat(c.fileName(r.marker.key, "a"))
	if err == nil {
		os.Remove(r.path)
		return
	}
	if !os.IsNotExist(err) {
		return
	}
	m := r.marker
	if m.payload > 0 {
		m.payload = min(max(m.payload, actual), math.MaxInt64-m.index)
	}
	os.Rename(r.path, filepath.Join(b.dir, optionalPendingDirName, m.name(optionalCommittedToken)))
}

func (c *DiskCache) reserveOptionalWrite(key ActionID, size int64) (func(bool, int64), bool) {
	return c.reserveOptional(key, size, optionalCopyArchive, nil)
}

func (c *DiskCache) reserveOptionalExecutable(key ActionID, size int64, out *OutputID) (func(bool, int64), bool) {
	return c.reserveOptional(key, size, optionalCopyExecutable, out)
}

type optionalSighting struct {
	path    string
	key     ActionID
	modTime time.Time
}

func (b *optionalBudget) sightingsLocked() ([]optionalSighting, error) {
	dir := filepath.Join(b.dir, optionalPendingDirName)
	entries, err := os.ReadDir(dir)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, err
	}
	var out []optionalSighting
	for _, e := range entries {
		m, live, err := readOptionalMarker(dir, e)
		if err != nil || !live || m.kind != optionalCopySighting {
			continue
		}
		info, err := e.Info()
		if err != nil {
			continue
		}
		out = append(out, optionalSighting{path: filepath.Join(dir, e.Name()), key: m.key, modTime: info.ModTime()})
	}
	return out, nil
}

func (b *optionalBudget) removeSightingsLocked(key ActionID) {
	sightings, err := b.sightingsLocked()
	if err != nil {
		return
	}
	for _, s := range sightings {
		if s.key == key {
			os.Remove(s.path)
		}
	}
}

func (b *optionalBudget) pruneSightingsLocked(sightings []optionalSighting, bound int) {
	if bound <= 0 || len(sightings) < bound {
		return
	}
	type keyOldest struct {
		key     ActionID
		modTime time.Time
		path    string
	}
	byKey := make(map[ActionID]keyOldest, len(sightings))
	for _, s := range sightings {
		cur, ok := byKey[s.key]
		if !ok || s.modTime.Before(cur.modTime) || (s.modTime.Equal(cur.modTime) && s.path < cur.path) {
			byKey[s.key] = keyOldest{key: s.key, modTime: s.modTime, path: s.path}
		}
	}
	if len(byKey) < bound {
		return
	}
	ordered := make([]keyOldest, 0, len(byKey))
	for _, ko := range byKey {
		ordered = append(ordered, ko)
	}
	slices.SortFunc(ordered, func(a, b keyOldest) int {
		if c := a.modTime.Compare(b.modTime); c != 0 {
			return c
		}
		return strings.Compare(a.path, b.path)
	})
	evictKeys := make(map[ActionID]struct{}, len(ordered)-(bound-1))
	for i := 0; i <= len(ordered)-bound; i++ {
		evictKeys[ordered[i].key] = struct{}{}
	}
	for _, s := range sightings {
		if _, drop := evictKeys[s.key]; drop {
			os.Remove(s.path)
		}
	}
}

func (c *DiskCache) recordOptionalSighting(key ActionID, size int64) {
	if !c.optionalBudgetEnabled() {
		return
	}
	b := c.budget.Load()
	b.mu.Lock()
	defer b.mu.Unlock()
	b.rememberKeyLocked(key)
	unlock, err := b.lock.Lock()
	if err != nil {
		return
	}
	defer unlock()
	sightings, err := b.sightingsLocked()
	if err != nil {
		return
	}
	for _, s := range sightings {
		if s.key == key {
			return
		}
	}
	b.pruneSightingsLocked(sightings, len(b.ring))
	dir := filepath.Join(b.dir, optionalPendingDirName)
	if err := os.MkdirAll(dir, 0o777); err != nil {
		return
	}
	m := optionalMarker{key: key, tag: unknownOutputTag, payload: max(size, 0), index: entrySize, kind: optionalCopySighting}
	f, err := os.OpenFile(filepath.Join(dir, m.name(optionalCommittedToken)), os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o666)
	if err != nil {
		return
	}
	f.Close()
}

func ClearOptionalSightings(dir string) error {
	canonicalDir := canonicalCacheDir(dir)
	if _, err := os.Stat(canonicalDir); err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		return err
	}
	b := &optionalBudget{dir: canonicalDir, lock: lockedfile.MutexAt(filepath.Join(canonicalDir, optionalBudgetLockName))}
	b.mu.Lock()
	defer b.mu.Unlock()
	unlock, err := b.lock.Lock()
	if err != nil {
		return err
	}
	defer unlock()
	sightings, err := b.sightingsLocked()
	if err != nil {
		return err
	}
	var firstErr error
	for _, s := range sightings {
		if err := os.Remove(s.path); err != nil && !os.IsNotExist(err) && firstErr == nil {
			firstErr = err
		}
	}
	if err := os.RemoveAll(filepath.Join(canonicalDir, optionalHistoryDirName)); err != nil && firstErr == nil {
		firstErr = err
	}
	return firstErr
}
