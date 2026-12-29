// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package cache

import (
	"bytes"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strconv"
	"syscall"
	"testing"
	"time"
)

func allowUnlimitedFreeSpace(c *DiskCache) {
	c.freeSpace.mu.Lock()
	defer c.freeSpace.mu.Unlock()
	c.freeSpace.customLimits = true
	c.freeSpace.minFreeBytes = 0
	c.freeSpace.recheckBytes = 1 << 30
	c.freeSpace.largeWriteBytes = 1 << 30
	c.freeSpace.availableFn = func(string) (uint64, bool) { return 64 << 30, true }
	c.freeSpace.checked = false
	c.freeSpace.known = false
}

func TestPutLinkOutputSkipsSilentIndexAndClearsStaleWarning(t *testing.T) {
	dir := t.TempDir()
	c, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	linkID := ActionID{0x12, 0x34, 0x56}
	subID := Subkey(linkID, "link-stdout")

	// Silent link writes zero index file to GOCACHE.
	if err := PutLinkOutput(c, subID, nil); err != nil {
		t.Fatalf("PutLinkOutput(nil): %v", err)
	}
	if _, err := os.Lstat(c.fileName(subID, "a")); !errors.Is(err, fs.ErrNotExist) {
		t.Fatalf("silent PutLinkOutput created index file: err=%v", err)
	}

	// Link with warning stores diagnostic bytes.
	warn := []byte("ld: warning: duplicate symbol\n")
	if err := PutLinkOutput(c, subID, warn); err != nil {
		t.Fatalf("PutLinkOutput(warn): %v", err)
	}
	got, _, err := GetBytes(c, subID)
	if err != nil || !bytes.Equal(got, warn) {
		t.Fatalf("GetBytes after warning = (%q, %v), want %q", got, err, warn)
	}

	// Subsequent silent relink removes the stale warning index.
	if err := PutLinkOutput(c, subID, nil); err != nil {
		t.Fatalf("second PutLinkOutput(nil): %v", err)
	}
	if _, _, err := GetBytes(c, subID); err == nil {
		t.Fatal("stale link warning survived silent PutLinkOutput")
	}

	// DiscardCompilerOutput removes orphan compiler stdout entries.
	compID := ActionID{0x78, 0x9a, 0xbc}
	if err := PutCompilerOutput(c, compID, []byte("pkg.go:1: warning\n")); err != nil {
		t.Fatal(err)
	}
	DiscardCompilerOutput(c, compID)
	if _, _, err := GetBytes(c, Subkey(compID, "stdout")); err == nil {
		t.Fatal("orphan compiler stdout survived DiscardCompilerOutput")
	}
}

func TestPostCompilationJunkAutoCleanedOnClose(t *testing.T) {
	dir := t.TempDir()
	c, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	allowUnlimitedFreeSpace(c)
	if err := c.enableReuseSweep(64 << 20); err != nil {
		t.Fatal(err)
	}
	if !c.configureOptionalBudgetTrial(64<<20, 32, nil) {
		t.Fatal("configureOptionalBudgetTrial failed")
	}

	// 1. Dead-PID lease in logos-active/ (plus live own lease that must survive until Close).
	deadLease := filepath.Join(dir, sweepActiveDirName, "999999999.deadlease")
	if err := os.WriteFile(deadLease, nil, 0o666); err != nil {
		t.Fatal(err)
	}

	// 2. Settled committed marker whose <ActionID>-a already exists on disk,
	// plus an unsettled committed marker (no <ActionID>-a yet) that must be kept,
	// plus an expired dead-PID pending reservation that must be reaped.
	settledKey := ActionID{0x21, 0x22, 0x23}
	if _, _, err := c.PutOptional(settledKey, bytes.NewReader([]byte("settled-archive"))); err != nil {
		t.Fatal(err)
	}
	pendingDir := filepath.Join(dir, optionalPendingDirName)
	if err := os.MkdirAll(pendingDir, 0o777); err != nil {
		t.Fatal(err)
	}
	unsettledKey := ActionID{0x31, 0x32, 0x33}
	unsettledMarker := filepath.Join(pendingDir, optionalMarker{
		key:     unsettledKey,
		tag:     unknownOutputTag,
		payload: 64,
		index:   entrySize,
		kind:    optionalCopyArchive,
	}.name(optionalCommittedToken))
	if err := os.WriteFile(unsettledMarker, nil, 0o666); err != nil {
		t.Fatal(err)
	}
	expiredDeadMarker := filepath.Join(pendingDir, optionalMarker{
		key:     ActionID{0x41, 0x42, 0x43},
		tag:     unknownOutputTag,
		payload: 64,
		index:   entrySize,
		kind:    optionalCopyArchive,
	}.name("999999999.1"))
	if err := os.WriteFile(expiredDeadMarker, nil, 0o666); err != nil {
		t.Fatal(err)
	}
	oldPending := time.Now().Add(-optionalPendingTTL - time.Minute)
	if err := os.Chtimes(expiredDeadMarker, oldPending, oldPending); err != nil {
		t.Fatal(err)
	}
	liveSelfMarker := filepath.Join(pendingDir, optionalMarker{
		key:     ActionID{0x51, 0x52, 0x53},
		tag:     unknownOutputTag,
		payload: 64,
		index:   entrySize,
		kind:    optionalCopyArchive,
	}.name(strconv.Itoa(os.Getpid())+".1"))
	if err := os.WriteFile(liveSelfMarker, nil, 0o666); err != nil {
		t.Fatal(err)
	}

	// 3. Stale .tmp-* file + empty hash directory in logos-lowered/, plus valid lowered file.
	emptyHashDir := filepath.Join(dir, "logos-lowered", fmt.Sprintf("%064x", 1))
	if err := os.MkdirAll(emptyHashDir, 0o777); err != nil {
		t.Fatal(err)
	}
	staleTmp := filepath.Join(emptyHashDir, ".tmp-abandoned")
	if err := os.WriteFile(staleTmp, []byte("partial"), 0o600); err != nil {
		t.Fatal(err)
	}
	staleTime := time.Now().Add(-10 * time.Minute)
	if err := os.Chtimes(staleTmp, staleTime, staleTime); err != nil {
		t.Fatal(err)
	}
	validHashDir := filepath.Join(dir, "logos-lowered", fmt.Sprintf("%064x", 2))
	if err := os.MkdirAll(validHashDir, 0o777); err != nil {
		t.Fatal(err)
	}
	validLowered := filepath.Join(validHashDir, "foo.go")
	if err := os.WriteFile(validLowered, []byte("package foo\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	if err := c.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}

	if _, err := os.Lstat(deadLease); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("dead sweep lease survived Close: err=%v", err)
	}
	settledCommittedPrefix := fmt.Sprintf("%x-", settledKey)
	entries, _ := os.ReadDir(pendingDir)
	for _, e := range entries {
		if len(e.Name()) >= len(settledCommittedPrefix) && e.Name()[:len(settledCommittedPrefix)] == settledCommittedPrefix {
			t.Errorf("settled committed marker %s survived Close", e.Name())
		}
	}
	if _, err := os.Lstat(expiredDeadMarker); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("expired dead-PID reservation survived Close: err=%v", err)
	}
	if _, err := os.Lstat(unsettledMarker); err != nil {
		t.Errorf("unsettled committed marker was removed prematurely: %v", err)
	}
	if _, err := os.Lstat(liveSelfMarker); err != nil {
		t.Errorf("live current-PID reservation was removed prematurely: %v", err)
	}
	if _, err := os.Lstat(emptyHashDir); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("empty stale logos-lowered hash dir survived Close: err=%v", err)
	}
	if _, err := os.Lstat(validLowered); err != nil {
		t.Errorf("valid logos-lowered file removed on Close: %v", err)
	}
}

func TestTrimSubdirRemovesUnlockedBuildClaimsAndDanglingActions(t *testing.T) {
	dir := t.TempDir()
	c, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	// Valid entry that must survive.
	validID := ActionID{0x0a, 0x11, 0x22}
	if err := PutBytes(c, validID, []byte("valid-payload")); err != nil {
		t.Fatal(err)
	}

	// Fresh dangling action index whose <OutputID>-d was deleted.
	danglingID := ActionID{0x0a, 0x33, 0x44}
	if err := PutBytes(c, danglingID, []byte("soon-missing-payload")); err != nil {
		t.Fatal(err)
	}
	danglingEntry, err := c.get(danglingID)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(c.fileName(danglingEntry.OutputID, "d")); err != nil {
		t.Fatal(err)
	}

	// Unlocked abandoned build-<id>-a claim file in shard 0a.
	unlockedClaimID := ActionID{0x0a, 0x55, 0x66}
	unlockedClaimPath := filepath.Join(dir, "0a", fmt.Sprintf("build-%x-a", unlockedClaimID))
	if err := os.WriteFile(unlockedClaimPath, nil, 0o666); err != nil {
		t.Fatal(err)
	}

	// Actively flock-held build-<id>-a claim file in shard 0a that MUST NOT be removed.
	lockedClaimID := ActionID{0x0a, 0x77, 0x88}
	lockedClaimPath := filepath.Join(dir, "0a", fmt.Sprintf("build-%x-a", lockedClaimID))
	lockedFile, err := os.OpenFile(lockedClaimPath, os.O_CREATE|os.O_RDWR, 0o666)
	if err != nil {
		t.Fatal(err)
	}
	defer lockedFile.Close()
	if err := syscall.Flock(int(lockedFile.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		t.Fatal(err)
	}
	defer func() { _ = syscall.Flock(int(lockedFile.Fd()), syscall.LOCK_UN) }()

	// Force Trim to execute.
	_ = os.Remove(filepath.Join(dir, "trim.txt"))
	if err := c.Trim(); err != nil {
		t.Fatal(err)
	}

	if _, err := os.Lstat(unlockedClaimPath); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("unlocked abandoned build claim survived Trim: err=%v", err)
	}
	if _, err := os.Lstat(lockedClaimPath); err != nil {
		t.Errorf("actively locked build claim was removed during Trim: %v", err)
	}
	if _, err := os.Lstat(c.fileName(danglingID, "a")); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("dangling action index survived Trim: err=%v", err)
	}
	if _, _, err := GetBytes(c, validID); err != nil {
		t.Errorf("valid cache entry lost during Trim: %v", err)
	}
}

func TestIncrementalShardUsageCacheMatchesFullScan(t *testing.T) {
	dir := t.TempDir()
	c, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	allowUnlimitedFreeSpace(c)
	if !c.configureOptionalBudgetTrial(64<<20, 64, nil) {
		t.Fatal("configureOptionalBudgetTrial failed")
	}

	quiescent := time.Now().Add(-10 * time.Second)
	for i := range byte(16) {
		key := ActionID{i * 15, i + 1, 9}
		payload := bytes.Repeat([]byte{i + 1}, 2048+int(i)*128)
		if _, _, err := c.PutOptional(key, bytes.NewReader(payload)); err != nil {
			t.Fatalf("seed PutOptional(%d): %v", i, err)
		}
	}
	for i := range 256 {
		shardDir := filepath.Join(dir, shardHexNames[i])
		_ = os.Chtimes(shardDir, quiescent, quiescent)
	}

	b := c.budget.Load()
	b.mu.Lock()
	unlock, err := b.lock.Lock()
	if err != nil {
		b.mu.Unlock()
		t.Fatal(err)
	}

	used1, _, alloc1, _, _, _, err := b.usageLocked(ActionID{0xaa}, unknownOutputTag)
	if err != nil {
		unlock()
		b.mu.Unlock()
		t.Fatal(err)
	}
	used2, _, alloc2, _, _, _, err := b.usageLocked(ActionID{0xbb}, unknownOutputTag)
	if err != nil {
		unlock()
		b.mu.Unlock()
		t.Fatal(err)
	}

	var wantUsed, wantAlloc int64
	if err := listManagedFiles(dir, func(f managedFile) {
		wantUsed += f.size.logical
		wantAlloc += f.size.allocated
	}); err != nil {
		unlock()
		b.mu.Unlock()
		t.Fatal(err)
	}
	unlock()
	b.mu.Unlock()

	if used1 != wantUsed || used2 != wantUsed || alloc1 != wantAlloc || alloc2 != wantAlloc {
		t.Fatalf("cached usage = (%d,%d) then (%d,%d); full scan = (%d,%d)",
			used1, alloc1, used2, alloc2, wantUsed, wantAlloc)
	}

	// Mutating a cached shard via DiskCache invalidates that shard immediately.
	newKey := ActionID{0x00, 0x99, 0x77}
	if _, _, err := c.PutOptional(newKey, bytes.NewReader(bytes.Repeat([]byte("z"), 4096))); err != nil {
		t.Fatal(err)
	}
	b.mu.Lock()
	unlock, err = b.lock.Lock()
	if err != nil {
		b.mu.Unlock()
		t.Fatal(err)
	}
	used3, _, alloc3, _, _, _, err := b.usageLocked(ActionID{0xcc}, unknownOutputTag)
	var wantUsed3, wantAlloc3 int64
	_ = listManagedFiles(dir, func(f managedFile) {
		wantUsed3 += f.size.logical
		wantAlloc3 += f.size.allocated
	})
	unlock()
	b.mu.Unlock()
	if err != nil || used3 != wantUsed3 || alloc3 != wantAlloc3 {
		t.Fatalf("after shard mutation: cached=(%d,%d) err=%v, want=(%d,%d)",
			used3, alloc3, err, wantUsed3, wantAlloc3)
	}
}

func BenchmarkPopulatedCacheUsageScan(b *testing.B) {
	dir := b.TempDir()
	c, err := Open(dir)
	if err != nil {
		b.Fatal(err)
	}
	defer c.Close()
	allowUnlimitedFreeSpace(c)
	if !c.configureOptionalBudgetTrial(512<<20, 64, nil) {
		b.Fatal("configureOptionalBudgetTrial failed")
	}

	for i := range 1024 {
		var key ActionID
		key[0] = byte(i)
		key[1] = byte(i >> 8)
		key[2] = 0x5a
		payload := []byte(fmt.Sprintf("populated-archive-payload-%04d", i))
		if err := PutBytes(c, key, payload); err != nil {
			b.Fatal(err)
		}
	}
	quiescent := time.Now().Add(-5 * time.Second)
	for i := range 256 {
		_ = os.Chtimes(filepath.Join(dir, shardHexNames[i]), quiescent, quiescent)
	}

	b.Run("Full256ShardWalk", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			var total int64
			if err := listManagedFiles(dir, func(f managedFile) {
				total += f.size.allocated
			}); err != nil {
				b.Fatal(err)
			}
		}
	})

	b.Run("IncrementalShardCache", func(b *testing.B) {
		budget := c.budget.Load()
		budget.mu.Lock()
		defer budget.mu.Unlock()
		var force [256]bool
		force[0x42] = true
		if err := budget.listManagedCachedLocked(&force, func(managedFile) {}); err != nil {
			b.Fatal(err)
		}
		b.ReportAllocs()
		for b.Loop() {
			var total int64
			if err := budget.listManagedCachedLocked(&force, func(f managedFile) {
				total += f.size.allocated
			}); err != nil {
				b.Fatal(err)
			}
		}
	})
}

func TestToolProbeAutoCleanAndTrim(t *testing.T) {
	dir := t.TempDir()
	c, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	now := time.Unix(1750000000, 0)
	c.now = func() time.Time { return now }

	// 1. Legacy superseded probe directories must be removed on Close().
	for _, legacy := range []string{"logos-gccid-v1", "logos-linkprobe-v1", "logos-linkprobe-v2", "logos-linkprobe-v3"} {
		legacyFile := filepath.Join(dir, legacy, "old.json")
		if err := os.MkdirAll(filepath.Dir(legacyFile), 0o777); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(legacyFile, []byte("{}"), 0o666); err != nil {
			t.Fatal(err)
		}
	}

	// 2. Active probe directories with stale temp files (>5m), fresh temp files (<5m),
	// active entries (<5d), and expired entries (>5d+1h).
	gccDir := filepath.Join(dir, "logos-gccid-v2")
	linkDir := filepath.Join(dir, "logos-linkprobe-v4")
	for _, d := range []string{gccDir, linkDir} {
		if err := os.MkdirAll(d, 0o777); err != nil {
			t.Fatal(err)
		}
	}
	staleGccTmp := filepath.Join(gccDir, "gccid-abandoned")
	freshGccTmp := filepath.Join(gccDir, "gccid-inflight")
	activeGccEntry := filepath.Join(gccDir, "active.json")
	expiredGccEntry := filepath.Join(gccDir, "expired.json")

	staleLinkTmp := filepath.Join(linkDir, "probe-abandoned")
	expiredLinkOnly := filepath.Join(linkDir, "expired-probe")

	for _, p := range []string{staleGccTmp, freshGccTmp, activeGccEntry, expiredGccEntry, staleLinkTmp, expiredLinkOnly} {
		if err := os.WriteFile(p, []byte("{}"), 0o666); err != nil {
			t.Fatal(err)
		}
	}
	staleTmpTime := now.Add(-10 * time.Minute)
	freshTmpTime := now.Add(-1 * time.Minute)
	activeTime := now.Add(-24 * time.Hour)
	expiredTime := now.Add(-trimLimit - 2*mtimeInterval)

	for p, mt := range map[string]time.Time{
		staleGccTmp:     staleTmpTime,
		freshGccTmp:     freshTmpTime,
		activeGccEntry:  activeTime,
		expiredGccEntry: expiredTime,
		staleLinkTmp:    staleTmpTime,
		expiredLinkOnly: expiredTime,
	} {
		if err := os.Chtimes(p, mt, mt); err != nil {
			t.Fatal(err)
		}
	}

	// Seed recent trim.txt so Close() runs ONLY post-compilation cleanup (not 5-day Trim()).
	if err := os.WriteFile(filepath.Join(dir, "trim.txt"), []byte(strconv.FormatInt(now.Unix(), 10)), 0o666); err != nil {
		t.Fatal(err)
	}
	if err := c.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}

	for _, legacy := range []string{"logos-gccid-v1", "logos-linkprobe-v1", "logos-linkprobe-v2", "logos-linkprobe-v3"} {
		if _, err := os.Lstat(filepath.Join(dir, legacy)); !errors.Is(err, fs.ErrNotExist) {
			t.Errorf("legacy superseded probe dir %s survived Close: err=%v", legacy, err)
		}
	}
	if _, err := os.Lstat(staleGccTmp); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("stale gccid-* temp survived Close: err=%v", err)
	}
	if _, err := os.Lstat(staleLinkTmp); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("stale probe-* temp survived Close: err=%v", err)
	}
	for _, keep := range []string{freshGccTmp, activeGccEntry, expiredGccEntry, expiredLinkOnly} {
		if _, err := os.Lstat(keep); err != nil {
			t.Errorf("post-compilation cleanup removed non-temp or fresh file %s: %v", keep, err)
		}
	}

	// Force Trim(): expired entries must be removed, active/fresh entries kept, and emptied linkDir removed.
	_ = os.Remove(filepath.Join(dir, "trim.txt"))
	if err := c.Trim(); err != nil {
		t.Fatalf("Trim: %v", err)
	}
	if _, err := os.Lstat(expiredGccEntry); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("expired gccid entry survived Trim: err=%v", err)
	}
	if _, err := os.Lstat(expiredLinkOnly); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("expired linkprobe entry survived Trim: err=%v", err)
	}
	if _, err := os.Lstat(linkDir); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("empty logos-linkprobe-v4 dir survived Trim: err=%v", err)
	}
	for _, keep := range []string{freshGccTmp, activeGccEntry} {
		if _, err := os.Lstat(keep); err != nil {
			t.Errorf("Trim removed active/fresh entry %s: %v", keep, err)
		}
	}
}

func TestPostSweepWritesReArmExitAutoCleanAndReapUnlockedClaims(t *testing.T) {
	dir := t.TempDir()
	c, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	allowUnlimitedFreeSpace(c)
	if !c.configureOptionalBudgetTrial(64<<20, 32, nil) {
		t.Fatal("configureOptionalBudgetTrial failed")
	}

	// Simulate mid-command FinishReuseSweep (as in `logos list -compiled` before hints caching).
	c.finishReuseSweep()
	if !c.postCleanedOnExit.Load() {
		t.Fatal("expected finishReuseSweep to mark postCleanedOnExit=true")
	}

	// Place a stale (>5m) unlocked build claim in action shard 0x4a, then write an optional entry in shard 0x4a.
	claimID := ActionID{0x4a, 0x11, 0x22}
	shardDir := filepath.Join(dir, "4a")
	if err := os.MkdirAll(shardDir, 0o777); err != nil {
		t.Fatal(err)
	}
	staleClaim := filepath.Join(shardDir, fmt.Sprintf("build-%x-a", claimID))
	if err := os.WriteFile(staleClaim, nil, 0o666); err != nil {
		t.Fatal(err)
	}
	old := time.Now().Add(-10 * time.Minute)
	if err := os.Chtimes(staleClaim, old, old); err != nil {
		t.Fatal(err)
	}

	postSweepKey := ActionID{0x4a, 0x33, 0x44}
	if _, _, err := c.PutOptional(postSweepKey, bytes.NewReader([]byte("post-sweep-hints-payload"))); err != nil {
		t.Fatalf("PutOptional after sweep: %v", err)
	}
	if c.postCleanedOnExit.Load() {
		t.Fatal("expected post-sweep write to re-arm postCleanedOnExit=false")
	}

	// releaseAtExit() must reap both the settled committed marker and the stale unlocked build claim.
	c.releaseAtExit()

	if _, err := os.Lstat(staleClaim); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("stale unlocked build claim survived releaseAtExit: err=%v", err)
	}
	pendingDir := filepath.Join(dir, optionalPendingDirName)
	prefix := fmt.Sprintf("%x-", postSweepKey)
	entries, _ := os.ReadDir(pendingDir)
	for _, e := range entries {
		if len(e.Name()) >= len(prefix) && e.Name()[:len(prefix)] == prefix {
			t.Errorf("post-sweep settled committed marker %s survived releaseAtExit", e.Name())
		}
	}
}
