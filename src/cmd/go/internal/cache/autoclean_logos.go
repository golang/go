// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package cache

import (
	"encoding/hex"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"time"

	"cmd/go/internal/lockedfile"
)

const staleLoweredTempAge = 5 * time.Minute

// PutLinkOutput caches linker stdout or diagnostics for a subkey of a link
// action. When data is empty (the common silent link case) and verify mode is
// off, it removes any pre-existing stale warning index instead of writing a
// 4 KiB action index file pointing to an empty output payload.
func PutLinkOutput(c Cache, id ActionID, data []byte) error {
	if dc, ok := c.(*DiskCache); ok && len(data) == 0 && !verify {
		err := os.Remove(dc.fileName(id, "a"))
		if err == nil {
			dc.invalidateBudgetShard(id[0])
			return nil
		}
		if errors.Is(err, fs.ErrNotExist) {
			return nil
		}
	}
	return PutBytes(c, id, data)
}

// DiscardCompilerOutput removes a cached compiler stdout index when the
// associated main archive write was skipped or failed, preventing orphaned
// diagnostic entries that cannot be reused.
func DiscardCompilerOutput(c Cache, actionID ActionID) {
	dc, ok := c.(*DiskCache)
	if !ok || dc == nil || verify {
		return
	}
	id := Subkey(actionID, "stdout")
	if err := os.Remove(dc.fileName(id, "a")); err == nil {
		dc.invalidateBudgetShard(id[0])
	}
}

// cleanPostCompilationJunk reclaims control and staging junk left behind by
// completed or crashed builds at the end of a compilation command:
//   - dead-PID sweep leases in logos-active/
//   - expired dead-PID reservations and settled committed markers in optional-pending/
//   - stale .tmp-* staging files and empty hash directories in logos-lowered/
func (c *DiskCache) cleanPostCompilationJunk() {
	if c == nil || c.dir == "" {
		return
	}
	c.cleanDeadSweepLeases()
	c.cleanSettledAndDeadPendingMarkers()
	c.cleanStaleLoweredStaging()
}

func (c *DiskCache) cleanDeadSweepLeases() {
	dir := filepath.Join(c.dir, sweepActiveDirName)
	entries, err := os.ReadDir(dir)
	if err != nil {
		return
	}
	ownBase := ""
	if c.sweepLease != "" {
		ownBase = filepath.Base(c.sweepLease)
	}
	for _, e := range entries {
		name := e.Name()
		if name == ownBase || e.IsDir() {
			continue
		}
		if optionalOwnerGone(name) {
			_ = os.Remove(filepath.Join(dir, name))
		}
	}
}

func (c *DiskCache) cleanSettledAndDeadPendingMarkers() {
	dir := filepath.Join(c.dir, optionalPendingDirName)
	entries, err := os.ReadDir(dir)
	if err != nil || len(entries) == 0 {
		return
	}
	now := c.now()
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		m, token, err := parseOptionalMarkerName(e.Name())
		if err != nil {
			continue
		}
		if !m.committed {
			info, err := e.Info()
			if err == nil && now.Sub(info.ModTime()) > optionalPendingTTL && optionalOwnerGone(token) {
				_ = os.Remove(filepath.Join(dir, e.Name()))
			}
			continue
		}
		if m.kind == optionalCopySighting {
			continue
		}
		// Only reap a committed marker once its final <ActionID>-a index record
		// is durably visible on disk so in-flight writers between copy commit and
		// putIndexEntry remain accounted against the optional budget.
		if info, err := os.Stat(c.fileName(m.key, "a")); err == nil && info.Mode().IsRegular() && info.Size() == entrySize {
			_ = os.Remove(filepath.Join(dir, e.Name()))
		}
	}
}

func (c *DiskCache) cleanStaleLoweredStaging() {
	root := filepath.Join(c.dir, "logos-lowered")
	info, err := os.Lstat(root)
	if err != nil || !info.IsDir() {
		return
	}
	guard, guardErr := lockedfile.Edit(filepath.Join(root, ".lock"))
	if guardErr != nil {
		if !errors.Is(guardErr, errors.ErrUnsupported) {
			return
		}
		guard = nil
	}
	if guard != nil {
		defer guard.Close()
	}
	entries, err := os.ReadDir(root)
	if err != nil {
		return
	}
	now := c.now()
	for _, e := range entries {
		name := e.Name()
		if !e.IsDir() || len(name) != hexSize || !lowerHex(name) {
			continue
		}
		hashDir := filepath.Join(root, name)
		subEntries, err := os.ReadDir(hashDir)
		if err != nil {
			continue
		}
		kept := 0
		for _, se := range subEntries {
			sname := se.Name()
			if !se.IsDir() && strings.HasPrefix(sname, ".tmp-") {
				if sinfo, err := se.Info(); err == nil && now.Sub(sinfo.ModTime()) > staleLoweredTempAge {
					if os.Remove(filepath.Join(hashDir, sname)) == nil {
						continue
					}
				}
			}
			kept++
		}
		if kept == 0 {
			_ = os.Remove(hashDir)
		}
	}
}

// trimSubdirJunk cleans non-reusable shard files during DiskCache.Trim:
//   - unlocked abandoned cold-compile claim files (build-<ActionID>-a)
//   - dangling <ActionID>-a index files whose referenced <OutputID>-d payload
//     no longer exists on disk, regardless of index age.
//
// It returns true when the entry was handled (either removed or is a build-*
// claim file that must not undergo normal cache entry age trimming).
func (c *DiskCache) trimSubdirJunk(subdir, name string) bool {
	const claimPrefix = "build-"
	const actionSuffix = "-a"
	if strings.HasPrefix(name, claimPrefix) && strings.HasSuffix(name, actionSuffix) &&
		len(name) == len(claimPrefix)+hexSize+len(actionSuffix) &&
		lowerHex(name[len(claimPrefix):len(claimPrefix)+hexSize]) {
		_ = tryRemoveUnlockedBuildClaim(filepath.Join(subdir, name))
		return true
	}
	if len(name) == hexSize+len(actionSuffix) && strings.HasSuffix(name, actionSuffix) && lowerHex(name[:hexSize]) {
		var id ActionID
		if _, err := hex.Decode(id[:], []byte(name[:hexSize])); err != nil {
			return false
		}
		entryPath := filepath.Join(subdir, name)
		parsed, err := readManagedAction(entryPath, id)
		if err != nil {
			return false
		}
		if _, err := os.Lstat(c.fileName(parsed.OutputID, "d")); errors.Is(err, fs.ErrNotExist) {
			if os.Remove(entryPath) == nil {
				c.invalidateBudgetShard(id[0])
			}
			return true
		}
	}
	return false
}
