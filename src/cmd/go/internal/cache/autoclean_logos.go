// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package cache

import (
	"bytes"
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

var legacySupersededProbeDirs = [...]string{
	"logos-gccid-v1",
	"logos-linkprobe-v1",
	"logos-linkprobe-v2",
	"logos-linkprobe-v3",
}

var activeProbeCacheDirs = [...]struct {
	dir        string
	tempPrefix string
}{
	{dir: "logos-gccid-v2", tempPrefix: "gccid-"},
	{dir: "logos-linkprobe-v4", tempPrefix: "probe-"},
}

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
	RemoveEntry(c, Subkey(actionID, "stdout"))
}

// RemoveEntry removes an action index entry when it is corrupt, dangling, or
// superseded so stale metadata does not linger on disk.
func RemoveEntry(c Cache, id ActionID) {
	dc, ok := c.(*DiskCache)
	if !ok || dc == nil || verify || id == (ActionID{}) {
		return
	}
	if err := os.Remove(dc.fileName(id, "a")); err == nil {
		dc.invalidateBudgetShard(id[0])
	}
}

// PutBytesDualNoVerify stores identical bytes under up to two action IDs (such
// as a link-input test ID and binary-content test ID) while hashing and writing
// the underlying output payload at most once.
func PutBytesDualNoVerify(c Cache, id1, id2 ActionID, data []byte) error {
	if id1 == (ActionID{}) {
		id1, id2 = id2, ActionID{}
	}
	if id1 == (ActionID{}) {
		return nil
	}
	if id2 == id1 {
		id2 = ActionID{}
	}
	out, size, err := PutNoVerify(c, id1, bytes.NewReader(data))
	if err != nil || id2 == (ActionID{}) {
		return err
	}
	if dc, ok := c.(*DiskCache); ok && dc != nil && !verify {
		return dc.putIndexEntry(id2, out, size, false)
	}
	_, _, err = PutNoVerify(c, id2, bytes.NewReader(data))
	return err
}

// cleanPostCompilationJunk reclaims control and staging junk left behind by
// completed or crashed builds at the end of a compilation command:
//   - dead-PID sweep leases in logos-active/
//   - expired dead-PID reservations and settled committed markers in optional-pending/
//   - stale .logos-tmp-d-* staging files, 0-byte truncated payloads, and stale
//     unlocked build-<ActionID>-a claim files in touched shards
//   - stale .tmp-* staging files and empty hash directories in logos-lowered/
//   - superseded legacy tool-probe directories and stale gccid-*/probe-* temp files
func (c *DiskCache) cleanPostCompilationJunk() {
	if c == nil || c.dir == "" {
		return
	}
	c.cleanPayloadStaging()
	c.cleanDeadSweepLeases()
	c.cleanSettledAndDeadPendingMarkers()
	c.cleanStaleLoweredStaging()
	c.cleanToolProbeStaging()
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

func (c *DiskCache) cleanToolProbeStaging() {
	c.sweepToolProbes(time.Time{}, false)
}

func (c *DiskCache) trimToolProbes(cutoff time.Time) {
	c.sweepToolProbes(cutoff, true)
}

func (c *DiskCache) sweepToolProbes(cutoff time.Time, expireOld bool) {
	if c == nil || c.dir == "" {
		return
	}
	for _, legacy := range legacySupersededProbeDirs {
		p := filepath.Join(c.dir, legacy)
		if info, err := os.Lstat(p); err == nil && info.IsDir() {
			_ = os.RemoveAll(p)
		}
	}
	now := c.now()
	for _, spec := range activeProbeCacheDirs {
		probeDir := filepath.Join(c.dir, spec.dir)
		info, err := os.Lstat(probeDir)
		if err != nil || !info.IsDir() {
			continue
		}
		entries, err := os.ReadDir(probeDir)
		if err != nil {
			continue
		}
		kept := 0
		for _, e := range entries {
			if e.IsDir() {
				kept++
				continue
			}
			name := e.Name()
			einfo, err := e.Info()
			if err != nil || !einfo.Mode().IsRegular() {
				kept++
				continue
			}
			if strings.HasPrefix(name, spec.tempPrefix) {
				if now.Sub(einfo.ModTime()) > staleLoweredTempAge {
					if os.Remove(filepath.Join(probeDir, name)) == nil {
						continue
					}
				}
				kept++
				continue
			}
			if expireOld && einfo.ModTime().Before(cutoff) {
				if os.Remove(filepath.Join(probeDir, name)) == nil {
					continue
				}
			}
			kept++
		}
		if kept == 0 {
			_ = os.Remove(probeDir)
		}
	}
}

// trimSubdirJunk cleans non-reusable shard files during DiskCache.Trim:
//   - stale abandoned .logos-tmp-d-* payload staging files
//   - stale 0-byte truncated <OutputID>-d files whose OutputID != sha256("")
//   - unlocked abandoned cold-compile claim files (build-<ActionID>-a)
//   - empty <OutputID>-d executable subdirectories with no payload inside
//   - dangling <ActionID>-a index files whose referenced <OutputID>-d payload
//     no longer exists on disk, regardless of index age.
//
// It returns true when the entry was handled (either removed or is a control/temp
// file that must not undergo normal cache entry age trimming).
func (c *DiskCache) trimSubdirJunk(subdir, name string) bool {
	if isShardPayloadTempFile(name) {
		path := filepath.Join(subdir, name)
		if info, err := os.Lstat(path); err == nil && !info.IsDir() && c.now().Sub(info.ModTime()) > stalePayloadTempAge {
			_ = os.Remove(path)
		}
		return true
	}
	const claimPrefix = "build-"
	const actionSuffix = "-a"
	const payloadSuffix = "-d"
	if strings.HasPrefix(name, claimPrefix) && strings.HasSuffix(name, actionSuffix) &&
		len(name) == len(claimPrefix)+hexSize+len(actionSuffix) &&
		lowerHex(name[len(claimPrefix):len(claimPrefix)+hexSize]) {
		_ = tryRemoveUnlockedBuildClaim(filepath.Join(subdir, name))
		return true
	}
	if len(name) == hexSize+len(payloadSuffix) && strings.HasSuffix(name, payloadSuffix) && lowerHex(name[:hexSize]) {
		dirPath := filepath.Join(subdir, name)
		if info, err := os.Lstat(dirPath); err == nil && c.now().Sub(info.ModTime()) > stalePayloadTempAge {
			if info.IsDir() {
				if entries, err := os.ReadDir(dirPath); err == nil && len(entries) == 0 {
					if os.Remove(dirPath) == nil {
						if idx, ok := tagShardIndex(name); ok {
							c.invalidateBudgetShard(byte(idx))
						}
						return true
					}
				}
			} else if info.Mode().IsRegular() && isBrokenZeroBytePayload(name, info.Size()) {
				if os.Remove(dirPath) == nil {
					if idx, ok := tagShardIndex(name); ok {
						c.invalidateBudgetShard(byte(idx))
					}
					return true
				}
			}
		}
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
