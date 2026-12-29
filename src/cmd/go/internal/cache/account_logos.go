// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package cache

import (
	"encoding/hex"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"time"
)

// ScanOptions controls a read-only cache scan. Nil callbacks select no
// protection and the current wall clock.
type ScanOptions struct {
	IsProtected func(path string, info fs.FileInfo) bool
	Now         func() time.Time
}

// DiskUsageSnapshot describes stored files, not the sizes claimed by actions.
//
// Each regular file is counted once across three disjoint top-level groups:
//   - Managed: Actions, Payloads, and Executables (Protected is a subset of Managed).
//   - Unmanaged: Fuzz and Unclassified (including README, lowered Go files under
//     logos-lowered/, and non-canonical or misplaced shard entries).
//   - Control: internal coordination, sweep, and admission metadata files
//     (trim.txt, testexpire.txt, log.txt, logos-sweep.txt, lock files, active
//     sweep leases, optional-budget reservations/history/locks, logos-lowered/.lock,
//     and per-shard cold-build claim locks).
//
// Missing, misplaced, and unreferenced outputs are observations, not instructions
// to remove files.
type DiskUsageSnapshot struct {
	Root       string
	ScannedAt  time.Time
	Complete   bool
	ScanErrors []string

	Actions, Payloads, Executables UsageCounts
	Fuzz, Unclassified, Control    UsageCounts
	Managed, Protected, Unmanaged  UsageCounts

	SymlinksSkipped, HardLinksDeduplicated int64
	MissingTargets, UnreferencedPayloads   int64
	MisplacedEntries, IncompleteEntries    int64
}

// CanAuthorizeEviction reports whether the scan is complete enough for policy use.
func (s *DiskUsageSnapshot) CanAuthorizeEviction() bool {
	return s != nil && s.Complete && len(s.ScanErrors) == 0
}

type outputObservation struct {
	refs    int64
	present bool
}

type usageScan struct {
	DiskUsageSnapshot
	opts    ScanOptions
	files   fileInventory
	outputs map[OutputID]outputObservation
	samples []scanSample
}

type scanSample struct {
	path string
	info fs.FileInfo
}

type scanEntry struct {
	path       string
	info       fs.FileInfo
	bucket     *UsageCounts
	shard      string
	controlDir string
	id         OutputID
	executable bool
}

// ScanDiskCache measures dir without initializing the cache or marking entries used.
func ScanDiskCache(dir string, opts ScanOptions) (DiskUsageSnapshot, error) {
	now := opts.Now
	if now == nil {
		now = time.Now
	}
	s := usageScan{opts: opts, outputs: make(map[OutputID]outputObservation)}
	s.Root, s.ScannedAt = dir, now()
	err := s.scanRoot(dir)
	if err != nil {
		s.ScanErrors = append(s.ScanErrors, err.Error())
	} else {
		for _, out := range s.outputs {
			if !out.present {
				s.MissingTargets += out.refs
			} else if out.refs == 0 {
				s.UnreferencedPayloads++
			}
		}
	}
	s.Complete = len(s.ScanErrors) == 0
	return s.DiskUsageSnapshot, err
}

func (s *usageScan) scanRoot(dir string) error {
	if dir != "" {
		dir = filepath.Clean(dir)
	}
	info, err := os.Lstat(dir)
	if err != nil {
		return err
	}
	if info.Mode()&fs.ModeSymlink != 0 {
		s.SymlinksSkipped++
	}
	if !info.IsDir() {
		return fmt.Errorf("cache root %s is not a directory", dir)
	}
	root, err := os.OpenRoot(dir)
	if err != nil {
		return err
	}
	defer root.Close()
	if err := s.walk(root, scanEntry{path: dir, info: info}); err != nil {
		return err
	}
	for _, sample := range s.samples {
		name, err := filepath.Rel(dir, sample.path)
		if err != nil {
			return err
		}
		if err := checkSample(name, sample.info, root.Lstat); err != nil {
			return err
		}
	}
	return checkSample(dir, info, os.Lstat)
}

func checkSample(name string, before fs.FileInfo, stat func(string) (fs.FileInfo, error)) error {
	after, err := stat(name)
	if err != nil {
		return err
	}
	if before.Mode().Type() != after.Mode().Type() || !os.SameFile(before, after) || before.Size() != after.Size() || !before.ModTime().Equal(after.ModTime()) {
		return fmt.Errorf("cache entry %s changed during scan", name)
	}
	return nil
}

func (s *usageScan) walk(dir *os.Root, parent scanEntry) error {
	if err := checkSample(".", parent.info, dir.Stat); err != nil {
		return err
	}
	f, err := dir.Open(".")
	if err != nil {
		return err
	}
	entries, err := f.ReadDir(-1)
	f.Close()
	if err != nil {
		return err
	}
	var singleRegular bool
	for _, entry := range entries {
		info, err := dir.Lstat(entry.Name())
		if err != nil {
			return err
		}
		singleRegular = len(entries) == 1 && info.Mode().IsRegular()
		child := scanEntry{path: filepath.Join(parent.path, entry.Name()), info: info, bucket: parent.bucket}
		if info.IsDir() || info.Mode().IsRegular() {
			s.samples = append(s.samples, scanSample{path: child.path, info: info})
		}
		if child.bucket == nil {
			s.classify(&child, parent.shard, parent.controlDir)
		}
		if err := s.visit(dir, child); err != nil {
			return err
		}
	}
	if parent.executable {
		if singleRegular {
			s.recordOutput(parent.id)
		} else {
			s.IncompleteEntries++
		}
	}
	return nil
}

func (s *usageScan) classify(child *scanEntry, shard, controlDir string) {
	name := child.info.Name()
	child.bucket = &s.Unclassified
	if controlDir != "" {
		if child.info.Mode().IsRegular() && isControlChildFile(controlDir, name) {
			child.bucket = &s.Control
		}
		return
	}
	if shard == "" {
		if child.info.Mode().IsRegular() && isTopLevelControlFile(name) {
			child.bucket = &s.Control
			return
		}
		if child.info.IsDir() {
			switch name {
			case "fuzz":
				child.bucket = &s.Fuzz
				return
			case sweepActiveDirName, optionalPendingDirName, optionalHistoryDirName, optionalOutputLockDirName, "logos-lowered":
				child.controlDir = name
				child.bucket = nil
				return
			}
		}
		if len(name) == 2 && lowerHex(name) {
			child.shard = name
			if child.info.IsDir() {
				child.bucket = nil
			}
		}
		return
	}
	if child.info.Mode().IsRegular() && (isShardBuildClaimFile(shard, name) || isShardPayloadTempFile(name)) {
		child.bucket = &s.Control
		return
	}
	if len(name) != hexSize+2 || !lowerHex(name[:hexSize]) {
		return
	}
	suffix := name[hexSize:]
	if suffix != "-a" && suffix != "-d" {
		return
	}
	if name[:2] != shard {
		if (suffix == "-a" && child.info.Mode().IsRegular()) ||
			(suffix == "-d" && (child.info.Mode().IsRegular() || child.info.IsDir())) {
			s.MisplacedEntries++
		}
		return
	}
	hex.Decode(child.id[:], []byte(name[:hexSize]))
	switch suffix {
	case "-a":
		child.bucket = &s.Actions
	case "-d":
		child.bucket = &s.Payloads
		if child.info.IsDir() {
			child.bucket = &s.Executables
			child.executable = true
		}
	}
}

func isTopLevelControlFile(name string) bool {
	switch name {
	case "trim.txt", "trim.txt.lock",
		"testexpire.txt", "testexpire.txt.lock",
		"log.txt",
		sweepStateName, sweepStateName + ".lock",
		optionalBudgetLockName:
		return true
	default:
		return false
	}
}

func isControlChildFile(controlDir, name string) bool {
	switch controlDir {
	case sweepActiveDirName:
		return isPIDTokenFileName(name)
	case optionalPendingDirName:
		return isCanonicalOptionalMarkerName(name)
	case optionalHistoryDirName:
		return len(name) == hexSize && lowerHex(name)
	case optionalOutputLockDirName:
		return len(name) == 2 && lowerHex(name)
	case "logos-lowered":
		return name == ".lock"
	default:
		return false
	}
}

func isPIDTokenFileName(name string) bool {
	_, ok := parsePIDTokenFileName(name)
	return ok
}

func isCanonicalOptionalMarkerName(name string) bool {
	m, token, err := parseOptionalMarkerName(name)
	if err != nil {
		return false
	}
	return m.committed || isPIDTokenFileName(token)
}

func isShardBuildClaimFile(shard, name string) bool {
	const prefix = "build-"
	const suffix = "-a"
	if len(name) != len(prefix)+hexSize+len(suffix) || !strings.HasPrefix(name, prefix) || !strings.HasSuffix(name, suffix) {
		return false
	}
	idHex := name[len(prefix) : len(prefix)+hexSize]
	return lowerHex(idHex) && idHex[:2] == shard
}

func lowerHex(name string) bool {
	for _, c := range name {
		if !(c >= '0' && c <= '9' || c >= 'a' && c <= 'f') {
			return false
		}
	}
	return true
}

func (s *usageScan) visit(dir *os.Root, child scanEntry) error {
	mode := child.info.Mode()
	switch {
	case mode&fs.ModeSymlink != 0:
		s.SymlinksSkipped++
		if child.shard != "" || child.bucket == &s.Actions || child.bucket == &s.Payloads || child.bucket == &s.Executables {
			s.ScanErrors = append(s.ScanErrors, "skipping cache symlink "+child.path)
		}
	case mode.IsDir():
		if child.bucket == &s.Actions {
			s.IncompleteEntries++
			child.bucket = &s.Unclassified
		}
		sub, err := dir.OpenRoot(child.info.Name())
		if err != nil {
			return err
		}
		defer sub.Close()
		if err := s.walk(sub, child); err != nil {
			return err
		}
		return checkSample(child.info.Name(), child.info, dir.Lstat)
	case mode.IsRegular():
		return s.regular(dir, child)
	}
	return nil
}

func (s *DiskUsageSnapshot) isManagedBucket(bucket *UsageCounts) bool {
	return bucket == &s.Actions || bucket == &s.Payloads || bucket == &s.Executables
}

func (s *usageScan) regular(dir *os.Root, child scanEntry) error {
	protected := false
	if s.opts.IsProtected != nil && s.isManagedBucket(child.bucket) {
		protected = s.opts.IsProtected(child.path, child.info)
		if err := checkSample(child.info.Name(), child.info, dir.Lstat); err != nil {
			return err
		}
	}
	if child.bucket == &s.Actions {
		if err := s.action(dir, child.info, ActionID(child.id)); err != nil {
			return err
		}
	}
	if err := s.files.count(&s.DiskUsageSnapshot, child.bucket, dir, child.info, protected); err != nil {
		return err
	}
	if child.bucket == &s.Payloads {
		s.recordOutput(child.id)
	}
	return nil
}

func (s *usageScan) recordOutput(id OutputID) {
	out := s.outputs[id]
	out.present = true
	s.outputs[id] = out
}

func (s *usageScan) action(dir *os.Root, info fs.FileInfo, id ActionID) error {
	f, err := dir.Open(info.Name())
	if err != nil {
		return err
	}
	defer f.Close()
	opened, err := f.Stat()
	if err != nil {
		return err
	}
	if !os.SameFile(info, opened) {
		return fmt.Errorf("cache action %s replaced during scan", info.Name())
	}
	entry, readErr := readActionEntry(f, id)
	if err := checkSample(info.Name(), info, dir.Lstat); err != nil {
		return err
	}
	if readErr != nil {
		if _, ok := errors.AsType[*os.PathError](readErr); ok {
			return readErr
		}
		s.IncompleteEntries++
		return nil
	}
	out := s.outputs[entry.OutputID]
	out.refs++
	s.outputs[entry.OutputID] = out
	return nil
}
