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
	"time"
)

const (
	// shardFineQuiescentAge bounds kernel coarse-timestamp tick granularity on
	// filesystems with sub-second mtimes (where Nanosecond() != 0).
	shardFineQuiescentAge = 25 * time.Millisecond

	// shardCoarseQuiescentAge bounds timestamp granularity on filesystems whose
	// mtime has zero nanoseconds (1s or 2s resolution).
	shardCoarseQuiescentAge = 2 * time.Second
)

var shardHexNames [256]string

func init() {
	for i := range shardHexNames {
		shardHexNames[i] = fmt.Sprintf("%02x", i)
	}
}

func shardQuiescentWindow(modTime time.Time) time.Duration {
	if modTime.Nanosecond() != 0 {
		return shardFineQuiescentAge
	}
	return shardCoarseQuiescentAge
}

type cachedExecSubdir struct {
	path string
	meta shardStatMeta
}

type cachedPayloadCheck struct {
	path string
	size int64
}

type cachedShardUsage struct {
	dirPath      string
	valid        bool
	hasMultiLink bool
	dirMeta      shardStatMeta
	execDirs     []cachedExecSubdir
	payloads     []cachedPayloadCheck
	files        []managedFile // raw pre-dedup measurements
}

func (c *DiskCache) invalidateBudgetShard(shard byte) {
	if c == nil {
		return
	}
	if b := c.budget.Load(); b != nil {
		b.dirtyShards[shard].Store(true)
	}
}

func (b *optionalBudget) canReuseShardLocked(idx int, dirMeta shardStatMeta, now time.Time, forceRefresh *[256]bool) bool {
	if (forceRefresh != nil && forceRefresh[idx]) || b.dirtyShards[idx].Load() {
		return false
	}
	cached := &b.shards[idx]
	if !cached.valid {
		return false
	}
	modTime := dirMeta.modTime
	if modTime.IsZero() || !modTime.Equal(cached.dirMeta.modTime) || !cached.dirMeta.sameFile(dirMeta) {
		return false
	}
	if now.Sub(modTime) <= shardQuiescentWindow(modTime) {
		return false
	}
	for _, ed := range cached.execDirs {
		emeta, err := statShardPath(ed.path)
		if err != nil || !emeta.isDir() || !emeta.modTime.Equal(ed.meta.modTime) || !ed.meta.sameFile(emeta) || now.Sub(ed.meta.modTime) <= shardQuiescentWindow(ed.meta.modTime) {
			return false
		}
	}
	for i := range cached.payloads {
		p := &cached.payloads[i]
		pmeta, err := statShardPath(p.path)
		if err != nil || !pmeta.isRegular() || pmeta.size != p.size {
			return false
		}
	}
	return true
}

func scanRawShardFiles(shardDir, shard string) ([]managedFile, []cachedExecSubdir, []cachedPayloadCheck, bool, error) {
	root, err := os.OpenRoot(shardDir)
	if err != nil {
		return nil, nil, nil, false, err
	}
	defer root.Close()
	entries, err := readRootDir(root)
	if err != nil {
		return nil, nil, nil, false, err
	}
	var files []managedFile
	var execDirs []cachedExecSubdir
	var payloads []cachedPayloadCheck
	hasMultiLink := false
	for _, e := range entries {
		f, ok := parseManagedName(shardDir, shard, e.Name())
		if !ok {
			continue
		}
		info, err := root.Lstat(e.Name())
		if err != nil {
			if errors.Is(err, fs.ErrNotExist) {
				continue
			}
			return nil, nil, nil, false, err
		}
		f.modified = info.ModTime()
		if info.IsDir() && !f.action {
			emeta, err := statShardPath(f.entry)
			if err != nil {
				if errors.Is(err, fs.ErrNotExist) {
					continue
				}
				return nil, nil, nil, false, err
			}
			execDirs = append(execDirs, cachedExecSubdir{
				path: f.entry,
				meta: emeta,
			})
			subRoot, err := root.OpenRoot(e.Name())
			if err != nil {
				if errors.Is(err, fs.ErrNotExist) {
					continue
				}
				return nil, nil, nil, false, err
			}
			subEntries, subErr := readRootDir(subRoot)
			if subErr != nil {
				subRoot.Close()
				if errors.Is(subErr, fs.ErrNotExist) {
					continue
				}
				return nil, nil, nil, false, subErr
			}
			for _, se := range subEntries {
				sinfo, err := subRoot.Lstat(se.Name())
				if err != nil {
					if errors.Is(err, fs.ErrNotExist) {
						continue
					}
					subRoot.Close()
					return nil, nil, nil, false, err
				}
				if !sinfo.Mode().IsRegular() {
					continue
				}
				id, m, err := measureFile(subRoot, sinfo)
				if err != nil {
					if errors.Is(err, fs.ErrNotExist) {
						continue
					}
					subRoot.Close()
					return nil, nil, nil, false, err
				}
				if m.links > 1 && id != (fileID{}) {
					hasMultiLink = true
				}
				ef := f
				ef.path = filepath.Join(f.entry, se.Name())
				ef.inode = id
				ef.size = m
				files = append(files, ef)
				payloads = append(payloads, cachedPayloadCheck{path: ef.path, size: m.logical})
			}
			subRoot.Close()
			continue
		}
		if !info.Mode().IsRegular() {
			continue
		}
		id, m, err := measureFile(root, info)
		if err != nil {
			if errors.Is(err, fs.ErrNotExist) {
				continue
			}
			return nil, nil, nil, false, err
		}
		if m.links > 1 && id != (fileID{}) {
			hasMultiLink = true
		}
		f.path = f.entry
		f.inode = id
		f.size = m
		files = append(files, f)
		if !f.action || m.links > 1 {
			payloads = append(payloads, cachedPayloadCheck{path: f.path, size: m.logical})
		}
	}
	return files, execDirs, payloads, hasMultiLink, nil
}

func tagShardIndex(tag string) (int, bool) {
	if len(tag) < 2 || tag == unknownOutputTag {
		return 0, false
	}
	var b [1]byte
	if _, err := hex.Decode(b[:], []byte(tag[:2])); err != nil {
		return 0, false
	}
	return int(b[0]), true
}

func (b *optionalBudget) listManagedCachedLocked(forceRefresh *[256]bool, visit func(managedFile)) error {
	now := time.Now()
	anyMultiLink := false
	for i := range 256 {
		shard := shardHexNames[i]
		shardDir := b.shards[i].dirPath
		if shardDir == "" {
			shardDir = filepath.Join(b.dir, shard)
			b.shards[i].dirPath = shardDir
		}
		dirMeta, err := statShardPath(shardDir)
		if err != nil {
			if errors.Is(err, fs.ErrNotExist) {
				b.shards[i] = cachedShardUsage{dirPath: shardDir}
				b.dirtyShards[i].Store(false)
				continue
			}
			return err
		}
		if !dirMeta.isDir() {
			b.shards[i] = cachedShardUsage{dirPath: shardDir}
			b.dirtyShards[i].Store(false)
			continue
		}
		if !b.canReuseShardLocked(i, dirMeta, now, forceRefresh) {
			b.dirtyShards[i].Store(false)
			files, execDirs, payloads, hasMultiLink, err := scanRawShardFiles(shardDir, shard)
			if err != nil {
				if errors.Is(err, fs.ErrNotExist) {
					b.shards[i] = cachedShardUsage{dirPath: shardDir}
					continue
				}
				return err
			}
			b.shards[i] = cachedShardUsage{
				dirPath:      shardDir,
				valid:        true,
				hasMultiLink: hasMultiLink,
				dirMeta:      dirMeta,
				execDirs:     execDirs,
				payloads:     payloads,
				files:        files,
			}
		}
		if b.shards[i].hasMultiLink {
			anyMultiLink = true
		}
	}
	if !anyMultiLink {
		for i := range 256 {
			for _, f := range b.shards[i].files {
				visit(f)
			}
		}
		return nil
	}
	linked := make(map[fileID]bool)
	for i := range 256 {
		for _, f := range b.shards[i].files {
			if f.inode != (fileID{}) {
				if linked[f.inode] {
					f.size.logical, f.size.allocated = 0, 0
				} else {
					linked[f.inode] = true
				}
			}
			visit(f)
		}
	}
	return nil
}
