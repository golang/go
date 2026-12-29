// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package cache

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"cmd/go/internal/base"
)

const (
	payloadTempPrefix   = ".logos-tmp-d-"
	stalePayloadTempAge = 5 * time.Minute
)

var (
	emptySHA256               = OutputID(sha256.Sum256(nil))
	testCopyFileAfterOpenHook func(path string)
)

type payloadWriterSlot struct {
	active    int
	contended bool
}

type payloadWriterStripe struct {
	mu    sync.Mutex
	slots map[string]*payloadWriterSlot
}

func (s *payloadWriterStripe) releaseSlotLocked(name string, slot *payloadWriterSlot) {
	slot.active--
	if slot.active <= 0 {
		delete(s.slots, name)
	}
}

func isShardPayloadTempFile(name string) bool {
	return strings.HasPrefix(name, payloadTempPrefix)
}

func verifyExistingPayload(path string, out OutputID, size int64) bool {
	info, err := os.Stat(path)
	if err != nil || !info.Mode().IsRegular() || info.Size() != size {
		return false
	}
	if size == 0 {
		return out == emptySHA256
	}
	f, err := os.Open(path)
	if err != nil {
		return false
	}
	h := sha256.New()
	copyToHash(h, f)
	_ = f.Close()
	var got OutputID
	h.Sum(got[:0])
	return got == out
}

func isBrokenZeroBytePayload(name string, size int64) bool {
	if size != 0 || len(name) != hexSize+2 || !strings.HasSuffix(name, "-d") || !lowerHex(name[:hexSize]) {
		return false
	}
	var out OutputID
	if _, err := hex.Decode(out[:], []byte(name[:hexSize])); err != nil {
		return false
	}
	return out != emptySHA256
}

func (c *DiskCache) noteShardWrite(shard byte) {
	if c == nil {
		return
	}
	c.touchedPayloadShards[shard].Store(true)
	c.postCleanedOnExit.Store(false)
}

func (c *DiskCache) openPayloadTarget(stripe *payloadWriterStripe, entryPath, name, executableName string, size int64, perm os.FileMode) (*os.File, *payloadWriterSlot, error) {
	for range 4 {
		stripe.mu.Lock()
		if executableName != "" {
			info, err := os.Stat(entryPath)
			if err != nil {
				if !os.IsNotExist(err) {
					stripe.mu.Unlock()
					return nil, nil, err
				}
				if err := os.Mkdir(entryPath, 0o777); err != nil && !errors.Is(err, fs.ErrExist) {
					stripe.mu.Unlock()
					return nil, nil, err
				}
				if info, err = os.Stat(entryPath); err != nil {
					stripe.mu.Unlock()
					return nil, nil, err
				}
			}
			if !info.IsDir() {
				stripe.mu.Unlock()
				return nil, nil, errors.New("internal error: invalid binary cache entry: not a directory")
			}
		}

		info, statErr := os.Stat(name)
		slot := stripe.slots[name]
		mode := os.O_RDWR | os.O_CREATE
		// Only truncate an oversized file when no in-process writer currently holds it open.
		if statErr == nil && info.Size() > size && (slot == nil || slot.active == 0) {
			mode |= os.O_TRUNC
		}
		f, err := os.OpenFile(name, mode, perm)
		if err != nil {
			stripe.mu.Unlock()
			return nil, nil, err
		}
		if slot == nil {
			if stripe.slots == nil {
				stripe.slots = make(map[string]*payloadWriterSlot)
			}
			slot = &payloadWriterSlot{}
			stripe.slots[name] = slot
		}
		slot.active++
		if slot.active > 1 {
			slot.contended = true
		}
		stripe.mu.Unlock()

		// Coordinate across processes with a shared advisory lock, then confirm
		// that name still resolves to f's inode (was not unlinked by a sole
		// failing writer in another process before LOCK_SH was acquired).
		lockPayloadShared(f)
		fInfo, err1 := f.Stat()
		curInfo, err2 := os.Lstat(name)
		if err1 == nil && err2 == nil && curInfo.Mode().IsRegular() && os.SameFile(fInfo, curInfo) {
			return f, slot, nil
		}
		_ = f.Close()
		stripe.mu.Lock()
		stripe.releaseSlotLocked(name, slot)
		stripe.mu.Unlock()
	}
	return nil, nil, fmt.Errorf("cache payload %s repeatedly replaced during open", filepath.Base(name))
}

// logosCopyFile writes file into the cache at <OutputID>-d (or
// <OutputID>-d/<executableName>), holding back the final byte until SHA-256
// verification succeeds so partial in-progress copies remain observable to
// optional-budget deduplication while unlinking failed or mismatched writes
// only when no concurrent writer still holds the destination inode open.
func (c *DiskCache) logosCopyFile(file io.ReadSeeker, executableName string, out OutputID, size int64, perm os.FileMode) error {
	if size < 0 {
		return fmt.Errorf("invalid cache payload size %d", size)
	}
	entryPath := c.fileName(out, "d")
	name := entryPath
	if executableName != "" {
		info, err := os.Stat(entryPath)
		if err == nil && !info.IsDir() {
			return errors.New("internal error: invalid binary cache entry: not a directory")
		}
		name = filepath.Join(entryPath, executableName)
	}
	if info, err := os.Stat(name); err == nil && info.Mode().IsRegular() && info.Size() == size {
		if verifyExistingPayload(name, out, size) {
			c.keepReused(out)
			return nil
		}
	}

	stripe := &c.payloadWriterStripes[out[0]&63]
	c.noteShardWrite(out[0])

	for attempt := range 2 {
		f, slot, err := c.openPayloadTarget(stripe, entryPath, name, executableName, size, perm)
		if err != nil {
			if base.IsETXTBSY(err) {
				return nil
			}
			return err
		}

		if hook := testCopyFileAfterOpenHook; hook != nil {
			hook(name)
		}

		abortWrite := func() {
			stripe.mu.Lock()
			slot.contended = true
			// Unlink or truncate only when no other goroutine or process still has
			// this payload inode open; otherwise leave the inode intact for the
			// active writer to finish populating.
			if slot.active == 1 && tryUpgradePayloadExclusive(f) {
				fInfo, err1 := f.Stat()
				curInfo, err2 := os.Lstat(name)
				if err1 == nil && err2 == nil && curInfo.Mode().IsRegular() && os.SameFile(fInfo, curInfo) {
					if !verifyExistingPayload(name, out, size) {
						_ = f.Truncate(0)
						_ = os.Remove(name)
						if executableName != "" {
							_ = os.Remove(entryPath)
						}
					}
				}
			}
			_ = f.Close()
			stripe.releaseSlotLocked(name, slot)
			stripe.mu.Unlock()
			c.invalidateBudgetShard(out[0])
		}

		commitWrite := func() (retry bool, commitErr error) {
			stripe.mu.Lock()
			wasContended := slot.contended || slot.active > 1
			if !wasContended && !tryUpgradePayloadExclusive(f) {
				wasContended = true
			}
			fInfo, err1 := f.Stat()
			curInfo, err2 := os.Lstat(name)
			linked := err1 == nil && err2 == nil && curInfo.Mode().IsRegular() && os.SameFile(fInfo, curInfo) && fInfo.Size() == size
			closeErr := f.Close()
			soleOnClose := slot.active == 1
			stripe.releaseSlotLocked(name, slot)
			stripe.mu.Unlock()

			if closeErr != nil {
				if soleOnClose {
					stripe.mu.Lock()
					if cur := stripe.slots[name]; cur == nil || cur.active == 0 {
						if !verifyExistingPayload(name, out, size) {
							_ = os.Remove(name)
							if executableName != "" {
								_ = os.Remove(entryPath)
							}
						}
					}
					stripe.mu.Unlock()
				}
				c.invalidateBudgetShard(out[0])
				return false, closeErr
			}
			if !linked {
				c.invalidateBudgetShard(out[0])
				if attempt == 0 {
					return true, nil
				}
				return false, fmt.Errorf("cache payload %x unlinked during write", out[:4])
			}
			if wasContended && size > 0 && !verifyExistingPayload(name, out, size) {
				c.invalidateBudgetShard(out[0])
				if attempt == 0 {
					return true, nil
				}
				return false, fmt.Errorf("file content changed underfoot")
			}
			now := c.now()
			_ = os.Chtimes(name, now, now)
			c.invalidateBudgetShard(out[0])
			return false, nil
		}

		if size == 0 {
			if out != emptySHA256 {
				abortWrite()
				return fmt.Errorf("file content changed underfoot")
			}
			retry, commitErr := commitWrite()
			if retry {
				continue
			}
			return commitErr
		}

		if _, err := file.Seek(0, io.SeekStart); err != nil {
			abortWrite()
			return err
		}
		h := sha256.New()
		w := io.MultiWriter(f, h)
		if err := copyFilePrefix(w, file, size-1); err != nil {
			abortWrite()
			return err
		}
		var last [1]byte
		if _, err := io.ReadFull(file, last[:]); err != nil {
			abortWrite()
			return err
		}
		h.Write(last[:])
		var got OutputID
		h.Sum(got[:0])
		if got != out {
			abortWrite()
			return fmt.Errorf("file content changed underfoot")
		}
		if _, err := f.Write(last[:]); err != nil {
			abortWrite()
			return err
		}
		retry, commitErr := commitWrite()
		if retry {
			continue
		}
		return commitErr
	}
	return fmt.Errorf("cache payload %x failed concurrent commit", out[:4])
}

func (c *DiskCache) releaseAtExit() {
	if c == nil {
		return
	}
	c.releaseSweepLease()
	if !c.postCleanedOnExit.Load() {
		c.cleanPostCompilationJunk()
	}
}

func (c *DiskCache) cleanPayloadStaging() {
	if c == nil || c.dir == "" {
		return
	}
	now := c.now()
	for i := range 256 {
		if !c.touchedPayloadShards[i].Swap(false) {
			continue
		}
		shardHex := shardHexNames[i]
		shardDir := filepath.Join(c.dir, shardHex)
		entries, err := os.ReadDir(shardDir)
		if err != nil {
			continue
		}
		for _, e := range entries {
			name := e.Name()
			if e.IsDir() {
				continue
			}
			if isShardPayloadTempFile(name) {
				if info, err := e.Info(); err == nil && now.Sub(info.ModTime()) > stalePayloadTempAge {
					_ = os.Remove(filepath.Join(shardDir, name))
				}
				continue
			}
			if isShardBuildClaimFile(shardHex, name) {
				if info, err := e.Info(); err == nil && now.Sub(info.ModTime()) > stalePayloadTempAge {
					_ = tryRemoveUnlockedBuildClaim(filepath.Join(shardDir, name))
				}
				continue
			}
			if len(name) == hexSize+2 && strings.HasSuffix(name, "-d") {
				if info, err := e.Info(); err == nil && info.Mode().IsRegular() && isBrokenZeroBytePayload(name, info.Size()) && now.Sub(info.ModTime()) > stalePayloadTempAge {
					if os.Remove(filepath.Join(shardDir, name)) == nil {
						c.invalidateBudgetShard(byte(i))
					}
				}
			}
		}
	}
}
