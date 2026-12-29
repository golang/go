// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package cache

import (
	"bytes"
	"crypto/sha256"
	"errors"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

type errAtOffsetReadSeeker struct {
	data    []byte
	pos     int64
	failAt  int64
	seekErr error
}

func (r *errAtOffsetReadSeeker) Read(p []byte) (int, error) {
	if r.pos >= r.failAt {
		return 0, errors.New("injected read failure")
	}
	if r.pos >= int64(len(r.data)) {
		return 0, io.EOF
	}
	limit := min(int64(len(p)), r.failAt-r.pos, int64(len(r.data))-r.pos)
	n := copy(p, r.data[r.pos:r.pos+limit])
	r.pos += int64(n)
	if r.pos >= r.failAt {
		return n, errors.New("injected read failure")
	}
	return n, nil
}

func (r *errAtOffsetReadSeeker) Seek(offset int64, whence int) (int64, error) {
	if r.seekErr != nil {
		return 0, r.seekErr
	}
	var next int64
	switch whence {
	case io.SeekStart:
		next = offset
	case io.SeekCurrent:
		next = r.pos + offset
	case io.SeekEnd:
		next = int64(len(r.data)) + offset
	default:
		return 0, errors.New("bad whence")
	}
	r.pos = next
	return next, nil
}

func TestCopyFileUnlinksFailedAndMismatchedPayloads(t *testing.T) {
	dir := t.TempDir()
	c, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	payload := bytes.Repeat([]byte("verified-cache-payload-"), 512)
	out := OutputID(sha256.Sum256(payload))

	// 1. Mid-stream failure unlinks partial regular payload instead of leaving a 0-byte orphan.
	broken := &errAtOffsetReadSeeker{data: payload, failAt: int64(len(payload) / 2)}
	if err := c.copyFile(broken, "", out, int64(len(payload)), 0o666); err == nil {
		t.Fatal("copyFile unexpectedly succeeded on failing reader")
	}
	target := c.fileName(out, "d")
	if _, err := os.Lstat(target); !os.IsNotExist(err) {
		t.Fatalf("failed regular copy left orphan payload at %s: err=%v", target, err)
	}

	// 2. Hash mismatch on executable payload removes both the inner file and empty <OutputID>-d/ dir.
	wrongOut := out
	wrongOut[3] ^= 0xff
	if err := c.copyFile(bytes.NewReader(payload), "app", wrongOut, int64(len(payload)), 0o777); err == nil {
		t.Fatal("copyFile unexpectedly succeeded on mismatched hash")
	}
	execDir := c.fileName(wrongOut, "d")
	if _, err := os.Lstat(execDir); !os.IsNotExist(err) {
		t.Fatalf("failed executable copy left empty directory at %s: err=%v", execDir, err)
	}

	// 3. Valid empty payload (sha256("")) and non-empty payload commit cleanly.
	if err := c.copyFile(bytes.NewReader(nil), "", emptySHA256, 0, 0o666); err != nil {
		t.Fatalf("empty payload copyFile failed: %v", err)
	}
	if info, err := os.Stat(c.fileName(emptySHA256, "d")); err != nil || info.Size() != 0 {
		t.Fatalf("valid empty payload missing: %v, %v", info, err)
	}

	if err := c.copyFile(bytes.NewReader(payload), "", out, int64(len(payload)), 0o666); err != nil {
		t.Fatal(err)
	}
	got, err := os.ReadFile(target)
	if err != nil || !bytes.Equal(got, payload) {
		t.Fatalf("published payload mismatch: err=%v len=%d", err, len(got))
	}
}

func TestCopyFileConcurrentFailureDoesNotUnlinkActiveWriter(t *testing.T) {
	for _, tc := range []struct {
		name           string
		executableName string
		failKind       string
	}{
		{name: "archive_seek_error", failKind: "seek"},
		{name: "archive_read_error", failKind: "read"},
		{name: "archive_corrupt_underfoot", failKind: "corrupt"},
		{name: "executable_read_error", executableName: "app", failKind: "read"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			c, err := Open(dir)
			if err != nil {
				t.Fatal(err)
			}
			defer c.Close()

			payload := bytes.Repeat([]byte("concurrent-shared-output-payload-"), 256)
			out := OutputID(sha256.Sum256(payload))
			targetPath := c.fileName(out, "d")
			if tc.executableName != "" {
				targetPath = filepath.Join(targetPath, tc.executableName)
			}

			openedFirst := make(chan struct{})
			resumeFirst := make(chan struct{})
			var hookCalls atomic.Int32
			oldHook := testCopyFileAfterOpenHook
			testCopyFileAfterOpenHook = func(path string) {
				if path == targetPath && hookCalls.Add(1) == 1 {
					close(openedFirst)
					<-resumeFirst
				}
			}
			defer func() { testCopyFileAfterOpenHook = oldHook }()

			goodID := ActionID{0x41, 0x01}
			goodDone := make(chan error, 1)
			go func() {
				var putErr error
				if tc.executableName != "" {
					_, _, putErr = c.PutExecutable(goodID, tc.executableName, bytes.NewReader(payload))
				} else {
					_, _, putErr = c.Put(goodID, bytes.NewReader(payload))
				}
				goodDone <- putErr
			}()

			// Wait until the good writer has opened the destination inode and paused.
			<-openedFirst

			// Run a second writer targeting the exact same OutputID that fails and runs cleanup.
			var badReader io.ReadSeeker
			switch tc.failKind {
			case "seek":
				badReader = &errAtOffsetReadSeeker{data: payload, seekErr: errors.New("injected seek failure")}
			case "read":
				badReader = &errAtOffsetReadSeeker{data: payload, failAt: int64(len(payload) / 3)}
			case "corrupt":
				corrupted := bytes.Clone(payload)
				corrupted[0] ^= 0xff
				corrupted[len(corrupted)/2] ^= 0xaa
				badReader = bytes.NewReader(corrupted)
			}
			if err := c.copyFile(badReader, tc.executableName, out, int64(len(payload)), 0o666); err == nil {
				close(resumeFirst)
				t.Fatalf("expected failing concurrent copyFile(%s) to return error", tc.failKind)
			}

			// Resume the good writer; its destination must remain linked and intact on disk.
			close(resumeFirst)
			if err := <-goodDone; err != nil {
				t.Fatalf("good concurrent writer failed: %v", err)
			}

			onDisk, err := os.ReadFile(targetPath)
			if err != nil {
				t.Fatalf("destination payload missing after concurrent failure cleanup: %v", err)
			}
			if !bytes.Equal(onDisk, payload) {
				t.Fatalf("destination payload corrupted: got %d bytes", len(onDisk))
			}

			if tc.executableName != "" {
				exePath, _, err := GetFile(c, goodID)
				if err != nil {
					t.Fatalf("GetFile after concurrent failure: %v", err)
				}
				gotExe, err := os.ReadFile(exePath)
				if err != nil || !bytes.Equal(gotExe, payload) {
					t.Fatalf("GetFile content mismatch: err=%v", err)
				}
			} else {
				gotBytes, _, err := GetBytes(c, goodID)
				if err != nil || !bytes.Equal(gotBytes, payload) {
					t.Fatalf("GetBytes after concurrent failure: err=%v len=%d", err, len(gotBytes))
				}
			}
		})
	}
}

func TestAutoCleanStalePayloadJunkAndDualPut(t *testing.T) {
	dir := t.TempDir()
	c, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()

	shard0 := filepath.Join(dir, "00")
	staleTmp := filepath.Join(shard0, payloadTempPrefix+"999999-1-0")
	freshTmp := filepath.Join(shard0, payloadTempPrefix+"999999-2-0")
	staleZeroPayload := filepath.Join(shard0, "00"+strings.Repeat("a", hexSize-2)+"-d")
	if err := os.WriteFile(staleTmp, []byte("abandoned"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(freshTmp, []byte("in-flight"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(staleZeroPayload, nil, 0o666); err != nil {
		t.Fatal(err)
	}
	old := time.Now().Add(-stalePayloadTempAge - time.Minute)
	for _, p := range []string{staleTmp, staleZeroPayload} {
		if err := os.Chtimes(p, old, old); err != nil {
			t.Fatal(err)
		}
	}

	emptyExecDir := filepath.Join(shard0, strings.Repeat("0", hexSize)+"-d")
	if err := os.Mkdir(emptyExecDir, 0o777); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(emptyExecDir, old, old); err != nil {
		t.Fatal(err)
	}

	c.touchedPayloadShards[0].Store(true)
	c.cleanPostCompilationJunk()
	if _, err := os.Lstat(staleTmp); !os.IsNotExist(err) {
		t.Fatalf("stale payload staging file still exists after post-compilation clean: %v", err)
	}
	if _, err := os.Lstat(staleZeroPayload); !os.IsNotExist(err) {
		t.Fatalf("stale 0-byte non-empty-hash payload survived post-compilation clean: %v", err)
	}
	if _, err := os.Lstat(freshTmp); err != nil {
		t.Fatalf("fresh payload staging file removed prematurely: %v", err)
	}

	// Re-create stale junk and verify trimSubdirJunk sweeps stale temp, stale 0-byte payload, and empty exec dir.
	if err := os.WriteFile(staleTmp, []byte("abandoned-2"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(staleZeroPayload, nil, 0o666); err != nil {
		t.Fatal(err)
	}
	for _, p := range []string{staleTmp, staleZeroPayload} {
		if err := os.Chtimes(p, old, old); err != nil {
			t.Fatal(err)
		}
	}
	c.trimSubdir(shard0, time.Now().Add(-24*time.Hour))
	if _, err := os.Lstat(staleTmp); !os.IsNotExist(err) {
		t.Fatalf("stale payload staging file survived trimSubdir: %v", err)
	}
	if _, err := os.Lstat(staleZeroPayload); !os.IsNotExist(err) {
		t.Fatalf("stale 0-byte payload survived trimSubdir: %v", err)
	}
	if _, err := os.Lstat(emptyExecDir); !os.IsNotExist(err) {
		t.Fatalf("empty executable payload directory survived trimSubdir: %v", err)
	}
	if _, err := os.Lstat(freshTmp); err != nil {
		t.Fatalf("fresh payload staging file removed by trimSubdir: %v", err)
	}
	_ = os.Remove(freshTmp)

	// Verify PutBytesDualNoVerify and RemoveEntry.
	id1 := ActionID{0x10, 0x01}
	id2 := ActionID{0x20, 0x02}
	body := []byte("shared-test-output-payload\n")
	if err := PutBytesDualNoVerify(c, id1, id2, body); err != nil {
		t.Fatal(err)
	}
	for _, id := range []ActionID{id1, id2} {
		got, _, err := GetBytes(c, id)
		if err != nil || !bytes.Equal(got, body) {
			t.Fatalf("GetBytes(%x) = %q, %v; want %q", id[:4], got, err, body)
		}
	}
	RemoveEntry(c, id1)
	if _, err := c.Get(id1); err == nil {
		t.Fatal("expected id1 to be removed by RemoveEntry")
	}
	if got, _, err := GetBytes(c, id2); err != nil || !bytes.Equal(got, body) {
		t.Fatalf("id2 unreadable after removing id1: %q, %v", got, err)
	}
}
