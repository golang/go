// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package cache

import (
	"bufio"
	"bytes"
	"cmd/go/internal/cacheprog"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"errors"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"testing"
	"time"
)

func newTestProgCache(t *testing.T, handle func(*cacheprog.Request, []byte) *cacheprog.Response) *ProgCache {
	t.Helper()

	ctx, ctxCancel := context.WithCancel(t.Context())
	childRead, parentWrite := io.Pipe()
	parentRead, childWrite := io.Pipe()

	pc := &ProgCache{
		ctx:          ctx,
		ctxCancel:    ctxCancel,
		stdout:       parentRead,
		stdin:        parentWrite,
		bw:           bufio.NewWriter(parentWrite),
		inFlight:     make(map[int64]chan<- *cacheprog.Response),
		outputFile:   make(map[OutputID]string),
		readLoopDone: make(chan struct{}),
		can: map[cacheprog.Cmd]bool{
			cacheprog.CmdGet:   true,
			cacheprog.CmdPut:   true,
			cacheprog.CmdClose: true,
		},
	}
	pc.jenc = json.NewEncoder(pc.bw)
	go pc.readLoop(pc.readLoopDone)

	go func() {
		defer childWrite.Close()
		defer childRead.Close()
		jd := json.NewDecoder(childRead)
		je := json.NewEncoder(childWrite)
		for {
			var req cacheprog.Request
			if err := jd.Decode(&req); err != nil {
				return
			}
			var body []byte
			if req.Command == cacheprog.CmdPut && req.BodySize > 0 {
				var b64 string
				if err := jd.Decode(&b64); err != nil {
					return
				}
				var err error
				body, err = base64.StdEncoding.DecodeString(b64)
				if err != nil {
					return
				}
			}
			if req.Command == cacheprog.CmdClose {
				_ = je.Encode(&cacheprog.Response{ID: req.ID})
				return
			}
			res := handle(&req, body)
			if res == nil {
				res = &cacheprog.Response{Miss: true}
			}
			res.ID = req.ID
			if err := je.Encode(res); err != nil {
				return
			}
		}
	}()

	t.Cleanup(func() {
		_ = pc.Close()
		_ = parentWrite.Close()
	})
	return pc
}

func TestProgCacheInterruptCancelsPendingLookup(t *testing.T) {
	started := make(chan struct{})
	release := make(chan struct{})
	pc := newTestProgCache(t, func(req *cacheprog.Request, _ []byte) *cacheprog.Response {
		close(started)
		<-release
		return nil
	})
	t.Cleanup(func() {
		close(release)
		_ = pc.stdin.Close()
	})
	interrupted := make(chan struct{})
	watchCacheprogInterrupt(pc.ctx, pc.ctxCancel, interrupted, nil)
	result := make(chan error, 1)
	go func() {
		_, err := pc.Get(ActionID{})
		result <- err
	}()
	select {
	case <-started:
	case <-time.After(5 * time.Second):
		t.Fatal("cache lookup did not reach the helper")
	}
	close(interrupted)
	select {
	case err := <-result:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("interrupted cache lookup error = %v, want context.Canceled", err)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("interrupt did not cancel pending cache lookup")
	}
}

func TestProgCacheGetInvalidResponses(t *testing.T) {
	dir := t.TempDir()
	payload := []byte("valid-cacheprog-payload")
	outID := sha256.Sum256(payload)

	validFile := filepath.Join(dir, "valid")
	if err := os.WriteFile(validFile, payload, 0o666); err != nil {
		t.Fatal(err)
	}
	truncFile := filepath.Join(dir, "trunc")
	if err := os.WriteFile(truncFile, payload[:5], 0o666); err != nil {
		t.Fatal(err)
	}
	missingFile := filepath.Join(dir, "missing")
	subDir := filepath.Join(dir, "adir")
	if err := os.Mkdir(subDir, 0o777); err != nil {
		t.Fatal(err)
	}

	var nextRes *cacheprog.Response
	pc := newTestProgCache(t, func(req *cacheprog.Request, _ []byte) *cacheprog.Response {
		return nextRes
	})

	now := time.Now()
	type invalidResponse struct {
		name string
		res  *cacheprog.Response
	}
	cases := []invalidResponse{
		{
			name: "missing DiskPath",
			res:  &cacheprog.Response{OutputID: outID[:], Size: int64(len(payload)), Time: &now},
		},
		{
			name: "nonexistent DiskPath",
			res:  &cacheprog.Response{OutputID: outID[:], Size: int64(len(payload)), DiskPath: missingFile, Time: &now},
		},
		{
			name: "relative DiskPath",
			res:  &cacheprog.Response{OutputID: outID[:], Size: int64(len(payload)), DiskPath: "relative/file", Time: &now},
		},
		{
			name: "directory DiskPath",
			res:  &cacheprog.Response{OutputID: outID[:], Size: 0, DiskPath: subDir, Time: &now},
		},
		{
			name: "truncated DiskPath",
			res:  &cacheprog.Response{OutputID: outID[:], Size: int64(len(payload)), DiskPath: truncFile, Time: &now},
		},
		{
			name: "negative Size",
			res:  &cacheprog.Response{OutputID: outID[:], Size: -1, DiskPath: validFile, Time: &now},
		},
		{
			name: "empty OutputID",
			res:  &cacheprog.Response{OutputID: nil, Size: int64(len(payload)), DiskPath: validFile, Time: &now},
		},
		{
			name: "short OutputID",
			res:  &cacheprog.Response{OutputID: outID[:16], Size: int64(len(payload)), DiskPath: validFile, Time: &now},
		},
		{
			name: "oversized OutputID",
			res:  &cacheprog.Response{OutputID: append(outID[:], 0), Size: int64(len(payload)), DiskPath: validFile, Time: &now},
		},
	}
	if filepath.IsAbs(os.DevNull) {
		if info, err := os.Stat(os.DevNull); err == nil && !info.Mode().IsRegular() {
			emptyID := sha256.Sum256(nil)
			cases = append(cases, invalidResponse{
				name: "nonregular DiskPath",
				res:  &cacheprog.Response{OutputID: emptyID[:], Size: 0, DiskPath: os.DevNull, Time: &now},
			})
		}
	}

	aid := ActionID(dummyID(101))
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			nextRes = tc.res
			_, err := pc.Get(aid)
			var notFound *entryNotFoundError
			if !errors.As(err, &notFound) {
				t.Fatalf("Get() err = %v, want *entryNotFoundError", err)
			}
			var responseID OutputID
			copy(responseID[:], tc.res.OutputID)
			if got := pc.OutputFile(responseID); got != "" {
				t.Fatalf("OutputFile recorded invalid path %q", got)
			}
		})
	}

	nextRes = &cacheprog.Response{
		OutputID: outID[:],
		Size:     int64(len(payload)),
		DiskPath: validFile,
		Time:     &now,
	}
	gotData, entry, err := GetBytes(pc, aid)
	if err != nil {
		t.Fatalf("GetBytes valid recovery failed: %v", err)
	}
	if entry.OutputID != outID || !bytes.Equal(gotData, payload) {
		t.Fatalf("GetBytes = (%q, %x), want (%q, %x)", gotData, entry.OutputID, payload, outID)
	}
}

func TestProgCachePutInvalidDiskPathAndRecovery(t *testing.T) {
	dir := t.TempDir()
	payload := []byte("put-payload-data")
	truncFile := filepath.Join(dir, "trunc")
	if err := os.WriteFile(truncFile, payload[:4], 0o666); err != nil {
		t.Fatal(err)
	}
	subDir := filepath.Join(dir, "dir")
	if err := os.Mkdir(subDir, 0o777); err != nil {
		t.Fatal(err)
	}
	goodFile := filepath.Join(dir, "good")

	var mode string
	pc := newTestProgCache(t, func(req *cacheprog.Request, body []byte) *cacheprog.Response {
		switch req.Command {
		case cacheprog.CmdPut:
			switch mode {
			case "empty":
				return &cacheprog.Response{}
			case "missing":
				return &cacheprog.Response{DiskPath: filepath.Join(dir, "absent")}
			case "relative":
				return &cacheprog.Response{DiskPath: "rel/path"}
			case "dir":
				return &cacheprog.Response{DiskPath: subDir}
			case "trunc":
				return &cacheprog.Response{DiskPath: truncFile}
			case "good":
				if err := os.WriteFile(goodFile, body, 0o666); err != nil {
					return &cacheprog.Response{Err: err.Error()}
				}
				return &cacheprog.Response{DiskPath: goodFile}
			}
		case cacheprog.CmdGet:
			sum := sha256.Sum256(payload)
			return &cacheprog.Response{
				OutputID: sum[:],
				Size:     int64(len(payload)),
				DiskPath: goodFile,
			}
		}
		return &cacheprog.Response{Miss: true}
	})

	aid := ActionID(dummyID(202))
	for _, badMode := range []string{"empty", "missing", "relative", "dir", "trunc"} {
		mode = badMode
		if _, _, err := pc.Put(aid, bytes.NewReader(payload)); err == nil {
			t.Fatalf("Put(%s) succeeded, want error", badMode)
		}
	}

	mode = "good"
	outID, size, err := pc.Put(aid, bytes.NewReader(payload))
	if err != nil {
		t.Fatalf("Put(good) failed: %v", err)
	}
	if size != int64(len(payload)) || pc.OutputFile(outID) != goodFile {
		t.Fatalf("Put(good) = (%x, %d, path=%q), want size=%d path=%q", outID, size, pc.OutputFile(outID), len(payload), goodFile)
	}
	got, _, err := GetBytes(pc, aid)
	if err != nil || !bytes.Equal(got, payload) {
		t.Fatalf("GetBytes after recovery = (%q, %v), want (%q, nil)", got, err, payload)
	}
}

func TestDiskCacheDeletedAndTruncatedOutputs(t *testing.T) {
	c, err := Open(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}

	aid := ActionID(dummyID(301))
	payload := []byte("disk-cache-integrity-payload")
	if err := PutBytes(c, aid, payload); err != nil {
		t.Fatal(err)
	}
	entry, err := c.Get(aid)
	if err != nil {
		t.Fatal(err)
	}
	outPath := c.OutputFile(entry.OutputID)

	if err := os.Truncate(outPath, 4); err != nil {
		t.Fatal(err)
	}
	var notFound *entryNotFoundError
	if _, _, err := GetFile(c, aid); !errors.As(err, &notFound) {
		t.Fatalf("GetFile on truncated output err = %v, want *entryNotFoundError", err)
	}
	if _, _, err := GetBytes(c, aid); !errors.As(err, &notFound) {
		t.Fatalf("GetBytes on truncated output err = %v, want *entryNotFoundError", err)
	}
	if runtime.GOOS != "windows" {
		if _, _, _, err := GetMmap(c, aid); !errors.As(err, &notFound) {
			t.Fatalf("GetMmap on truncated output err = %v, want *entryNotFoundError", err)
		}
	}

	if err := os.Remove(outPath); err != nil {
		t.Fatal(err)
	}
	if _, _, err := GetFile(c, aid); !errors.As(err, &notFound) {
		t.Fatalf("GetFile on deleted output err = %v, want *entryNotFoundError", err)
	}
	if _, _, err := GetBytes(c, aid); !errors.As(err, &notFound) {
		t.Fatalf("GetBytes on deleted output err = %v, want *entryNotFoundError", err)
	}
	if _, _, _, err := GetMmap(c, aid); !errors.As(err, &notFound) {
		t.Fatalf("GetMmap on deleted output err = %v, want *entryNotFoundError", err)
	}

	if err := PutBytes(c, aid, payload); err != nil {
		t.Fatal(err)
	}
	got, _, err := GetBytes(c, aid)
	if err != nil || !bytes.Equal(got, payload) {
		t.Fatalf("GetBytes after recovery = (%q, %v), want (%q, nil)", got, err, payload)
	}

	emptyID := ActionID(dummyID(302))
	if err := PutBytes(c, emptyID, nil); err != nil {
		t.Fatal(err)
	}
	emptyEntry, err := c.Get(emptyID)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(c.OutputFile(emptyEntry.OutputID)); err != nil {
		t.Fatal(err)
	}
	if _, _, err := GetBytes(c, emptyID); !errors.As(err, &notFound) {
		t.Fatalf("GetBytes on deleted empty output err = %v, want *entryNotFoundError", err)
	}

	corrupt := bytes.Repeat([]byte("X"), len(payload))
	if err := os.WriteFile(outPath, corrupt, 0o666); err != nil {
		t.Fatal(err)
	}
	if _, _, err := GetBytes(c, aid); !errors.As(err, &notFound) {
		t.Fatalf("GetBytes on corrupt output err = %v, want *entryNotFoundError", err)
	}
	if err := PutBytes(c, aid, payload); err != nil {
		t.Fatal(err)
	}
	got, _, err = GetBytes(c, aid)
	if err != nil || !bytes.Equal(got, payload) {
		t.Fatalf("GetBytes after corrupt recovery = (%q, %v), want (%q, nil)", got, err, payload)
	}
}

func TestDiskCacheConcurrentPutExecutable(t *testing.T) {
	c, err := Open(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}

	aid := ActionID(dummyID(502))
	execPayload := []byte("#!/bin/sh\necho ok\n")
	start := make(chan struct{})
	var wg sync.WaitGroup
	for range 16 {
		wg.Go(func() {
			<-start
			if _, _, err := c.PutExecutable(aid, "tool", bytes.NewReader(execPayload)); err != nil {
				t.Errorf("PutExecutable: %v", err)
			}
		})
	}
	close(start)
	wg.Wait()

	file := c.OutputFile(sha256.Sum256(execPayload))
	if filepath.Base(file) != "tool" {
		t.Fatalf("OutputFile = %q, want executable named tool", file)
	}

	gotExec, err := os.ReadFile(file)
	if err != nil || !bytes.Equal(gotExec, execPayload) {
		t.Fatalf("ReadFile(%q) = (%q, %v), want (%q, nil)", file, gotExec, err, execPayload)
	}
}

func TestGetMmapRejectsDirectoryForEmptyOutput(t *testing.T) {
	c, err := Open(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	aid := ActionID(dummyID(603))
	out, _, err := c.PutExecutable(aid, "tool", bytes.NewReader(nil))
	if err != nil {
		t.Fatal(err)
	}
	path := c.OutputFile(out)
	if err := os.Remove(path); err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(path, 0o777); err != nil {
		t.Fatal(err)
	}

	_, _, opened, err := GetMmap(c, aid)
	if _, ok := errors.AsType[*entryNotFoundError](err); !ok || opened {
		t.Fatalf("GetMmap on directory for empty output: opened = %v, err = %v, want false, *entryNotFoundError", opened, err)
	}
}

type redirectedOutputCache struct {
	*DiskCache
	path string
}

func (c *redirectedOutputCache) OutputFile(OutputID) string { return c.path }

func TestGetFileValidatesResolvedOutput(t *testing.T) {
	c, err := Open(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	id := ActionID(dummyID(603))
	if err := PutBytes(c, id, []byte("archive")); err != nil {
		t.Fatal(err)
	}
	path, _, err := GetFile(c, id)
	if err != nil {
		t.Fatal(err)
	}

	// A wrapper can resolve the same output ID to a different file.
	wrapped := &redirectedOutputCache{c, filepath.Join(t.TempDir(), "missing")}
	if _, _, err := GetFile(wrapped, id); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("GetFile with missing redirected output: got %v, want os.ErrNotExist", err)
	}

	// Simulate truncation between the output stat and the mtime refresh.
	// markUsed reads the clock first for the action, then for the output.
	now := time.Now().Add(2 * mtimeInterval)
	calls := 0
	c.now = func() time.Time {
		calls++
		if calls == 2 {
			if err := os.Truncate(path, 0); err != nil {
				t.Fatal(err)
			}
		}
		return now
	}
	_, _, err = GetFile(c, id)
	if _, ok := errors.AsType[*entryNotFoundError](err); !ok {
		t.Fatalf("GetFile after truncation: got %v, want *entryNotFoundError", err)
	}
}

func TestGetFileRejectsDirectory(t *testing.T) {
	probeInfo, err := os.Stat(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	payload := bytes.Repeat([]byte("x"), int(probeInfo.Size()))

	t.Run("regular", func(t *testing.T) {
		c, err := Open(t.TempDir())
		if err != nil {
			t.Fatal(err)
		}
		aid := ActionID(dummyID(601))
		if err := PutBytes(c, aid, payload); err != nil {
			t.Fatal(err)
		}
		entry, err := c.Get(aid)
		if err != nil {
			t.Fatal(err)
		}
		outPath := c.OutputFile(entry.OutputID)
		if err := os.Remove(outPath); err != nil {
			t.Fatal(err)
		}
		if err := os.Mkdir(outPath, 0o777); err != nil {
			t.Fatal(err)
		}

		file, _, err := GetFile(c, aid)
		if _, ok := errors.AsType[*entryNotFoundError](err); !ok {
			t.Fatalf("GetFile on directory output err = %v, want *entryNotFoundError", err)
		}
		if file != "" {
			t.Fatalf("GetFile on directory output returned path %q, want empty", file)
		}
	})

	t.Run("executable", func(t *testing.T) {
		c, err := Open(t.TempDir())
		if err != nil {
			t.Fatal(err)
		}
		aid := ActionID(dummyID(602))
		if _, _, err := c.PutExecutable(aid, "tool", bytes.NewReader(payload)); err != nil {
			t.Fatal(err)
		}
		entry, err := c.Get(aid)
		if err != nil {
			t.Fatal(err)
		}
		outPath := c.OutputFile(entry.OutputID)
		if err := os.Remove(outPath); err != nil {
			t.Fatal(err)
		}
		if err := os.Mkdir(outPath, 0o777); err != nil {
			t.Fatal(err)
		}
		if got := c.OutputFile(entry.OutputID); got != outPath {
			t.Fatalf("OutputFile after directory replacement = %q, want %q", got, outPath)
		}
		dirInfo, err := os.Stat(outPath)
		if err != nil {
			t.Fatal(err)
		}
		if !dirInfo.IsDir() || dirInfo.Size() != entry.Size {
			t.Fatalf("directory stat = (isDir=%v, size=%d), want (true, %d)", dirInfo.IsDir(), dirInfo.Size(), entry.Size)
		}

		file, _, err := GetFile(c, aid)
		if _, ok := errors.AsType[*entryNotFoundError](err); !ok {
			t.Fatalf("GetFile on directory output err = %v, want *entryNotFoundError", err)
		}
		if file != "" {
			t.Fatalf("GetFile on directory output returned path %q, want empty", file)
		}
	})
}
