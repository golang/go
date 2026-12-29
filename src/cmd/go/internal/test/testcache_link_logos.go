// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package test

import (
	"bytes"
	"context"
	"fmt"
	"os"
	"time"

	"cmd/go/internal/cache"
	"cmd/go/internal/work"
)

// Keep the reference separate from the link ID's own test log: that log
// may still select a valid result for other input values. The versioned
// subkey contains exactly one binary-content test ID, not a result.
func testResultLinkKey(linkID cache.ActionID) cache.ActionID {
	return cache.Subkey(linkID, "test-result-link-v1")
}

func (c *runCache) tryLinkResult(ctx context.Context, store cache.Cache, a *work.Action, id string) bool {
	if c.tryCacheWithID(ctx, store, a, id, &c.id1) {
		return true
	}
	if c.disableCache {
		return false
	}
	linkKey := testResultLinkKey(c.id1)
	ref, _, err := cache.GetBytes(store, linkKey)
	if err != nil {
		return false
	}
	if len(ref) != cache.HashSize {
		cache.RemoveEntry(store, linkKey)
		return false
	}
	target := cache.ActionID(ref)
	if target == (cache.ActionID{}) || target == c.id1 {
		cache.RemoveEntry(store, linkKey)
		return false
	}
	// Verify the referenced content test log still exists and is well-formed;
	// if it was trimmed or belongs to a non-testlog action, remove the dangling
	// link alias immediately so subsequent runs do not re-read dead metadata.
	data, _, err := cache.GetBytes(store, target)
	if err != nil || !bytes.HasPrefix(data, testlogMagic) || data[len(data)-1] != '\n' {
		cache.RemoveEntry(store, linkKey)
		return false
	}
	if cache.DebugTest {
		fmt.Fprintf(os.Stderr, "testcache: %s: test ID %x links to content test ID %x\n", a.Package.ImportPath, c.id1, target)
	}
	return c.tryCacheResultWithLog(ctx, store, a, target, data)
}

func (c *runCache) tryContentResult(ctx context.Context, store cache.Cache, a *work.Action, id string) {
	if !c.tryCacheWithID(ctx, store, a, id, &c.id2) {
		return
	}
	if c.id1 == (cache.ActionID{}) || c.id1 == c.id2 {
		return
	}
	_, _, err := cache.PutNoVerify(store, testResultLinkKey(c.id1), bytes.NewReader(c.id2[:]))
	if err != nil && cache.DebugTest {
		fmt.Fprintf(os.Stderr, "testcache: %s: cannot record link test ID %x: %v\n", a.Package.ImportPath, c.id1, err)
	}
}

func splitTestTime(output []byte, importPath string) (before, after []byte, ok bool) {
	start := bytes.LastIndexByte(output[:len(output)-1], '\n') + 1
	line, ok := bytes.CutPrefix(output[start:], []byte("ok  \t"))
	if !ok {
		return nil, nil, false
	}
	pkg, rest, ok := bytes.Cut(line, []byte("\t"))
	if !ok || string(pkg) != importPath {
		return nil, nil, false
	}
	end := bytes.IndexAny(rest, "\t \n[")
	if end < 2 || rest[end-1] != 's' {
		return nil, nil, false
	}
	if elapsed, err := time.ParseDuration(string(rest[:end])); err != nil || elapsed < 0 {
		return nil, nil, false
	}
	return output[:len(output)-len(rest)], rest[end:], true
}
