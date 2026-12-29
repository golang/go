// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package test

import (
	"fmt"
	"os"

	"cmd/go/internal/cache"
	"cmd/go/internal/cfg"
	"cmd/go/internal/load"
	"cmd/go/internal/work"
)

// logosNoTestObjdir allocates a temporary Objdir for a testless package only
// when static coverage metadata generation actually writes files to it.
func logosNoTestObjdir(b *work.Builder, p *load.Package) string {
	if cfg.BuildCover && p != nil && p.Internal.Cover.GenMeta {
		return b.NewObjdir()
	}
	return ""
}

// logosCleanNoTestObjdir immediately reclaims a testless package's temporary
// coverage Objdir once coverage percentage/profile merging finishes.
func logosCleanNoTestObjdir(sh *work.Shell, a *work.Action) {
	if cfg.BuildWork || a == nil || a.Objdir == "" {
		return
	}
	sh.RemoveAll(a.Objdir)
}

// logosSaveTestOutputs persists the compacted test input log, test output, and
// optional coverprofile under (c.id1, c.id2) while hashing and writing each
// distinct payload at most once, and removes any superseded link-to-content
// alias record on c.id1.
func logosSaveTestOutputs(c *runCache, store cache.Cache, pkg string, testInputsID cache.ActionID, testlog, testOutput, coverProfile []byte) {
	var rk1, rk2 cache.ActionID
	if c.id1 != (cache.ActionID{}) {
		rk1 = c.resultKey(c.id1, testInputsID)
		if cache.DebugTest {
			fmt.Fprintf(os.Stderr, "testcache: %s: save test ID %x => input ID %x => %x\n", pkg, c.id1, testInputsID, rk1)
		}
		// c.id1 now owns a direct testlog + result entry; clear any older
		// link-to-content fallback alias so it cannot point at a stale binary.
		cache.RemoveEntry(store, testResultLinkKey(c.id1))
	}
	if c.id2 != (cache.ActionID{}) {
		rk2 = c.resultKey(c.id2, testInputsID)
		if cache.DebugTest && c.id2 != c.id1 {
			fmt.Fprintf(os.Stderr, "testcache: %s: save test ID %x => input ID %x => %x\n", pkg, c.id2, testInputsID, rk2)
		}
	}
	_ = cache.PutBytesDualNoVerify(store, c.id1, c.id2, testlog)
	_ = cache.PutBytesDualNoVerify(store, rk1, rk2, testOutput)
	if coverProfile != nil {
		var cp1, cp2 cache.ActionID
		if rk1 != (cache.ActionID{}) {
			cp1 = cache.Subkey(rk1, "coverprofile")
		}
		if rk2 != (cache.ActionID{}) {
			cp2 = cache.Subkey(rk2, "coverprofile")
		}
		_ = cache.PutBytesDualNoVerify(store, cp1, cp2, coverProfile)
	}
}
