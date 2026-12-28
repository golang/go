// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package work

import (
	"crypto/sha256"
	"fmt"
	"io"
	"os"
	"strings"

	"cmd/go/internal/cache"
	"cmd/go/internal/cfg"
	"cmd/go/internal/str"
	"cmd/internal/robustio"
)

// logosSkipCacheStore reports whether action a executes in a one-shot or
// cache-bypassing mode (such as logos eject, --emit-go, logos next, or an
// ephemeral implicit-export logos list -compiled pass) whose outputs can never
// be reused on a future build and therefore must not pollute GOCACHE.
func (b *Builder) logosSkipCacheStore(a *Action) bool {
	if a == nil {
		return false
	}
	if logosNoCacheReason(a) != "" {
		return true
	}
	if b != nil && b.IsCmdList && b.EphemeralExport && a.Package != nil && a.Package.IsLogos() {
		return true
	}
	return false
}

// logosRecordBuildOutputs records compile or link diagnostics into GOCACHE,
// skipping non-reusable modes and deduplicating silent link outputs.
func (b *Builder) logosRecordBuildOutputs(c cache.Cache, a *Action, sh *Shell) {
	if b.logosSkipCacheStore(a) {
		if a.Mode == "link" {
			sh.linkDiagnostics = nil
		}
		return
	}
	switch a.Mode {
	case "build":
		if a.early == nil {
			cache.PutCompilerOutput(c, a.actionID, a.output)
		}
	case "link":
		if logosJSONLink() {
			cache.PutLinkOutput(c, cache.Subkey(a.actionID, "link-diagnostics"), sh.linkDiagnostics)
			sh.linkDiagnostics = nil
		}
		cache.PutLinkOutput(c, cache.Subkey(a.actionID, "link-stdout"), a.output)
	}
}

// logosStoreBuildArchive writes the compiled archive at target into GOCACHE
// when reusable, recording the cached path on a.cachedArchive so a.Objdir can
// be reclaimed mid-build, and discarding orphan compiler stdout indexes if an
// optional archive write is skipped.
func (b *Builder) logosStoreBuildArchive(c cache.Cache, a *Action, target string, sh *Shell) error {
	a.cachedArchive = ""
	if a.early != nil && a.early.ctx.Err() != nil {
		return a.early.ctx.Err()
	}
	needPersistentExport := b != nil && b.NeedExport && !b.EphemeralExport
	if b.logosSkipCacheStore(a) && !needPersistentExport {
		if b != nil && b.NeedExport && a.Package != nil {
			a.Package.Export = target
			a.Package.BuildID = a.buildID
		}
		return nil
	}
	r, err := os.Open(target)
	if err != nil {
		return nil
	}
	if a.output == nil {
		r.Close()
		panic("internal error: a.output not set")
	}
	var outputID cache.OutputID
	var file io.ReadSeeker = r
	if _, ok := c.(*cache.DiskCache); ok && len(a.output) == 0 {
		file = cache.SilentArchive{ReadSeeker: r}
	}
	if dc, ok := c.(*cache.DiskCache); !needPersistentExport && ok {
		if a.Package != nil && a.Package.Standard {
			outputID, _, err = dc.PutOptionalStandard(a.actionID, file)
		} else {
			outputID, _, err = dc.PutOptional(a.actionID, file)
		}
	} else {
		outputID, _, err = c.Put(a.actionID, file)
	}
	r.Close()
	if err != nil {
		if a.early == nil {
			cache.DiscardCompilerOutput(c, a.actionID)
		}
		if needPersistentExport {
			return err
		}
		if b.NeedExport && a.Package != nil {
			a.Package.Export = target
			a.Package.BuildID = a.buildID
		}
		return nil
	}
	cachedPath := c.OutputFile(outputID)
	a.cachedArchive = cachedPath
	if cfg.BuildX {
		sh.ShowCmd("", "%s # internal", joinUnambiguously(str.StringList("cp", target, cachedPath)))
	}
	if b.NeedExport && a.Package != nil {
		a.Package.Export = cachedPath
		a.Package.BuildID = a.buildID
	}
	return nil
}

// logosShouldCacheSrcFiles reports whether a's compiled source file list is
// reusable across future invocations. Synthetic TestmainGo packages reference
// ephemeral $WORK/bNNN/_testmain.go paths and non-cache modes never reuse
// GOCACHE entries.
func (b *Builder) logosShouldCacheSrcFiles(a *Action) bool {
	if b.logosSkipCacheStore(a) {
		return false
	}
	if a != nil && a.Package != nil && a.Package.Internal.TestmainGo != nil && !b.IsCmdList {
		return false
	}
	return true
}

func (b *Builder) logosFinishCompiledSrcFiles(a *Action, srcfiles []string, need uint32) error {
	if a.early != nil {
		return nil
	}
	if need&needCompiledGoFiles == 0 {
		vetOnlyGeneratedSources := need == needVet && !cfg.BuildN && (a.Package.UsesCgo() || a.Package.UsesSwig())
		if (vetOnlyGeneratedSources || a.cachedArchive != "") && b.logosShouldCacheSrcFiles(a) {
			_ = b.cacheSrcFiles(a, srcfiles)
		}
		return nil
	}
	if b.logosShouldCacheSrcFiles(a) {
		if err := b.cacheSrcFiles(a, srcfiles); err != nil {
			return err
		}
		if err := b.loadCachedCompiledGoFiles(a); err != nil {
			return fmt.Errorf("loading compiled Go files from cache: %w", err)
		}
		return nil
	}
	var gofiles []string
	for _, name := range srcfiles {
		if cfg.IsGoFile(name) {
			gofiles = append(gofiles, name)
		}
	}
	a.Package.CompiledGoFiles = gofiles
	return nil
}

func logosActionNeedsCoverObjdir(a *Action) bool {
	if cfg.BuildCover {
		return true
	}
	if a != nil && a.Package != nil && (a.Package.Internal.Cover.GenMeta || a.Package.Internal.Cover.Mode != "") {
		return true
	}
	return false
}

func logosAnyTriggerNeedsObjdir(a *Action) bool {
	if a.needVet || a.cgoCache != nil || logosActionNeedsCoverObjdir(a) {
		return true
	}
	if a.Package != nil && (a.Package.UsesCgo() || a.Package.UsesSwig()) &&
		(cfg.BuildBuildmode == "c-archive" || cfg.BuildBuildmode == "c-shared") {
		return true
	}
	for _, tr := range a.triggers {
		if tr == nil {
			continue
		}
		switch tr.Mode {
		case "vet", "install header", "cgo", "cover":
			return true
		}
		if tr.Objdir == a.Objdir && tr != a {
			return true
		}
	}
	return false
}

// logosFinalizeCompileTarget points a.built at the GOCACHE archive whenever
// cached and immediately deletes the intermediate $WORK/bNNN/ Objdir when no
// downstream action (such as vet or install header) still needs files in it.
func (b *Builder) logosFinalizeCompileTarget(a *Action, objpkg string) {
	if a.cachedArchive != "" {
		a.built = a.cachedArchive
	} else {
		a.built = objpkg
	}
	if cfg.BuildWork || cfg.BuildN || a.cachedArchive == "" || a.Objdir == "" {
		return
	}
	if b.WorkDir != "" && !strings.HasPrefix(a.Objdir, b.WorkDir) {
		return
	}
	if logosAnyTriggerNeedsObjdir(a) {
		return
	}
	_ = robustio.RemoveAll(a.Objdir)
}

// logosAutoCleanAfterVet removes a vet action's intermediate Objdir once vet
// finishes, provided -work is not active and any paired compile action is
// already backed by a cached archive rather than a file inside Objdir.
func logosRepointToCachedOutput(path, objdir string) string {
	if path == "" || objdir == "" || !strings.HasPrefix(path, objdir) {
		return path
	}
	dc, ok := cache.Default().(*cache.DiskCache)
	if !ok || dc == nil {
		return path
	}
	f, err := os.Open(path)
	if err != nil {
		return path
	}
	h := sha256.New()
	n, copyErr := io.Copy(h, f)
	_ = f.Close()
	if copyErr != nil {
		return path
	}
	var outID cache.OutputID
	copy(outID[:], h.Sum(nil))
	cached := dc.OutputFile(outID)
	if info, err := os.Stat(cached); err == nil && info.Mode().IsRegular() && info.Size() == n {
		return cached
	}
	return path
}

func (b *Builder) logosAutoCleanAfterVet(vetAction *Action) {
	if cfg.BuildWork || cfg.BuildN || vetAction == nil || vetAction.Objdir == "" {
		return
	}
	if b != nil && b.WorkDir != "" && !strings.HasPrefix(vetAction.Objdir, b.WorkDir) {
		return
	}
	if logosActionNeedsCoverObjdir(vetAction) {
		return
	}
	vetAction.built = logosRepointToCachedOutput(vetAction.built, vetAction.Objdir)
	if vetAction.built != "" && strings.HasPrefix(vetAction.built, vetAction.Objdir) && len(vetAction.triggers) > 0 {
		return
	}
	if vetAction.built != "" && strings.HasPrefix(vetAction.built, vetAction.Objdir) {
		return
	}
	if vetAction.needFix && vetAction.FixArchive != "" {
		vetAction.FixArchive = logosRepointToCachedOutput(vetAction.FixArchive, vetAction.Objdir)
		if strings.HasPrefix(vetAction.FixArchive, vetAction.Objdir) {
			return
		}
	}
	if len(vetAction.Deps) > 0 {
		buildAct := vetAction.Deps[0]
		if logosActionNeedsCoverObjdir(buildAct) {
			return
		}
		if buildAct != nil && buildAct.Objdir == vetAction.Objdir {
			if strings.HasPrefix(buildAct.built, vetAction.Objdir) {
				return
			}
			for _, tr := range buildAct.triggers {
				if tr != nil && tr != vetAction && (tr.Mode == "vet" || tr.Mode == "install header" || tr.Objdir == vetAction.Objdir) {
					return
				}
			}
		}
	}
	for _, tr := range vetAction.triggers {
		if tr != nil && tr.Objdir == vetAction.Objdir {
			return
		}
	}
	_ = robustio.RemoveAll(vetAction.Objdir)
}
