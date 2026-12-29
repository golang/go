// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package work

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"time"

	"cmd/go/internal/cache"
	"cmd/go/internal/cfg"
	"cmd/internal/pathcache"
	"cmd/internal/quoted"
)

const (
	logosGccIDCacheDir             = "logos-gccid-v2"
	logosGccIDMtimeRefreshInterval = time.Hour
)

type logosGccIDDiskEntry struct {
	ID          string `json:"id"`
	Exe         string `json:"exe,omitempty"`
	ExeStat     string `json:"exe_stat,omitempty"`
	BackendExe  string `json:"backend_exe"`
	BackendStat string `json:"backend_stat"`
}

func logosGccIDCacheRoot() string {
	if d := os.Getenv("GOCACHE"); d != "" {
		if d == "off" {
			return ""
		}
		return d
	}
	cacheRoot, _, _ := cache.DefaultDir()
	if cacheRoot == "" || cacheRoot == "off" {
		return ""
	}
	return cacheRoot
}

// logosCallerIsGccCompilerID reports whether gccToolIDArgs was invoked as the
// cache-miss fallback of Builder.gccCompilerIDArgs, which already maintains
// and validates its own disk record and expects a live driver probe on miss.
func logosCallerIsGccCompilerID() bool {
	var pcs [6]uintptr
	n := runtime.Callers(2, pcs[:])
	frames := runtime.CallersFrames(pcs[:n])
	for {
		fr, more := frames.Next()
		if strings.HasSuffix(fr.Function, ".gccCompilerIDArgs") {
			return true
		}
		if !more {
			break
		}
	}
	return false
}

func logosHasShimPathComponent(p string) bool {
	if p == "" {
		return false
	}
	norm := filepath.ToSlash(filepath.Clean(p))
	for _, seg := range strings.Split(norm, "/") {
		low := strings.TrimSuffix(strings.ToLower(seg), ".exe")
		switch low {
		case "swiftly", "xcrun", "asdf", "mise", "rustup", "shims", "pyenv", "rbenv":
			return true
		}
	}
	return false
}

func logosResolveGccDriver(progArg string) (rawPath, realPath string, st os.FileInfo, ok bool) {
	if progArg == "" || logosHasShimPathComponent(progArg) {
		return "", "", nil, false
	}
	rawPath = progArg
	if !filepath.IsAbs(rawPath) {
		lp, err := pathcache.LookPath(rawPath)
		if err != nil {
			return "", "", nil, false
		}
		rawPath = lp
	}
	if logosHasShimPathComponent(rawPath) {
		return "", "", nil, false
	}
	realPath = rawPath
	if resolved, err := filepath.EvalSymlinks(rawPath); err == nil {
		realPath = resolved
	}
	realPath = filepath.Clean(realPath)
	if logosHasShimPathComponent(realPath) {
		return "", "", nil, false
	}
	info, err := os.Stat(realPath)
	if err != nil || !info.Mode().IsRegular() {
		return "", "", nil, false
	}
	return filepath.Clean(rawPath), realPath, info, true
}

// logosVerifyDirectCompilerBackend parses the driver's -### output to establish
// the underlying compiler executable and reject toolchain-selection shims (such
// as swiftly, xcrun, asdf, or mise) whose selected toolchain can vary by
// working-directory version files without mutating the shim executable.
func logosVerifyDirectCompilerBackend(rawProg, resolvedDriver string, dashHashOut []byte) (backendReal, backendStat string, ok bool) {
	if logosHasShimPathComponent(rawProg) || logosHasShimPathComponent(resolvedDriver) {
		return "", "", false
	}
	var installedDir string
	var subFields []string
	for _, line := range strings.Split(string(dashHashOut), "\n") {
		trimmed := strings.TrimRight(line, "\r")
		if rest, found := strings.CutPrefix(trimmed, "InstalledDir:"); found {
			installedDir = strings.TrimSpace(rest)
			continue
		}
		if subFields == nil && strings.HasPrefix(trimmed, " ") && !strings.HasPrefix(trimmed, " (in-process)") {
			fields, err := quoted.Split(strings.TrimSpace(trimmed))
			if err != nil || len(fields) == 0 || fields[0] == "" {
				return "", "", false
			}
			subFields = fields
		}
	}
	if len(subFields) == 0 {
		return "", "", false
	}

	subExe := subFields[0]
	if !filepath.IsAbs(subExe) && !strings.ContainsAny(subExe, `/\`) {
		lp, err := pathcache.LookPath(subExe)
		if err != nil {
			return "", "", false
		}
		subExe = lp
	}
	subReal := subExe
	if resolved, err := filepath.EvalSymlinks(subExe); err == nil {
		subReal = resolved
	}
	subReal = filepath.Clean(subReal)
	if logosHasShimPathComponent(subReal) {
		return "", "", false
	}
	st, err := os.Stat(subReal)
	if err != nil || !st.Mode().IsRegular() {
		return "", "", false
	}

	subBase := strings.TrimSuffix(strings.ToLower(filepath.Base(subReal)), ".exe")
	isClangFrontend := slices.Contains(subFields[1:], "-cc1") || strings.HasPrefix(subBase, "clang")
	if isClangFrontend {
		// Direct Clang invocations execute the resolved driver binary itself for -cc1.
		// Selection shims (e.g. swiftly or xcrun) dispatch to a different toolchain's clang.
		if subReal != resolvedDriver {
			return "", "", false
		}
		return subReal, statString(st), true
	}

	if installedDir != "" {
		instReal := installedDir
		if resolved, err := filepath.EvalSymlinks(installedDir); err == nil {
			instReal = resolved
		}
		if filepath.Clean(instReal) != filepath.Dir(resolvedDriver) {
			return "", "", false
		}
	}

	// Separate backend binaries (e.g. GCC's cc1/cc1plus) must live under the same
	// <prefix>/{lib,libexec}/... installation root as <prefix>/bin/<driver>.
	driverDir := filepath.Dir(resolvedDriver)
	if strings.ToLower(filepath.Base(driverDir)) != "bin" {
		return "", "", false
	}
	installRoot := filepath.Dir(driverDir)
	rel, err := filepath.Rel(installRoot, subReal)
	if err != nil {
		return "", "", false
	}
	relSlash := filepath.ToSlash(rel)
	if !strings.HasPrefix(relSlash, "lib/") && !strings.HasPrefix(relSlash, "libexec/") {
		return "", "", false
	}
	return subReal, statString(st), true
}

func logosGccIDDiskPath(b *Builder, memKey string, compiler []string, language string) (diskPath, resolvedDriver string) {
	if memKey == "" || cfg.BuildN || len(cfg.BuildToolexec) != 0 || len(compiler) == 0 {
		return "", ""
	}
	cacheRoot := logosGccIDCacheRoot()
	if cacheRoot == "" {
		return "", ""
	}
	_, prog, st, ok := logosResolveGccDriver(compiler[0])
	if !ok {
		return "", ""
	}
	workDir := ""
	if b != nil {
		workDir = b.WorkDir
	}
	normArgs := logosFlagKeyArgs(compiler, workDir)

	h := sha256.New()
	writeTok := func(s string) {
		h.Write([]byte(s))
		h.Write([]byte{0})
	}
	writeTok(logosGccIDCacheDir)
	writeTok(memKey)
	writeTok(prog)
	writeTok(statString(st))
	writeTok(language)
	for _, arg := range normArgs[1:] {
		writeTok(arg)
	}
	for _, envKey := range []string{
		"PATH",
		"COMPILER_PATH",
		"GCC_EXEC_PREFIX",
		"SDKROOT",
		"DEVELOPER_DIR",
		"CCC_OVERRIDE_OPTIONS",
	} {
		writeTok(envKey + "=" + os.Getenv(envKey))
	}
	sum := hex.EncodeToString(h.Sum(nil))
	return filepath.Join(cacheRoot, logosGccIDCacheDir, sum+".json"), prog
}

func logosLoadGccToolIDDisk(b *Builder, memKey string, compiler []string, language string) (id, exe string, ok bool) {
	if memKey == "" || logosCallerIsGccCompilerID() {
		return "", "", false
	}
	p, _ := logosGccIDDiskPath(b, memKey, compiler, language)
	if p == "" {
		return "", "", false
	}
	info, err := os.Lstat(p)
	if err != nil || !info.Mode().IsRegular() {
		return "", "", false
	}
	raw, err := os.ReadFile(p)
	if err != nil {
		return "", "", false
	}
	var entry logosGccIDDiskEntry
	if err := json.Unmarshal(raw, &entry); err != nil || entry.ID == "" || entry.BackendExe == "" || entry.BackendStat == "" {
		_ = os.Remove(p)
		return "", "", false
	}
	bst, err := os.Stat(entry.BackendExe)
	if err != nil || !bst.Mode().IsRegular() || statString(bst) != entry.BackendStat {
		_ = os.Remove(p)
		return "", "", false
	}
	if entry.Exe != "" {
		st, err := os.Stat(entry.Exe)
		if err != nil || !st.Mode().IsRegular() || statString(st) != entry.ExeStat {
			_ = os.Remove(p)
			return "", "", false
		}
	}
	if now := time.Now(); now.Sub(info.ModTime()) >= logosGccIDMtimeRefreshInterval {
		_ = os.Chtimes(p, now, now)
	}
	return entry.ID, entry.Exe, true
}

func logosStoreGccToolIDDisk(b *Builder, memKey string, compiler []string, language, id, exe string, dashHashOut []byte) {
	if memKey == "" || id == "" || len(compiler) == 0 {
		return
	}
	p, resolvedDriver := logosGccIDDiskPath(b, memKey, compiler, language)
	if p == "" || resolvedDriver == "" {
		return
	}
	backendReal, backendStat, ok := logosVerifyDirectCompilerBackend(compiler[0], resolvedDriver, dashHashOut)
	if !ok {
		return
	}
	entry := logosGccIDDiskEntry{
		ID:          id,
		Exe:         exe,
		BackendExe:  backendReal,
		BackendStat: backendStat,
	}
	if exe != "" {
		st, err := os.Stat(exe)
		if err != nil || !st.Mode().IsRegular() {
			return
		}
		entry.ExeStat = statString(st)
	}
	raw, err := json.Marshal(entry)
	if err != nil {
		return
	}
	dir := filepath.Dir(p)
	if err := os.MkdirAll(dir, 0o777); err != nil {
		return
	}
	tmp, err := os.CreateTemp(dir, "gccid-*")
	if err != nil {
		return
	}
	tmpName := tmp.Name()
	if _, err := tmp.Write(raw); err != nil {
		tmp.Close()
		os.Remove(tmpName)
		return
	}
	if err := tmp.Close(); err != nil {
		os.Remove(tmpName)
		return
	}
	if err := os.Rename(tmpName, p); err != nil {
		os.Remove(tmpName)
	}
}
