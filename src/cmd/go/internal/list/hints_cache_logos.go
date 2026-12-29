// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package list

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"internal/buildcfg"
	"maps"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"cmd/go/internal/base"
	"cmd/go/internal/cache"
	"cmd/go/internal/cfg"
	"cmd/go/internal/fsys"
	"cmd/go/internal/load"
	"cmd/go/internal/logos/config"
	"cmd/go/internal/logos/settings"
)

const (
	loweredMtimeRefreshInterval = time.Hour
	logosHintsCacheSchema       = 1
)

type compileStatKey struct {
	path    string
	size    int64
	modNano int64
}

var logosHintsCompilerIDMemo sync.Map // map[compileStatKey]string

type cachedLogosHintsEnvelope struct {
	Version int               `json:"v"`
	Hints   json.RawMessage   `json:"hints,omitempty"`
	Diags   []json.RawMessage `json:"diags,omitempty"`
}

type hintsFileStamp struct {
	path    string
	size    int64
	modNano int64
}

type hintsInputSnapshot struct {
	files []hintsFileStamp
}

func (s *hintsInputSnapshot) record(path string) (os.FileInfo, bool) {
	info, err := os.Stat(path)
	if err != nil || !info.Mode().IsRegular() {
		return nil, false
	}
	s.files = append(s.files, hintsFileStamp{
		path:    path,
		size:    info.Size(),
		modNano: info.ModTime().UnixNano(),
	})
	return info, true
}

func (s *hintsInputSnapshot) unchanged() bool {
	if s == nil {
		return false
	}
	for _, f := range s.files {
		info, err := os.Stat(f.path)
		if err != nil || !info.Mode().IsRegular() || info.Size() != f.size || info.ModTime().UnixNano() != f.modNano {
			return false
		}
	}
	return true
}

// logosReusePersistedLowered reports whether out already exists as a regular
// file containing exact bytes text. When reused and older than 1 hour, it
// refreshes mtimes on out and hashDir so DiskCache.Trim retains active files
// without temp-file allocation, disk writes, or atomic renames.
func logosReusePersistedLowered(hashDir, out string, text []byte) bool {
	info, err := os.Lstat(out)
	if err != nil || !info.Mode().IsRegular() || info.Size() != int64(len(text)) {
		return false
	}
	existing, err := os.ReadFile(out)
	if err != nil || !bytes.Equal(existing, text) {
		return false
	}
	if now := time.Now(); now.Sub(info.ModTime()) >= loweredMtimeRefreshInterval {
		_ = os.Chtimes(out, now, now)
		_ = os.Chtimes(hashDir, now, now)
	}
	return true
}

func logosHintSourcesInfo(p *load.Package) (files []string, overlaid bool, ok bool) {
	files = make([]string, 0, len(p.GoFiles))
	for _, name := range p.GoFiles {
		logical := filepath.Join(p.Dir, name)
		path := logical
		if back, found := overlayReplaces[logical]; found {
			path = back
			overlaid = true
		} else if fsys.Replaced(logical) {
			overlaid = true
		}
		if _, err := os.Stat(path); err != nil {
			return nil, false, false
		}
		files = append(files, path)
	}
	return files, overlaid, true
}

func logosHintEmbedInfo(p *load.Package) (js []byte, actuals []string, overlaid bool, ok bool) {
	if len(p.Internal.Embed) == 0 {
		return nil, nil, false, false
	}
	var embed struct {
		Patterns map[string][]string
		Files    map[string]string
	}
	embed.Patterns = p.Internal.Embed
	embed.Files = make(map[string]string, len(p.EmbedFiles))
	sortedFiles := slices.Clone(p.EmbedFiles)
	slices.Sort(sortedFiles)
	actuals = make([]string, 0, len(sortedFiles))
	for _, file := range sortedFiles {
		logical := filepath.Join(p.Dir, file)
		actual := fsys.Actual(logical)
		if fsys.Replaced(logical) || (actual != "" && actual != logical) {
			overlaid = true
		}
		if _, found := overlayReplaces[logical]; found {
			overlaid = true
		}
		embed.Files[file] = actual
		actuals = append(actuals, actual)
	}
	data, err := json.Marshal(&embed)
	if err != nil {
		return nil, nil, overlaid, false
	}
	return data, actuals, overlaid, true
}

func logosHintsCompilerTool() (path, ver string, info os.FileInfo, ok bool) {
	p, err := base.ToolPath("compile")
	if err != nil || p == "" {
		return "", "", nil, false
	}
	st, err := os.Stat(p)
	if err != nil || !st.Mode().IsRegular() {
		return "", "", nil, false
	}
	k := compileStatKey{path: p, size: st.Size(), modNano: st.ModTime().UnixNano()}
	if cached, found := logosHintsCompilerIDMemo.Load(k); found {
		return p, cached.(string), st, true
	}
	v := fmt.Sprintf("stat:%d:%d", k.size, k.modNano)
	if out, err := exec.Command(p, "-V=full").Output(); err == nil && len(out) > 0 {
		v = strings.TrimSpace(string(out))
	}
	logosHintsCompilerIDMemo.Store(k, v)
	return p, v, st, true
}

func logosPackageModuleRoot(dir string) string {
	cur := filepath.Clean(dir)
	for cur != "" {
		if info, err := os.Stat(filepath.Join(cur, "go.mod")); err == nil && !info.IsDir() {
			return cur
		}
		parent := filepath.Dir(cur)
		if parent == cur {
			return ""
		}
		cur = parent
	}
	return ""
}

// logosDirectHintsCompileEnv resolves the exact environment that spawning
// `logos tool compile` in p.Dir would pass to cmd/compile (including module
// arena GOEXPERIMENT, wasm preemptible-loop defaults, cgo policy, and
// target_cpu GOAMD64/GOARM64 levels) without spawning an intermediate logos
// driver subprocess.
func logosDirectHintsCompileEnv(p *load.Package) (env []string, envKey string, ok bool) {
	if !cfg.Logos {
		return nil, "", false
	}
	startupExp := cfg.Getenv("GOEXPERIMENT")
	startupCgo := cfg.Getenv("CGO_ENABLED")
	amd64, arm64 := config.ArchLevels(logosTargetCPU(p))
	if v := cfg.Getenv("GOAMD64"); v != "" {
		amd64 = v
	}
	if v := cfg.Getenv("GOARM64"); v != "" {
		arm64 = v
	}
	effAMD64 := os.Getenv("GOAMD64")
	if effAMD64 == "" {
		effAMD64 = amd64
	}
	effARM64 := os.Getenv("GOARM64")
	if effARM64 == "" {
		effARM64 = arm64
	}

	modRoot := ""
	if p.Module != nil && p.Module.Dir != "" {
		modRoot = p.Module.Dir
	} else if p.Dir != "" {
		modRoot = logosPackageModuleRoot(p.Dir)
	}
	s, err := settings.Load(modRoot, settings.Flags{
		Logos: true,
		Env: settings.Env{
			GOEXPERIMENT: startupExp,
			CGO_ENABLED:  startupCgo,
			GOAMD64:      effAMD64,
			GOARM64:      effARM64,
		},
		GOROOTSrc: cfg.GOROOTsrc,
	})
	if err != nil || s == nil {
		return nil, "", false
	}
	rawExp := s.Experiment
	exp, err := buildcfg.ParseGOEXPERIMENT(cfg.Goos, cfg.Goarch, rawExp)
	if err != nil {
		return nil, "", false
	}
	if want, apply := settings.PreemptibleDefaultWith(rawExp, startupExp, exp.PreemptibleLoops, true, cfg.Goarch, s.PreemptibleLoops); apply {
		rawExp = want
		if _, err := buildcfg.ParseGOEXPERIMENT(cfg.Goos, cfg.Goarch, rawExp); err != nil {
			return nil, "", false
		}
	}

	cgoVal := startupCgo
	if s.Cgo.Opinion {
		if s.Cgo.Enabled {
			cgoVal = "1"
		} else {
			cgoVal = "0"
		}
	} else if cgoVal == "" {
		if cfg.BuildContext.CgoEnabled {
			cgoVal = "1"
		} else {
			cgoVal = "0"
		}
	}

	overrides := map[string]string{
		"GOOS":         cfg.Goos,
		"GOARCH":       cfg.Goarch,
		"GOEXPERIMENT": rawExp,
		"CGO_ENABLED":  cgoVal,
		"GOAMD64":      effAMD64,
		"GOARM64":      effARM64,
	}
	out := make([]string, 0, len(os.Environ())+len(overrides))
	for _, kv := range os.Environ() {
		k, _, _ := strings.Cut(kv, "=")
		if _, drop := overrides[k]; drop {
			continue
		}
		out = append(out, kv)
	}
	var keyBuf strings.Builder
	for _, k := range slices.Sorted(maps.Keys(overrides)) {
		val := overrides[k]
		out = append(out, k+"="+val)
		fmt.Fprintf(&keyBuf, "%s=%q\n", k, val)
	}
	for _, archKey := range []string{"GO386", "GOARM", "GOMIPS", "GOMIPS64", "GOPPC64", "GORISCV64", "GOWASM", "GOFIPS140", "GODEBUG", "GOCOMPILEDEBUG", "GOSSAHASH"} {
		fmt.Fprintf(&keyBuf, "%s=%q\n", archKey, os.Getenv(archKey))
	}
	return cfg.SelfEnv(out), keyBuf.String(), true
}

func logosHintsCompileCmd(p *load.Package, compileArgs []string) (*exec.Cmd, bool) {
	if len(cfg.BuildToolexec) == 0 {
		if compilePath, _, _, ok := logosHintsCompilerTool(); ok {
			if directEnv, _, envOK := logosDirectHintsCompileEnv(p); envOK {
				cmd := exec.Command(compilePath, compileArgs...)
				cmd.Dir = p.Dir
				cmd.Env = directEnv
				return cmd, true
			}
		}
	}
	exe, err := os.Executable()
	if err != nil {
		return nil, false
	}
	cmd := exec.Command(exe, append([]string{"tool", "compile"}, compileArgs...)...)
	cmd.Args[0] = "logos"
	cmd.Dir = p.Dir
	cmd.Env = cfg.SelfEnv(logosHintsEnv(p))
	return cmd, true
}

func logosHintsCacheKey(p *load.Package, sources []string, embedJSON []byte, embedActuals []string, wantGoLint, overlaid bool) (cache.ActionID, *hintsInputSnapshot, bool) {
	if p == nil || overlaid || cfg.BuildA || cfg.BuildN || len(cfg.BuildToolexec) != 0 || (cfg.BuildToolchainName != "" && cfg.BuildToolchainName != "gc") {
		return cache.ActionID{}, nil, false
	}
	cacheDir, _, err := cache.DefaultDir()
	if err != nil || cacheDir == "" || cacheDir == "off" {
		return cache.ActionID{}, nil, false
	}
	compilePath, compileVer, compileInfo, ok := logosHintsCompilerTool()
	if !ok {
		return cache.ActionID{}, nil, false
	}
	_, envKey, ok := logosDirectHintsCompileEnv(p)
	if !ok {
		return cache.ActionID{}, nil, false
	}

	snap := &hintsInputSnapshot{files: make([]hintsFileStamp, 0, len(sources)+len(embedActuals))}
	h := cache.NewHash("logos hints " + p.ImportPath)
	fmt.Fprintf(h, "logos-hints-v%d\n", logosHintsCacheSchema)
	fmt.Fprintf(h, "compile %q %q %d %d\n", compilePath, compileVer, compileInfo.Size(), compileInfo.ModTime().UnixNano())
	h.Write([]byte(envKey))
	fmt.Fprintf(h, "pkg %q dir %q\n", p.ImportPath, p.Dir)
	fmt.Fprintf(h, "golint %t\n", wantGoLint)
	if wantGoLint {
		fmt.Fprintf(h, "policy %x\n", sha256.Sum256(p.Internal.LogosLint))
	}
	for _, src := range sources {
		if _, ok := snap.record(src); !ok {
			return cache.ActionID{}, nil, false
		}
		sum, err := cache.ReadFileHash(src)
		if err != nil {
			return cache.ActionID{}, nil, false
		}
		fmt.Fprintf(h, "src %q %x\n", src, sum)
	}
	cachePrefix := filepath.Clean(cacheDir) + string(filepath.Separator)
	for _, imp := range p.Imports {
		exp := exportsOf[imp]
		if exp == "" {
			fmt.Fprintf(h, "imp-none %q\n", imp)
			continue
		}
		var sum [cache.HashSize]byte
		if strings.HasPrefix(filepath.Clean(exp), cachePrefix) {
			sum, err = cache.FileHash(exp)
		} else {
			sum, err = cache.ReadFileHash(exp)
		}
		if err != nil {
			return cache.ActionID{}, nil, false
		}
		fmt.Fprintf(h, "imp %q %x\n", imp, sum)
	}
	if len(embedJSON) > 0 {
		fmt.Fprintf(h, "embedcfg %x\n", sha256.Sum256(embedJSON))
		for _, ef := range embedActuals {
			if _, ok := snap.record(ef); !ok {
				return cache.ActionID{}, nil, false
			}
			sum, err := cache.ReadFileHash(ef)
			if err != nil {
				return cache.ActionID{}, nil, false
			}
			fmt.Fprintf(h, "embed %q %x\n", ef, sum)
		}
	}
	return h.Sum(), snap, true
}

func logosLoadCachedHintsAndDiags(id cache.ActionID) (json.RawMessage, []json.RawMessage, bool) {
	raw, _, err := cache.GetBytes(cache.Default(), id)
	if err != nil {
		return nil, nil, false
	}
	var env cachedLogosHintsEnvelope
	if err := json.Unmarshal(raw, &env); err != nil || env.Version != logosHintsCacheSchema {
		cache.RemoveEntry(cache.Default(), id)
		return nil, nil, false
	}
	return env.Hints, env.Diags, true
}

func logosStoreCachedHintsAndDiags(id cache.ActionID, hints json.RawMessage, diags []json.RawMessage) {
	raw, err := json.Marshal(cachedLogosHintsEnvelope{
		Version: logosHintsCacheSchema,
		Hints:   hints,
		Diags:   diags,
	})
	if err != nil {
		return
	}
	c := cache.Default()
	if dc, ok := c.(*cache.DiskCache); ok {
		_, _, _ = dc.PutOptional(id, bytes.NewReader(raw))
	} else {
		_ = cache.PutBytes(c, id, raw)
	}
}
