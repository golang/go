// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package work

import (
	"bytes"
	"crypto/sha256"
	"errors"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"maps"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"

	"cmd/go/internal/cache"
	"cmd/go/internal/cfg"
	"cmd/go/internal/fsys"
	"cmd/go/internal/str"
	"cmd/internal/buildid"
	"cmd/internal/pathcache"
)

type cgoCache struct {
	disk                *cache.DiskCache
	build               *Action
	base, tool, grouped cache.ActionID
	verify              bool

	mu         sync.Mutex
	inputs     map[string][cache.HashSize]byte
	incomplete bool
}

type cgoEntry struct {
	cache *cgoCache
	id    cache.ActionID
	files map[string][cache.HashSize]byte
}

type cgoProbe struct {
	dir   string
	env   []string
	paths map[string]bool
}

type cgoGeneration struct {
	env, cgoflags, ldflags, cppflags, cflags, files []string
}

func (b *Builder) newCgoCache(a *Action, base cache.ActionID) (*cgoCache, cache.ActionID) {
	if os.Getenv("LOGOS_CGO_INCREMENTAL") != "1" {
		return nil, base
	}
	p := a.Package
	if runtime.GOOS == "windows" || cfg.Goos == "aix" || cfg.BuildN || cfg.BuildToolchainName != "gc" || ldBuildmode == "c-archive" || ldBuildmode == "c-shared" ||
		p.Error != nil || p.UsesSwig() || p.Internal.Cover.Mode != "" || logosNoCacheReason(a) != "" ||
		len(p.CgoPkgConfig)+len(p.SFiles)+len(p.MFiles)+len(p.FFiles)+len(p.CXXFiles) != 0 {
		return nil, base
	}
	disk, ok := cache.Default().(*cache.DiskCache)
	if !ok {
		return nil, base
	}
	tool, ok := b.cgoToolKey(a)
	if !ok {
		return nil, base
	}
	grouped := base
	base = cache.Subkey(base, "cgo tools "+string(tool[:]))
	c := &cgoCache{disk: disk, build: a, base: base, tool: tool, grouped: grouped, inputs: make(map[string][cache.HashSize]byte)}
	data, _, err := cache.GetBytes(disk, c.packageIndex())
	c.verify = errors.Is(err, cache.ErrVerifyMode)
	if err == nil && !cfg.BuildA && len(data) != 0 {
		paths := strings.Split(string(data), "\x00")
		if id, ok := c.packageID(paths, nil); ok {
			c.aliasExplainID(id)
			return c, id
		}
	}
	id := cache.Subkey(base, "cgo inputs unknown")
	c.aliasExplainID(id)
	return c, id
}

func (c *cgoCache) aliasExplainID(id cache.ActionID) {
	if !explainEnabled() || c.grouped == id {
		return
	}
	explainState.Lock()
	defer explainState.Unlock()
	digests := explainState.inputs[c.grouped]
	if digests == nil {
		return
	}
	if explainState.inputs == nil {
		explainState.inputs = make(map[cache.ActionID]map[string]string)
	}
	explainState.inputs[id] = digests
}

func (b *Builder) cgoToolKey(a *Action) (cache.ActionID, bool) {
	p := a.Package
	cc := b.ccExe()
	h := cache.NewHash("cgo tools " + p.ImportPath)
	fmt.Fprintf(h, "cgo-v1 %q %q %q %q %q %q %t %t %t\n", p.ImportPath, b.toolID("cgo"), cfg.Goos, cfg.Goarch, cfg.CleanGOEXPERIMENT, ldBuildmode, cfg.BuildTrimpath, cfg.BuildASan, cfg.BuildMSan)
	key, val, _ := cfg.GetArchEnv()
	fmt.Fprintf(h, "%s=%q %q %q\n", key, val, cfgChangedEnv, logosCgoToolEnv())
	for _, name := range []string{"CPATH", "C_INCLUDE_PATH", "GCC_EXEC_PREFIX", "COMPILER_PATH", "SDKROOT", "MACOSX_DEPLOYMENT_TARGET", "SOURCE_DATE_EPOCH", "GO_BUILDER_NAME"} {
		fmt.Fprintf(h, "%s=%q\n", name, os.Getenv(name))
	}
	for _, argv := range [][]string{cc, cfg.BuildToolexec} {
		if len(argv) == 0 {
			continue
		}
		exe, err := pathcache.LookPath(argv[0])
		if err != nil || !filepath.IsAbs(exe) {
			return cache.ActionID{}, false
		}
		sum, err := cache.FileHash(exe)
		if err != nil {
			return cache.ActionID{}, false
		}
		fmt.Fprintf(h, "driver %q %q %x\n", argv, exe, sum)
	}
	if len(cc) == 1 {
		id, _, err := b.gccToolID(cc[0], "c")
		if err != nil || id == "" {
			return cache.ActionID{}, false
		}
		fmt.Fprintf(h, "version %q\n", id)
	} else {
		version, err := b.Shell(a).runOut(p.Dir, b.cCompilerEnv(), cc, "--version")
		if err != nil || len(bytes.TrimSpace(version)) == 0 {
			return cache.ActionID{}, false
		}
		fmt.Fprintf(h, "version %q\n", version)
	}
	return h.Sum(), true
}

func (c *cgoCache) packageIndex() cache.ActionID {
	return cache.Subkey(c.base, "cgo package inputs "+c.build.Package.Dir)
}

func (c *cgoCache) packageID(paths []string, observed map[string][cache.HashSize]byte) (cache.ActionID, bool) {
	h := cache.NewHash("cgo package inputs")
	fmt.Fprintf(h, "package %x\n", c.base)
	for i, path := range paths {
		if !filepath.IsAbs(path) || filepath.Clean(path) != path || i > 0 && path <= paths[i-1] {
			return cache.ActionID{}, false
		}
		sum, ok := observed[path]
		if !ok {
			if fsys.Replaced(path) {
				return cache.ActionID{}, false
			}
			info, err := os.Stat(path)
			if err != nil || !info.Mode().IsRegular() {
				return cache.ActionID{}, false
			}
			sum, ok = cgoInputHash(path)
			if !ok {
				return cache.ActionID{}, false
			}
		}
		name := strings.TrimPrefix(path, c.build.Package.Dir+string(filepath.Separator))
		fmt.Fprintf(h, "%q %x\n", name, sum)
	}
	return h.Sum(), true
}

func (c *cgoCache) finish(a *Action) error {
	paths := slices.Sorted(maps.Keys(c.inputs))
	if a.inputSnapshot == nil {
		a.inputSnapshot = &inputSnapshot{}
	}
	for _, path := range paths {
		a.inputSnapshot.files = append(a.inputSnapshot.files, inputFile{path: path, hash: buildid.HashToString(c.inputs[path])})
	}
	if file := changedInput(a); file != "" {
		return fmt.Errorf("input changed during build: %s", file)
	}
	id, ok := c.packageID(paths, c.inputs)
	complete := ok && !c.incomplete && len(paths) > 0
	if !complete {
		id = cache.Subkey(c.base, "untracked cgo inputs")
	}
	a.actionID = id
	tag := buildid.HashToString(id)
	a.buildID = tag + buildIDSeparator + tag
	if a.json != nil {
		a.json.ActionID = tag
	}
	c.aliasExplainID(id)
	if explainEnabled() {
		key := explainKey(a)
		explainState.Lock()
		if record, ok := explainState.records[key]; ok {
			record.Action = buildid.HashToString(id)
			if digests := explainState.inputs[id]; digests != nil {
				record.Groups = digests
			}
			explainState.records[key] = record
		}
		explainState.Unlock()
	}
	if complete && !c.verify {
		_, _, _ = c.disk.PutOptional(c.packageIndex(), strings.NewReader(strings.Join(paths, "\x00")))
	}
	return nil
}

func (c *cgoCache) entry(a *Action, h *cache.Hash, paths map[string]bool) *cgoEntry {
	e := &cgoEntry{cache: c, files: make(map[string][cache.HashSize]byte)}
	pathList := slices.Sorted(maps.Keys(paths))
	for _, path := range pathList {
		if fsys.Replaced(path) {
			return c.untracked()
		}
		info, err := os.Stat(path)
		if err != nil || !info.Mode().IsRegular() {
			return c.untracked()
		}
		sum, ok := cgoInputHash(path)
		if !ok {
			return c.untracked()
		}
		e.files[path] = sum
		fmt.Fprintf(h, "file %q %x\n", cgoPath(path, a.Objdir), sum)
	}
	e.id = h.Sum()
	c.mu.Lock()
	defer c.mu.Unlock()
	for path, sum := range e.files {
		if !strings.HasPrefix(path, a.Objdir) {
			if old, ok := c.inputs[path]; ok && old != sum {
				c.incomplete = true
				return nil
			}
			c.inputs[path] = sum
		}
	}
	return e
}

func cgoInputHash(path string) ([cache.HashSize]byte, bool) {
	src, err := os.ReadFile(path)
	if err != nil {
		return [cache.HashSize]byte{}, false
	}
	if cgoUntrackedInputBytes(src) {
		return [cache.HashSize]byte{}, false
	}
	return sha256.Sum256(src), true
}

func cgoUnsafeInputText(src string) bool {
	return cgoUntrackedInputText(src)
}

var cgoUntrackedInputTokens = []string{".incbin", "__DATE__", "__TIME__", "__TIMESTAMP__", "#embed"}

func cgoUntrackedInputTokensMatch(src []byte) bool {
	for _, token := range cgoUntrackedInputTokens {
		if bytes.Contains(src, []byte(token)) {
			return true
		}
	}
	return false
}

func cgoUntrackedInputBytes(src []byte) bool {
	if cgoUntrackedInputTokensMatch(src) {
		return true
	}
	return cgoHasIdentifierTokenBytes(src, []byte("__has_include")) ||
		cgoHasIdentifierTokenBytes(src, []byte("__has_include_next"))
}

func cgoUntrackedInputText(src string) bool {
	for _, token := range cgoUntrackedInputTokens {
		if strings.Contains(src, token) {
			return true
		}
	}
	return cgoHasIdentifierTokenString(src, "__has_include") ||
		cgoHasIdentifierTokenString(src, "__has_include_next")
}

func cgoHasIdentifierTokenBytes(src, token []byte) bool {
	if len(token) == 0 {
		return false
	}
	for len(src) >= len(token) {
		i := bytes.Index(src, token)
		if i < 0 {
			return false
		}
		before := i == 0 || !cgoIdentifierByte(src[i-1])
		after := i+len(token) >= len(src) || !cgoIdentifierByte(src[i+len(token)])
		if before && after {
			return true
		}
		src = src[i+1:]
	}
	return false
}

func cgoHasIdentifierTokenString(src, token string) bool {
	if len(token) == 0 {
		return false
	}
	for len(src) >= len(token) {
		i := strings.Index(src, token)
		if i < 0 {
			return false
		}
		before := i == 0 || !cgoIdentifierByte(src[i-1])
		after := i+len(token) >= len(src) || !cgoIdentifierByte(src[i+len(token)])
		if before && after {
			return true
		}
		src = src[i+1:]
	}
	return false
}

func cgoIdentifierByte(b byte) bool {
	return b == '_' || ('a' <= b && b <= 'z') || ('A' <= b && b <= 'Z') || ('0' <= b && b <= '9')
}

func (c *cgoCache) untracked() *cgoEntry {
	c.mu.Lock()
	c.incomplete = true
	c.mu.Unlock()
	return nil
}

func cgoPath(path, objdir string) string {
	if name, ok := strings.CutPrefix(path, objdir); ok {
		return "\x00" + name
	}
	return path
}

func cgoFlags(h *cache.Hash, objdir string, flags ...[]string) bool {
	for _, list := range flags {
		fmt.Fprintf(h, "args %d\n", len(list))
		for _, arg := range list {
			if !cgoTrackedFlag(arg) {
				return false
			}
			if arg == objdir {
				arg = "\x00"
			} else if strings.HasPrefix(arg, "-ffile-prefix-map=") || strings.HasPrefix(arg, "-fdebug-prefix-map=") {
				arg = strings.Replace(arg, "="+filepath.Clean(objdir)+"=", "=\x00=", 1)
			}
			fmt.Fprintf(h, "%q\n", arg)
		}
	}
	return true
}

func cgoTrackedFlag(arg string) bool {
	if cgoUnsafeInputText(arg) {
		return false
	}
	for _, prefix := range []string{"@", "-M", "-Wp,", "-Wa,", "-fplugin", "-fmodules", "-save-temps", "-flto", "-X", "-fprofile", "-specs", "--specs", "-include-pch", "-fdump-", "-o"} {
		if strings.HasPrefix(arg, prefix) {
			return false
		}
	}
	return arg != "-P" && arg != "--coverage"
}

func (c *cgoCache) object(b *Builder, a *Action, compiler, flags []string, file string) *cgoEntry {
	h := cache.NewHash("cgo object")
	fmt.Fprintf(h, "object %x %q %q\n", c.tool, a.Package.Dir, cgoPath(file, a.Objdir))
	if !cgoFlags(h, a.Objdir, compiler, flags) {
		return c.untracked()
	}
	probe := cgoProbe{filepath.Dir(file), append(b.cCompilerEnv(), "TOOLEXEC_IMPORTPATH="+a.Package.Desc()), map[string]bool{file: true}}
	if !probe.dependencies(str.StringList(compiler, flags), filepath.Base(file)) {
		return c.untracked()
	}
	return c.entry(a, h, probe.paths)
}

func (c *cgoCache) generator(b *Builder, a *Action, g cgoGeneration) *cgoEntry {
	h := cache.NewHash("cgo generation")
	fmt.Fprintf(h, "generator %x %q %q %q\n", c.tool, a.Package.Dir, g.env, g.files)
	cc := b.ccExe()
	if !cgoFlags(h, a.Objdir, cc, g.cgoflags, g.ldflags, g.cppflags, g.cflags) {
		return c.untracked()
	}
	options := slices.DeleteFunc(str.StringList(g.cppflags, g.cflags), func(arg string) bool { return strings.HasPrefix(arg, "-g") })
	machine := slices.DeleteFunc(b.gccArchArgs(), func(flag string) bool {
		return strings.HasPrefix(flag, "-march=") || flag == "-mno-relax"
	})
	probe := cgoProbe{a.Package.Dir, append(slices.Clip(g.env), "TOOLEXEC_IMPORTPATH="+a.Package.Desc()), make(map[string]bool)}
	for _, file := range g.files {
		probe.paths[file] = true
		if !probe.preamble(cc, machine, options, file) {
			return c.untracked()
		}
	}
	return c.entry(a, h, probe.paths)
}

func (b *Builder) restoredCgoObject(a *Action, compiler, flags []string, file, outfile string) (*cgoEntry, bool) {
	if a.cgoCache == nil || filepath.Ext(file) != ".c" {
		return nil, false
	}
	entry := a.cgoCache.object(b, a, compiler, flags, file)
	return entry, entry != nil && entry.restore(b, a, []string{outfile})
}

func cgoObjectSeed(a *Action, entry *cgoEntry) cache.ActionID {
	if entry != nil {
		return entry.id
	}
	return a.actionID
}

func publishCgoObject(entry *cgoEntry, outfile string, output []byte, err error) {
	if entry != nil && err == nil && len(output) == 0 {
		entry.publish([]string{outfile})
	}
}

func (b *Builder) runCgoGeneration(a *Action, sh *Shell, objdir, cgoExe string, g cgoGeneration, gofiles, cfiles []string) error {
	p := a.Package
	var entry *cgoEntry
	var outputs []string
	if a.cgoCache != nil {
		outputs = str.StringList(gofiles, cfiles, objdir+"_cgo_export.h", objdir+"_cgo_main.c")
		entry = a.cgoCache.generator(b, a, g)
	}
	if entry == nil || !entry.restore(b, a, outputs) {
		out, err := sh.runOut(p.Dir, g.env, cfg.BuildToolexec, cgoExe, "-objdir", objdir, "-importpath", p.ImportPath, g.cgoflags, g.ldflags, "--", g.cppflags, g.cflags, g.files)
		if err := sh.reportCmd(p.ImportPath, p.Dir, out, err); err != nil {
			return err
		}
		if entry != nil && len(out) == 0 {
			entry.publish(outputs)
		}
	}
	return nil
}

func cgoPreamble(f *ast.File) string {
	var text strings.Builder
	text.WriteString("#include <stddef.h>\n#define GO_CGO_GOSTRING_TYPEDEF\n")
	for _, decl := range f.Decls {
		g, ok := decl.(*ast.GenDecl)
		if !ok || g.Tok != token.IMPORT {
			continue
		}
		for _, spec := range g.Specs {
			imp := spec.(*ast.ImportSpec)
			if imp.Path.Value != `"C"` {
				continue
			}
			comments := imp.Doc
			if comments == nil && len(g.Specs) == 1 {
				comments = g.Doc
			}
			writeCgoComments(&text, comments)
		}
	}
	return text.String()
}

func writeCgoComments(text *strings.Builder, group *ast.CommentGroup) {
	if group == nil {
		return
	}
	for _, comment := range group.List {
		s := comment.Text
		if s[1] == '/' {
			text.WriteString(s[2:])
			text.WriteByte('\n')
		} else {
			text.WriteString(s[2 : len(s)-2])
		}
	}
	text.WriteByte('\n')
}

func (p *cgoProbe) preamble(cc, machine, options []string, file string) bool {
	parsed, err := parser.ParseFile(token.NewFileSet(), file, nil, parser.ImportsOnly|parser.ParseComments|parser.SkipObjectResolution)
	if err != nil {
		return false
	}
	var text strings.Builder
	for line := range strings.Lines(cgoPreamble(parsed)) {
		if s := strings.TrimSpace(line); strings.HasPrefix(s, "#cgo ") || strings.HasPrefix(s, "#cgo\t") {
			line = "\n"
		}
		text.WriteString(line)
	}
	f, err := os.CreateTemp("", "cgo-gcc-input-*.c")
	if err != nil {
		return false
	}
	defer os.Remove(f.Name())
	if _, err := f.WriteString(text.String()); err != nil {
		f.Close()
		return false
	}
	if err := f.Close(); err != nil {
		return false
	}
	return p.dependencies(str.StringList(cc, options, machine, "-I", ".", "-x", "c"), f.Name())
}

func (p *cgoProbe) dependencies(args []string, source string) bool {
	if strings.HasPrefix(source, "@") || strings.HasPrefix(source, "-") {
		return false
	}
	filtered := make([]string, 0, len(args))
	filtered = append(filtered, args[0])
	for _, arg := range args[1:] {
		if strings.HasPrefix(arg, "-ffile-prefix-map=") || strings.HasPrefix(arg, "-fdebug-prefix-map=") {
			continue
		}
		filtered = append(filtered, arg)
	}
	args = filtered
	cmd := exec.Command(args[0], append(args[1:], "-M", "-MT", "cgo", source)...)
	cmd.Dir = p.dir
	cmd.Env = append(cmd.Environ(), p.env...)
	out, err := cmd.Output()
	if err != nil {
		return false
	}
	deps, ok := cgoDependencyNames(string(out))
	if !ok {
		return false
	}
	if deps[0] != source {
		return false
	}
	if len(deps) == 1 && filepath.IsAbs(source) {
		return false
	}
	deps = deps[1:]
	for _, name := range deps {
		path := filepath.Clean(mkAbs(p.dir, name))
		if !filepath.IsAbs(path) {
			return false
		}
		p.paths[path] = true
	}
	return true
}

func cgoDependencyNames(rule string) ([]string, bool) {
	rule, ok := strings.CutPrefix(rule, "cgo:")
	if !ok {
		return nil, false
	}
	rule = strings.TrimSpace(strings.ReplaceAll(strings.TrimSpace(rule), "\\\n", " "))
	if strings.ContainsAny(rule, "\r\n\x00:$#") {
		return nil, false
	}
	var names []string
	for len(rule) > 0 {
		var name strings.Builder
		for len(rule) > 0 && rule[0] != ' ' && rule[0] != '\t' {
			if rule[0] == '\\' {
				rule = rule[1:]
				if len(rule) == 0 || rule[0] != ' ' {
					return nil, false
				}
			}
			name.WriteByte(rule[0])
			rule = rule[1:]
		}
		names = append(names, name.String())
		rule = strings.TrimLeft(rule, " \t")
	}
	return names, len(names) > 0
}

func (e *cgoEntry) unchanged() bool {
	files := slices.Sorted(maps.Keys(e.files))
	for _, file := range files {
		want := e.files[file]
		var sum [cache.HashSize]byte
		if e.cache.build != nil {
			var ok bool
			sum, ok = cgoInputHash(file)
			if !ok {
				return false
			}
		} else {
			var err error
			sum, err = cache.ReadFileHash(file)
			if err != nil {
				return false
			}
		}
		if sum != want {
			return false
		}
	}
	if changed := changedInput(e.cache.build); changed != "" {
		return false
	}
	return true
}

func (e *cgoEntry) restore(b *Builder, a *Action, outputs []string) bool {
	for _, path := range outputs {
		if path != filepath.Join(a.Objdir, filepath.Base(path)) || !filepath.IsLocal(filepath.Base(path)) {
			return false
		}
	}
	if cfg.BuildA || e.cache.verify {
		return false
	}
	for i, dst := range outputs {
		file, meta, err := cache.GetFile(e.cache.disk, cache.Subkey(e.id, filepath.Base(dst)))
		if err == nil {
			err = b.Shell(a).CopyFile(dst, file, 0666, true)
		}
		var sum [cache.HashSize]byte
		if err == nil {
			sum, err = cache.ReadFileHash(dst)
			if err == nil && sum == meta.OutputID {
				continue
			}
		}
		for _, path := range outputs[:i+1] {
			os.Remove(path)
		}
		return false
	}
	if !e.unchanged() {
		for _, path := range outputs {
			os.Remove(path)
		}
		return false
	}
	return true
}

func (e *cgoEntry) publish(outputs []string) {
	if !e.unchanged() {
		return
	}
	for _, file := range outputs {
		f, err := os.Open(file)
		if err != nil {
			continue
		}
		_, _, _ = e.cache.disk.PutOptional(cache.Subkey(e.id, filepath.Base(file)), f)
		f.Close()
	}
}
