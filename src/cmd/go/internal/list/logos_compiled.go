// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package list

import (
	"bytes"
	"cmp"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"go/parser"
	"go/scanner"
	"go/token"
	"internal/logosfile"
	"io/fs"
	"maps"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"cmd/go/internal/base"
	"cmd/go/internal/cache"
	"cmd/go/internal/cfg"
	"cmd/go/internal/fsys"
	"cmd/go/internal/load"
	"cmd/go/internal/lockedfile"

	"cmd/go/internal/logos/config"
	"cmd/go/internal/logos/settings"
	"cmd/internal/logos/editmap"
	"cmd/internal/logosowned"
	"cmd/internal/robustio"
)

var (
	logosStage          string
	logosImplicitExport bool
	logosExtraDiags     map[*load.Package][]json.RawMessage
)

type logosLoweredFile struct {
	File         string          `json:",omitempty"`
	LogosLowered string          `json:",omitempty"`
	LogosEditMap json.RawMessage `json:",omitempty"`
}

func init() {
	if cfg.Logos {
		CmdList.Flag.BoolVar(&settings.CommandLine.JSON, "json-diagnostics", false, "")
	}
}

func logosArmCompiled() {
	// Listing lowers LoGOs sources for export data, but verification
	// stays off: code logos build accepts must list even when logos
	// eject would refuse it as fork-only (SPEC T-0.3).
	if !cfg.Logos || !*listCompiled {
		return
	}
	logosImplicitExport = !*listExport && !*listFind && (cfg.Goos == "android" || cfg.Goos == "ios")
	if logosImplicitExport {
		*listExport = true
	}
	dir, err := os.MkdirTemp("", "logoslist")
	if err != nil {
		base.Fatalf("logos list: creating lowering directory: %v", err)
	}
	logosStage = dir
	logosExtraDiags = make(map[*load.Package][]json.RawMessage)
	base.AtExit(func() {
		load.DisarmLogosEject()
		os.RemoveAll(dir)
	})
	load.ArmLogosEject(dir, false)
}

func logosPublishLowered(p *load.Package) bool {
	return p.Internal.LogosEject && *listExport && !*listFind && !p.Incomplete && p.Error == nil && p.Export != ""
}

func logosListPackage(p *load.Package) any {
	if logosImplicitExport {
		p.Export, p.BuildID = "", ""
	}
	if logosStage == "" || (p.Standard && !logosPublishLowered(p)) {
		return &p.PackagePublic
	}
	out := &logosPackage{PackagePublic: &p.PackagePublic}
	files, prepared := logosPrepared[p]
	var err error
	if !prepared {
		files, err = logosFiles(p, logosStage)
		if err != nil {
			logosExportError(p, err)
		}
	}
	if !p.Standard {
		out.LogosFiles = files
	}
	wantHints := !listJson || listJsonFields.needAny("LogosHints")
	wantGoDiags := settings.Current().JSON && !p.IsLogos() && p.Internal.LogosLint != nil && (!listJson || listJsonFields.needAny("LogosDiags"))
	if !p.Standard && !p.DepOnly && (wantHints || wantGoDiags) {
		hints, diags := logosHintsAndDiags(p, logosStage)
		if wantHints {
			out.LogosHints = hints
		}
		out.LogosDiags = append(out.LogosDiags, diags...)
	}
	if extra := logosExtraDiags[p]; len(extra) > 0 {
		out.LogosDiags = append(out.LogosDiags, extra...)
	}
	if p.Error != nil {
		for line := range strings.SplitSeq(p.Error.Err.Error(), "\n") {
			if strings.HasPrefix(line, "{") {
				out.LogosDiags = append(out.LogosDiags, json.RawMessage(line))
			}
		}
	}
	return out
}

type logosPackage struct {
	*load.PackagePublic

	LogosFiles []logosLoweredFile `json:",omitempty"`
	LogosHints json.RawMessage    `json:",omitempty"`
	LogosDiags []json.RawMessage  `json:",omitempty"`
}

func logosFillCompiled(pkgs []*load.Package) {
	if logosStage == "" || !cfg.Logos || !*listCompiled {
		return
	}
	exportsOf = make(map[string]string, len(pkgs))
	for _, q := range pkgs {
		exportsOf[q.ImportPath] = cmp.Or(logosNativeExports[q], q.Export)
	}
	overlayReplaces = nil
	if data, err := os.ReadFile(fsys.OverlayFile); err == nil {
		var ov struct {
			Replace map[string]string `json:"Replace"`
		}
		if json.Unmarshal(data, &ov) == nil {
			overlayReplaces = ov.Replace
		}
	}
}

var exportsOf map[string]string

var overlayReplaces map[string]string

func logosFiles(p *load.Package, stage string) ([]logosLoweredFile, error) {
	dir := logosStageDir(p, stage)
	names := p.GoFiles
	publish := logosPublishLowered(p)
	if publish {
		names = p.CompiledGoFiles
	}
	var represented map[string]bool
	if publish {
		represented = make(map[string]bool)
		for _, n := range p.GoFiles {
			represented[filepath.Base(n)] = true
			represented[logosEjectedName(filepath.Base(n))] = true
			represented[logosStagedName(p, n)] = true
		}
		for _, n := range p.CgoFiles {
			represented[filepath.Base(n)] = true
			represented[logosEjectedName(filepath.Base(n))] = true
			represented[logosStagedName(p, n)] = true
		}
		for _, n := range names {
			represented[filepath.Base(n)] = true
			represented[logosEjectedName(filepath.Base(n))] = true
			represented[logosStagedName(p, n)] = true
		}
	}
	var out []logosLoweredFile
	for i, name := range names {
		if !logosfile.Is(name) {
			continue
		}
		logicalBase := logosEjectedName(filepath.Base(name))
		lowered := filepath.Join(dir, logosStagedName(p, name))
		text, err := os.ReadFile(lowered)
		if err != nil {
			if publish {
				return nil, fmt.Errorf("reading lowered %s: %w", name, err)
			}
			continue
		}
		if publish {
			rebased := logosRebaseLineDirectives(text, p.Dir, name)
			path, err := logosPersistLowered(p.ImportPath, logicalBase, p.Dir, rebased)
			if err != nil {
				return nil, fmt.Errorf("persisting lowered %s: %w", name, err)
			}
			p.CompiledGoFiles[i] = path
		}
		if listJson && !listJsonFields.needAny("LogosFiles") {
			continue
		}
		raw, err := os.ReadFile(lowered + editmap.Suffix)
		if err == nil {
			out = append(out, logosLoweredFile{File: name, LogosLowered: string(text), LogosEditMap: json.RawMessage(raw)})
		}
	}
	if publish && p.CompiledGoFiles != nil {
		if err := logosAppendHelpers(p, dir, represented); err != nil {
			return nil, err
		}
	}
	return out, nil
}

func logosExportGoFiles(p *load.Package, original []string) []string {
	if len(p.CgoFiles) == 0 {
		return slices.Clone(p.CompiledGoFiles)
	}
	files := slices.Clone(p.GoFiles)
	for i, name := range files {
		if !logosfile.Is(name) {
			continue
		}
		base := logosEjectedName(filepath.Base(name))
		staged := logosStagedName(p, name)
		for j, input := range original {
			if logosEjectedName(filepath.Base(input)) == base || logosStagedName(p, input) == staged {
				files[i] = p.CompiledGoFiles[j]
				break
			}
		}
	}
	return append(files, p.CompiledGoFiles[len(original):]...)
}

var logosOwnedReqs map[*load.Package][]logosowned.Request

func logosAppendHelpers(p *load.Package, dir string, represented map[string]bool) error {
	seen := make(map[string]bool, len(p.CompiledGoFiles))
	for _, existing := range p.CompiledGoFiles {
		seen[existing] = true
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		if !errors.Is(err, fs.ErrNotExist) {
			return fmt.Errorf("reading staged helpers in %s: %w", dir, err)
		}
		entries = nil
	}
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		name := entry.Name()
		if strings.HasPrefix(name, ".") || !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") || represented[name] {
			continue
		}
		path := filepath.Join(dir, name)
		text, err := os.ReadFile(path)
		if err != nil {
			return fmt.Errorf("reading staged helper %s: %w", path, err)
		}
		pkgName, err := logosPackageClause(text)
		if err != nil || pkgName != p.Name {
			continue
		}
		persisted, err := logosPersistLowered(p.ImportPath, name, p.Dir, text)
		if err != nil {
			return fmt.Errorf("persisting staged helper %s: %w", name, err)
		}
		if seen[persisted] {
			continue
		}
		seen[persisted] = true
		p.CompiledGoFiles = append(p.CompiledGoFiles, persisted)
	}
	seenIDs := make(map[string]bool)
	for _, req := range logosOwnedReqs[p] {
		if seenIDs[req.ID] {
			continue
		}
		seenIDs[req.ID] = true
		path, err := logosPersistLowered(p.ImportPath, "logos_owned_"+req.ID+".go", p.Dir, []byte(req.Source))
		if err != nil {
			return fmt.Errorf("persisting logos-owned helper %s: %w", req.ID, err)
		}
		if seen[path] {
			continue
		}
		seen[path] = true
		p.CompiledGoFiles = append(p.CompiledGoFiles, path)
	}
	return nil
}

func logosPackageClause(text []byte) (string, error) {
	file, err := parser.ParseFile(token.NewFileSet(), "", text, parser.PackageClauseOnly)
	if err != nil {
		return "", err
	}
	return file.Name.Name, nil
}

func logosPersistLowered(pkg, name, dir string, text []byte) (string, error) {
	cacheDir, _, err := cache.DefaultDir()
	if err != nil {
		return "", err
	}
	h := sha256.New()
	fmt.Fprintf(h, "%s/%s\x00%s\x00%s\x00", cfg.Goos, cfg.Goarch, pkg, dir)
	h.Write(text)
	root := filepath.Join(cacheDir, "logos-lowered")
	if err := os.MkdirAll(root, 0o777); err != nil {
		return "", err
	}
	guardPath := filepath.Join(root, ".lock")
	guard, guardErr := lockedfile.OpenFile(guardPath, os.O_RDONLY|os.O_CREATE, 0666)
	if guardErr != nil {
		if !errors.Is(guardErr, errors.ErrUnsupported) {
			return "", guardErr
		}
	} else {
		if fi, statErr := guard.Stat(); statErr != nil || !fi.Mode().IsRegular() {
			guard.Close()
			if statErr != nil {
				return "", statErr
			}
			return "", fmt.Errorf("logos-lowered guard %s is not a regular file", guardPath)
		}
		defer guard.Close()
	}
	hashDir := filepath.Join(root, fmt.Sprintf("%x", h.Sum(nil)))
	out := filepath.Join(hashDir, name)
	if err := os.MkdirAll(hashDir, 0o777); err != nil {
		return "", err
	}
	tmp, err := os.CreateTemp(hashDir, ".tmp-*")
	if err != nil {
		return "", err
	}
	defer os.Remove(tmp.Name())
	_, err = tmp.Write(text)
	if closeErr := tmp.Close(); err == nil {
		err = closeErr
	}
	if err != nil {
		return "", err
	}
	if err := robustio.Rename(tmp.Name(), out); err != nil {
		return "", err
	}
	return out, nil
}

func logosRebaseLineDirectives(text []byte, dir, name string) []byte {
	source := name
	if !filepath.IsAbs(source) {
		source = filepath.Join(dir, source)
	}
	source = filepath.Clean(source)
	prefixes := []string{"//line " + filepath.Base(source) + ":"}
	if actual := fsys.Actual(source); actual != "" && filepath.Base(actual) != filepath.Base(source) {
		prefixes = append(prefixes, "//line "+filepath.Base(actual)+":")
	}
	replacement := "//line " + source + ":"
	fs := token.NewFileSet()
	file := fs.AddFile("", -1, len(text))
	var sc scanner.Scanner
	sc.Init(file, text, nil, scanner.ScanComments)
	var buf bytes.Buffer
	last := 0
	for {
		pos, tok, lit := sc.Scan()
		if tok == token.EOF {
			break
		}
		if tok != token.COMMENT {
			continue
		}
		off := file.Offset(pos)
		if off != 0 && text[off-1] != '\n' {
			continue
		}
		var matched, rest string
		for _, prefix := range prefixes {
			if r, ok := strings.CutPrefix(lit, prefix); ok {
				matched, rest = prefix, r
				break
			}
		}
		if matched == "" {
			continue
		}
		line, col, ok := strings.Cut(rest, ":")
		if !ok || line == "" || col == "" {
			continue
		}
		if _, err := strconv.Atoi(line); err != nil || line[0] < '0' || line[0] > '9' {
			continue
		}
		if _, err := strconv.Atoi(col); err != nil || col[0] < '0' || col[0] > '9' {
			continue
		}
		buf.Write(text[last:off])
		buf.WriteString(replacement)
		last = off + len(matched)
	}
	if buf.Len() == 0 {
		return text
	}
	buf.Write(text[last:])
	return buf.Bytes()
}

func logosEjectedName(name string) string {
	return strings.TrimSuffix(name, filepath.Ext(name)) + ".go"
}

func logosStagedName(p *load.Package, name string) string {
	if !filepath.IsAbs(name) {
		name = filepath.Join(p.Dir, name)
	}
	if actual := fsys.Actual(name); actual != "" {
		name = actual
	}
	return logosEjectedName(filepath.Base(name))
}

func logosHintsAndDiags(p *load.Package, stage string) (json.RawMessage, []json.RawMessage) {
	exe, err := os.Executable()
	if err != nil {
		return nil, nil
	}
	work, err := os.MkdirTemp(stage, "hints")
	if err != nil {
		return nil, nil
	}
	defer os.RemoveAll(work)
	importcfg := filepath.Join(work, "importcfg")
	if err := os.WriteFile(importcfg, logosImportCfg(p), 0o666); err != nil {
		return nil, nil
	}
	sources, ok := logosHintSources(p)
	if !ok || len(sources) == 0 {
		return nil, nil
	}
	out := filepath.Join(work, "hints.json")
	args := []string{"tool", "compile", "-p", p.ImportPath, "-importcfg", importcfg,
		"-logos.mode=hints", "-logos.hintsout=" + out, "-o", filepath.Join(work, "x.a")}
	if embedCfg, ok := logosHintEmbedCfg(p, work); ok {
		args = append(args, "-embedcfg", embedCfg)
	}
	wantGoLint := settings.Current().JSON && !p.IsLogos() && p.Internal.LogosLint != nil &&
		p.Internal.TestmainGo == nil && p.Error == nil && !p.UsesCgo() && !p.UsesSwig()
	if wantGoLint {
		cfgFile := filepath.Join(work, "logos.cfg.json")
		if err := os.WriteFile(cfgFile, p.Internal.LogosLint, 0o666); err == nil {
			args = append(args, "-logos.cfg="+cfgFile, "-logos.lintonly", "-logos.json")
		} else {
			wantGoLint = false
		}
	}
	cmd := exec.Command(exe, append(args, sources...)...)
	cmd.Args[0] = "logos"
	cmd.Dir = p.Dir
	cmd.Env = cfg.SelfEnv(logosHintsEnv(p))
	var combined bytes.Buffer
	cmd.Stdout, cmd.Stderr = &combined, &combined
	runErr := cmd.Run()
	if runErr != nil && !wantGoLint {
		return nil, nil
	}
	var hints json.RawMessage
	if data, err := os.ReadFile(out); err == nil && len(data) > 0 {
		hints = json.RawMessage(data)
	}
	var diags []json.RawMessage
	if wantGoLint {
		for line := range strings.SplitSeq(combined.String(), "\n") {
			line = strings.TrimSpace(line)
			if strings.HasPrefix(line, "{") && strings.Contains(line, `"rule_id":"`) && !strings.Contains(line, `"rule_id":""`) {
				diags = append(diags, json.RawMessage(line))
			}
		}
	}
	return hints, diags
}

func logosHintEmbedCfg(p *load.Package, work string) (string, bool) {
	if len(p.Internal.Embed) == 0 {
		return "", false
	}
	var embed struct {
		Patterns map[string][]string
		Files    map[string]string
	}
	embed.Patterns = p.Internal.Embed
	embed.Files = make(map[string]string, len(p.EmbedFiles))
	for _, file := range p.EmbedFiles {
		embed.Files[file] = fsys.Actual(filepath.Join(p.Dir, file))
	}
	js, err := json.Marshal(&embed)
	if err != nil {
		return "", false
	}
	path := filepath.Join(work, "embedcfg")
	if err := os.WriteFile(path, js, 0o666); err != nil {
		return "", false
	}
	return path, true
}

func logosImportCfg(p *load.Package) []byte {
	var buf []byte
	for _, imp := range p.Imports {
		if e := exportsOf[imp]; e != "" {
			buf = append(buf, fmt.Sprintf("packagefile %s=%s\n", imp, e)...)
		}
	}
	return buf
}

func logosHintSources(p *load.Package) ([]string, bool) {
	files := make([]string, 0, len(p.GoFiles))
	for _, name := range p.GoFiles {
		path := filepath.Join(p.Dir, name)
		if back, ok := overlayReplaces[path]; ok {
			path = back
		}
		if _, err := os.Stat(path); err != nil {
			return nil, false
		}
		files = append(files, path)
	}
	return files, true
}

func logosHintsEnv(p *load.Package) []string {
	overrides := map[string]string{
		"GOEXPERIMENT": cfg.Getenv("GOEXPERIMENT"),
		"CGO_ENABLED":  cfg.Getenv("CGO_ENABLED"),
	}
	amd64, arm64 := config.ArchLevels(logosTargetCPU(p))
	if v := cfg.Getenv("GOAMD64"); v != "" {
		amd64 = v
	}
	if v := cfg.Getenv("GOARM64"); v != "" {
		arm64 = v
	}
	if os.Getenv("GOAMD64") == "" {
		overrides["GOAMD64"] = amd64
	}
	if os.Getenv("GOARM64") == "" {
		overrides["GOARM64"] = arm64
	}
	env := make([]string, 0, len(os.Environ())+len(overrides))
	for _, kv := range os.Environ() {
		k, _, _ := strings.Cut(kv, "=")
		if _, drop := overrides[k]; drop {
			continue
		}
		env = append(env, kv)
	}
	for _, k := range slices.Sorted(maps.Keys(overrides)) {
		env = append(env, k+"="+overrides[k])
	}
	return env
}

func logosTargetCPU(p *load.Package) string {
	if p.Module == nil || p.Module.Dir == "" {
		return ""
	}
	m := settings.ModuleAt(p.Module.Dir)
	if m.Err != nil || m.File == nil {
		return ""
	}
	return m.File.Build.TargetCPU
}

func logosListNeedsBuildAction(p *load.Package) bool {
	if p.Standard && (p.ImportPath == "builtin" || p.ImportPath == "unsafe") {
		return false
	}
	return len(p.GoFiles)+len(p.CgoFiles) > 0
}

func logosListNeedsLowered(pkgs []*load.Package) bool {
	if logosStage == "" || *listExport || *listFind {
		return false
	}
	for _, p := range pkgs {
		if p.Internal.LogosEject {
			return true
		}
	}
	return false
}

func logosResolveEmbeds(pkgs []*load.Package) {
	for _, p := range load.PackageList(pkgs) {
		load.ResolvePackageEmbeds(p)
	}
}

func logosTestHints(pkgs []*load.Package) map[*load.Package]json.RawMessage {
	wantHints := !listJson || listJsonFields.needAny("LogosHints")
	wantGoDiags := settings.Current().JSON && (!listJson || listJsonFields.needAny("LogosDiags"))
	if !wantHints && !wantGoDiags {
		return nil
	}
	hints := make(map[*load.Package]json.RawMessage)
	for _, p := range pkgs {
		if p.ForTest == "" || p.DepOnly || p.Standard || p.Internal.TestmainGo != nil {
			continue
		}
		if !p.IsLogos() && !wantHints && p.Internal.LogosLint == nil {
			continue
		}
		for _, dep := range p.Internal.Imports {
			export := logosNativeExports[dep]
			if export == "" {
				export = dep.Export
			}
			exportsOf[dep.ImportPath] = export
		}
		h, diags := logosHintsAndDiags(p, logosStage)
		if wantHints && len(h) > 0 {
			hints[p] = h
		}
		if len(diags) > 0 {
			logosExtraDiags[p] = diags
		}
	}
	return hints
}
