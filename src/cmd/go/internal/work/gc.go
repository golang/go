// Copyright 2011 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package work

import (
	"bufio"
	"bytes"
	"errors"
	"fmt"
	"internal/buildcfg"
	"internal/platform"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"

	"cmd/go/internal/base"
	"cmd/go/internal/build"
	"cmd/go/internal/cfg"
	"cmd/go/internal/fips140"
	"cmd/go/internal/fsys"
	"cmd/go/internal/gover"
	"cmd/go/internal/load"
	"cmd/go/internal/str"
	"cmd/internal/pathcache"
	"cmd/internal/quoted"
	"crypto/sha1"
)

// Tests can override this by setting $TESTGO_TOOLCHAIN_VERSION.
var ToolchainVersion = runtime.Version()

// The Go toolchain.

type gcToolchain struct{}

func (gcToolchain) compiler() string {
	return base.Tool("compile")
}

func (gcToolchain) linker() string {
	return base.Tool("link")
}

func pkgPath(a *Action) string {
	p := a.Package
	ppath := p.ImportPath
	if cfg.BuildBuildmode == "plugin" {
		ppath = pluginPath(a)
	} else if p.Name == "main" && !p.Internal.ForceLibrary {
		ppath = "main"
	}
	return ppath
}

func (gcToolchain) gc(b *Builder, a *Action, export string, importcfg, embedcfg []byte, symabis string, asmhdr bool, pgoProfile, coverCfg string, gofiles []string) (ofile string, output []byte, compile *shellCmd, err error) {
	p := a.Package
	sh := b.Shell(a)
	objdir := a.Objdir

	// earlyExport indicates we will create a named pipe and pass the -exportpipe flag to
	// the compiler for it to signal when it is done writing the export data. The compiler
	// writes the same output files independent of this.
	// TODO(matloob,thepudds): Give a more precise description of exactly what earlyExport controls.
	// TODO(matloob): Support early export with -toolexec, -x, and possibly other flags.
	hasObjectAction := slices.ContainsFunc(a.triggers, func(t *Action) bool { return t.Mode == "build" && t.Package == a.Package })
	earlyExport := export != "" && hasObjectAction && earlyExportSupported && !(cfg.BuildN || cfg.BuildX || len(cfg.BuildToolexec) > 0)
	if export == "" {
		export = objdir + "_go_.x"
	}
	ofile = objdir + "_go_.o"

	pkgpath := pkgPath(a)
	defaultGcFlags := []string{"-p", pkgpath}
	vers := gover.Local()
	if p.Module != nil {
		v := p.Module.GoVersion
		if v == "" {
			v = gover.DefaultGoModVersion
		}
		// TODO(samthanawalla): Investigate when allowedVersion is not true.
		if allowedVersion(v) {
			vers = v
		}
	}
	defaultGcFlags = append(defaultGcFlags, "-lang=go"+gover.Lang(vers))
	if p.Standard {
		defaultGcFlags = append(defaultGcFlags, "-std")
	}

	// If we're giving the compiler the entire package (no C etc files), tell it that,
	// so that it can give good error messages about forward declarations.
	// Exceptions: a few standard packages have forward declarations for
	// pieces supplied behind-the-scenes by package runtime.
	extFiles := len(p.CgoFiles) + len(p.CFiles) + len(p.CXXFiles) + len(p.MFiles) + len(p.FFiles) + len(p.SFiles) + len(p.SysoFiles) + len(p.SwigFiles) + len(p.SwigCXXFiles)
	if p.Standard {
		switch p.ImportPath {
		case "bytes", "internal/poll", "net", "os":
			fallthrough
		case "runtime/metrics", "runtime/pprof", "runtime/trace":
			fallthrough
		case "sync", "syscall", "time":
			extFiles++
		}
	}
	if extFiles == 0 {
		defaultGcFlags = append(defaultGcFlags, "-complete")
	}
	if cfg.BuildContext.InstallSuffix != "" {
		defaultGcFlags = append(defaultGcFlags, "-installsuffix", cfg.BuildContext.InstallSuffix)
	}
	if a.buildID != "" {
		defaultGcFlags = append(defaultGcFlags, "-buildid", a.buildID)
	}
	if p.Internal.OmitDebug || cfg.Goos == "plan9" || cfg.Goarch == "wasm" || cfg.Goarch == "wasm32" {
		defaultGcFlags = append(defaultGcFlags, "-dwarf=false")
	}
	if strings.HasPrefix(ToolchainVersion, "go1") && !strings.Contains(os.Args[0], "go_bootstrap") {
		defaultGcFlags = append(defaultGcFlags, "-goversion", ToolchainVersion)
	}
	if coverCfg != "" {
		defaultGcFlags = append(defaultGcFlags, "-coveragecfg="+coverCfg)
	}
	if pgoProfile != "" {
		defaultGcFlags = append(defaultGcFlags, "-pgoprofile="+pgoProfile)
	}
	if symabis != "" {
		defaultGcFlags = append(defaultGcFlags, "-symabis", symabis)
	}

	gcflags := str.StringList(forcedGcflags, p.Internal.Gcflags)
	if p.Internal.FuzzInstrument {
		gcflags = append(gcflags, fuzzInstrumentFlags()...)
	}
	if importcfg != nil {
		if err := sh.writeFile(objdir+"importcfg", importcfg); err != nil {
			return "", nil, nil, err
		}
	}
	if embedcfg != nil {
		if err := sh.writeFile(objdir+"embedcfg", embedcfg); err != nil {
			return "", nil, nil, err
		}
	}
	var ep *exportPipe
	if earlyExport {
		var perr error
		ep, perr = newExportPipe(objdir)
		if perr != nil {
			// Fall back to waiting for the full compile if creating
			// the named pipe fails (for example, on a filesystem
			// that does not support FIFOs).
			earlyExport = false
		}
	}

	// Add -c=N to use concurrent backend compilation, if possible.
	c, release := compilerConcurrency()
	if c > 1 {
		defaultGcFlags = append(defaultGcFlags, fmt.Sprintf("-c=%d", c))
	}

	args := []any{cfg.BuildToolexec, base.Tool("compile"), "-o", export, "-linkobj", ofile, "-trimpath", a.trimpath(), defaultGcFlags, gcflags}
	if p.Internal.LocalPrefix == "" {
		args = append(args, "-nolocalimports")
	} else {
		args = append(args, "-D", p.Internal.LocalPrefix)
	}
	if importcfg != nil {
		args = append(args, "-importcfg", objdir+"importcfg")
	}
	if embedcfg != nil {
		args = append(args, "-embedcfg", objdir+"embedcfg")
	}
	if asmhdr {
		args = append(args, "-asmhdr", objdir+"go_asm.h")
	}
	if earlyExport {
		args = append(args, "-exportpipe="+ep.name())
	}

	for _, f := range gofiles {
		f := mkAbs(p.Dir, f)

		// Handle overlays. Convert path names using fsys.Actual
		// so these paths can be handed directly to tools.
		// Deleted files won't show up in when scanning directories earlier,
		// so Actual will never return "" (meaning a deleted file) here.
		// TODO(#39958): Handle cases where the package directory
		// doesn't exist on disk (this can happen when all the package's
		// files are in an overlay): the code expects the package directory
		// to exist and runs some tools in that directory.
		// TODO(#39958): Process the overlays when the
		// gofiles, cgofiles, cfiles, sfiles, and cxxfiles variables are
		// created in (*Builder).build. Doing that requires rewriting the
		// code that uses those values to expect absolute paths.
		args = append(args, fsys.Actual(f))
	}
	if !earlyExport {
		defer release()
		output, err = sh.runOut(base.Cwd(), cfgChangedEnv, args...)
		return ofile, output, nil, err
	}
	done := func() {
		ep.close()
		release()
	}
	sc, err := sh.startOut(base.Cwd(), cfgChangedEnv, done, args...)
	if err != nil || sc == nil {
		done()
		return ofile, nil, nil, err
	}
	if err := ep.wait(); err != nil {
		output, werr := sc.wait()
		if werr != nil || errors.Is(err, io.EOF) {
			return ofile, output, nil, werr
		}
		return ofile, output, nil, err
	}
	return ofile, nil, sc, nil
}

// compilerConcurrency returns the compiler concurrency level for a package compilation.
// The returned function must be called after the compile finishes.
func compilerConcurrency() (int, func()) {
	// Decide how many concurrent backend compilations to allow.
	//
	// If we allow too many, in theory we might end up with p concurrent processes,
	// each with c concurrent backend compiles, all fighting over the same resources.
	// However, in practice, that seems not to happen too much.
	// Most build graphs are surprisingly serial, so p==1 for much of the build.
	// Furthermore, concurrent backend compilation is only enabled for a part
	// of the overall compiler execution, so c==1 for much of the build.
	// So don't worry too much about that interaction for now.
	//
	// But to keep things reasonable, we maintain a cap on the total number of
	// concurrent backend compiles. (If we gave each compile action the full GOMAXPROCS, we could
	// potentially have GOMAXPROCS^2 running compile goroutines) In the past, we'd limit
	// the number of concurrent backend compiles per process to 4, which would result in a worst-case number
	// of backend compiles of 4*cfg.BuildP. Because some compile processes benefit from having
	// a larger number of compiles, especially when the compile action is the only
	// action running, we'll allow the max value to be larger, but ensure that the
	// total number of backend compiles never exceeds that previous worst-case number.
	// This is implemented using a pool of tokens that are given out. We'll set aside enough
	// tokens to make sure we don't run out, and then give half of the remaining tokens (up to
	// GOMAXPROCS) to each compile action that requests it.
	//
	// As a user, to limit parallelism, set GOMAXPROCS below numCPU; this may be useful
	// on a low-memory builder, or if a deterministic build order is required.
	if cfg.BuildP == 1 {
		// No process parallelism, do not cap compiler parallelism.
		return maxCompilerConcurrency, func() {}
	}

	// Cap compiler parallelism using the pool.
	tokensMu.Lock()
	defer tokensMu.Unlock()
	concurrentProcesses++
	// Set aside tokens so that we don't run out if we were running cfg.BuildP concurrent compiles.
	// We'll set aside one token for each of the action goroutines that aren't currently running a compile.
	setAside := (cfg.BuildP - concurrentProcesses) * minTokens
	availableTokens := tokens - setAside
	// Grab half the remaining tokens: but with a floor of at least minTokens token, and
	// a ceiling of the max backend concurrency.
	c := max(min(availableTokens/2, maxCompilerConcurrency), minTokens)
	tokens -= c
	// Successfully grabbed the tokens.
	return c, func() {
		tokensMu.Lock()
		defer tokensMu.Unlock()
		concurrentProcesses--
		tokens += c
	}
}

var maxCompilerConcurrency = runtime.GOMAXPROCS(0) // max value we will use for -c

var (
	tokensMu            sync.Mutex
	totalTokens         int // total number of tokens: this is used for checking that we get them all back in the end
	tokens              int // number of available tokens
	concurrentProcesses int // number of currently running compiles
	minTokens           int // minimum number of tokens to give out
)

// initCompilerConcurrencyPool sets the number of tokens in the pool. It needs
// to be run after init, so that it can use the value of cfg.BuildP.
func initCompilerConcurrencyPool() {
	// Size the pool to allow 2*maxCompilerConcurrency extra tokens to
	// be distributed amongst the compile actions in addition to the minimum
	// of min(4,GOMAXPROCS) tokens for each of the potentially cfg.BuildP
	// concurrently running compile actions.
	minTokens = min(4, maxCompilerConcurrency)
	tokens = 2*maxCompilerConcurrency + minTokens*cfg.BuildP
	totalTokens = tokens
}

// trimpath returns the -trimpath argument to use
// when compiling the action.
func (a *Action) trimpath() string {
	// Keep in sync with Builder.ccompile
	// The trimmed paths are a little different, but we need to trim in the
	// same situations.

	// Strip the object directories of this action and any cover or cgo actions
	// that generate source files compiled or assembled here.
	objdir := strings.TrimSuffix(a.Objdir, string(filepath.Separator))
	objdirs := []string{objdir}
	deps := a.Deps
	if a.Mode == "build" && len(a.Deps) > 0 {
		deps = a.Deps[0].Deps
	}
	for _, dep := range deps {
		switch dep.Mode {
		case "cover", "cgo run", "collect cgo":
			if dep.Objdir != "" && dep.Objdir != a.Objdir {
				d := strings.TrimSuffix(dep.Objdir, string(filepath.Separator))
				if !slices.Contains(objdirs, d) {
					objdirs = append(objdirs, d)
				}
			}
		}
	}
	rewrite := ""

	rewriteDir := a.Package.Dir
	if trimpathInvariant(a.Package) {
		// The compiler does this by itself, except for overlaid files.
		rewriteDir = filepath.Join("$GOROOT", "src", a.Package.Internal.OrigImportPath)
	} else if cfg.BuildTrimpath {
		importPath := a.Package.Internal.OrigImportPath
		if m := a.Package.Module; m != nil && m.Version != "" {
			rewriteDir = m.Path + "@" + m.Version + strings.TrimPrefix(importPath, m.Path)
		} else {
			rewriteDir = importPath
		}
		rewrite += a.Package.Dir + "=>" + rewriteDir + ";"
	}

	// Add rewrites for overlays. The 'from' and 'to' paths in overlays don't need to have
	// same basename, so go from the overlay contents file path (passed to the compiler)
	// to the path the disk path would be rewritten to.

	cgoFiles := make(map[string]bool)
	for _, f := range a.Package.CgoFiles {
		cgoFiles[f] = true
	}

	// TODO(matloob): Higher up in the stack, when the logic for deciding when to make copies
	// of c/c++/m/f/hfiles is consolidated, use the same logic that Build uses to determine
	// whether to create the copies in objdir to decide whether to rewrite objdir to the
	// package directory here.
	var overlayNonGoRewrites string // rewrites for non-go files
	hasCgoOverlay := false
	if fsys.OverlayFile != "" {
		for _, filename := range a.Package.AllFiles() {
			path := filename
			if !filepath.IsAbs(path) {
				path = filepath.Join(a.Package.Dir, path)
			}
			base := filepath.Base(path)
			isGo := strings.HasSuffix(filename, ".go") || strings.HasSuffix(filename, ".s")
			isCgo := cgoFiles[filename] || !isGo
			if fsys.Replaced(path) {
				if isCgo {
					hasCgoOverlay = true
				} else {
					rewrite += fsys.Actual(path) + "=>" + filepath.Join(rewriteDir, base) + ";"
				}
			} else if isCgo {
				// Generate rewrites for non-Go files copied to files in objdir.
				if filepath.Dir(path) == a.Package.Dir {
					// This is a file copied to objdir.
					for _, d := range objdirs {
						overlayNonGoRewrites += filepath.Join(d, base) + "=>" + filepath.Join(rewriteDir, base) + ";"
					}
				}
			} else {
				// Non-overlay Go files are covered by the a.Package.Dir rewrite rule above.
			}
		}
	}
	if hasCgoOverlay {
		rewrite += overlayNonGoRewrites
	}
	for i, d := range objdirs {
		if i > 0 {
			rewrite += ";"
		}
		rewrite += d + "=>"
	}

	return rewrite
}

func asmArgs(a *Action, p *load.Package) []any {
	// Add -I pkg/GOOS_GOARCH so #include "textflag.h" works in .s files.
	inc := filepath.Join(cfg.GOROOT, "pkg", "include")
	pkgpath := pkgPath(a)
	args := []any{cfg.BuildToolexec, base.Tool("asm"), "-p", pkgpath, "-trimpath", a.trimpath(), "-I", a.Objdir, "-I", inc, "-D", "GOOS_" + cfg.Goos, "-D", "GOARCH_" + cfg.Goarch, forcedAsmflags, p.Internal.Asmflags}
	if p.ImportPath == "runtime" && cfg.Goarch == "386" {
		for _, arg := range forcedAsmflags {
			if arg == "-dynlink" {
				args = append(args, "-D=GOBUILDMODE_shared=1")
			}
		}
	}

	if p.Standard {
		args = append(args, "-std")
	}

	if cfg.Goarch == "386" {
		// Define GO386_value from cfg.GO386.
		args = append(args, "-D", "GO386_"+cfg.GO386)
	}

	if cfg.Goarch == "amd64" {
		// Define GOAMD64_value from cfg.GOAMD64.
		args = append(args, "-D", "GOAMD64_"+cfg.GOAMD64)
	}

	if cfg.Goarch == "mips" || cfg.Goarch == "mipsle" {
		// Define GOMIPS_value from cfg.GOMIPS.
		args = append(args, "-D", "GOMIPS_"+cfg.GOMIPS)
	}

	if cfg.Goarch == "mips64" || cfg.Goarch == "mips64le" {
		// Define GOMIPS64_value from cfg.GOMIPS64.
		args = append(args, "-D", "GOMIPS64_"+cfg.GOMIPS64)
	}

	if cfg.Goarch == "ppc64" || cfg.Goarch == "ppc64le" {
		// Define GOPPC64_power8..N from cfg.PPC64.
		// We treat each powerpc version as a superset of functionality.
		switch cfg.GOPPC64 {
		case "power10":
			args = append(args, "-D", "GOPPC64_power10")
			fallthrough
		case "power9":
			args = append(args, "-D", "GOPPC64_power9")
			fallthrough
		default: // This should always be power8.
			args = append(args, "-D", "GOPPC64_power8")
		}
	}

	if cfg.Goarch == "riscv64" {
		// Define GORISCV64_value from cfg.GORISCV64.
		args = append(args, "-D", "GORISCV64_"+cfg.GORISCV64)
	}

	if cfg.Goarch == "arm" {
		// Define GOARM_value from cfg.GOARM, which can be either a version
		// like "6", or a version and a FP mode, like "7,hardfloat".
		switch {
		case strings.Contains(cfg.GOARM, "7"):
			args = append(args, "-D", "GOARM_7")
			fallthrough
		case strings.Contains(cfg.GOARM, "6"):
			args = append(args, "-D", "GOARM_6")
			fallthrough
		default:
			args = append(args, "-D", "GOARM_5")
		}
	}

	if cfg.Goarch == "arm64" {
		g, err := buildcfg.ParseGoarm64(cfg.GOARM64)
		if err == nil && g.LSE {
			args = append(args, "-D", "GOARM64_LSE")
		}
	}

	if cfg.Goarch == "wasm" {
		// Define GOWASM_stackswitch from cfg.GOWASM, parsed with
		// buildcfg.ParseGowasm so it agrees with buildcfg.GOWASM.StackSwitch
		// in the rest of the toolchain (the legacy satconv and signext
		// features are always enabled and get no macro). Any parse error is
		// reported by buildcfg.Check / BuildInit; gating on err == nil here
		// keeps this in sync with buildcfg.GogoarchTags.
		f, err := buildcfg.ParseGowasm(cfg.GOWASM)
		if err == nil && f.StackSwitch {
			args = append(args, "-D", "GOWASM_stackswitch")
		}
	}

	return args
}

func (gcToolchain) asm(b *Builder, a *Action, sfiles []string) ([]string, error) {
	p := a.Package
	args := asmArgs(a, p)

	var ofiles []string
	for _, sfile := range sfiles {
		ofile := a.Objdir + strings.TrimSuffix(filepath.Base(sfile), ".s") + ".o"
		ofiles = append(ofiles, ofile)
		args1 := append(args, "-o", ofile, fsys.Actual(mkAbs(p.Dir, sfile)))
		if err := b.Shell(a).run(p.Dir, p.ImportPath, cfgChangedEnv, args1...); err != nil {
			return nil, err
		}
	}
	return ofiles, nil
}

func (gcToolchain) symabis(b *Builder, a *Action, sfiles []string) (string, error) {
	sh := b.Shell(a)

	mkSymabis := func(p *load.Package, sfiles []string, path string) error {
		args := asmArgs(a, p)
		args = append(args, "-gensymabis", "-o", path)
		for _, sfile := range sfiles {
			if p.ImportPath == "runtime/cgo" && strings.HasPrefix(sfile, "gcc_") {
				continue
			}
			args = append(args, fsys.Actual(mkAbs(p.Dir, sfile)))
		}

		// Supply an empty go_asm.h as if the compiler had been run.
		// -gensymabis parsing is lax enough that we don't need the
		// actual definitions that would appear in go_asm.h.
		if err := sh.writeFile(a.Objdir+"go_asm.h", nil); err != nil {
			return err
		}

		return sh.run(p.Dir, p.ImportPath, cfgChangedEnv, args...)
	}

	var symabis string // Only set if we actually create the file
	p := a.Package
	if len(sfiles) != 0 {
		symabis = a.Objdir + "symabis"
		if err := mkSymabis(p, sfiles, symabis); err != nil {
			return "", err
		}
	}

	return symabis, nil
}

func (gcToolchain) pack(b *Builder, a *Action, afile string, ofiles []string) error {
	absOfiles := make([]string, 0, len(ofiles))
	for _, f := range ofiles {
		absOfiles = append(absOfiles, mkAbs(a.Objdir, f))
	}
	absAfile := mkAbs(a.Objdir, afile)

	// The archive file should have been created by the compiler.
	// Since it used to not work that way, verify.
	if !cfg.BuildN {
		if _, err := os.Stat(absAfile); err != nil {
			base.Fatalf("os.Stat of archive file failed: %v", err)
		}
	}

	p := a.Package
	sh := b.Shell(a)
	if cfg.BuildN || cfg.BuildX {
		cmdline := str.StringList("go", "tool", "pack", "r", absAfile, absOfiles)
		sh.ShowCmd(p.Dir, "%s # internal", joinUnambiguously(cmdline))
	}
	if cfg.BuildN {
		return nil
	}
	if err := packInternal(absAfile, absOfiles); err != nil {
		return sh.reportCmd("", "", nil, err)
	}
	return nil
}

func packInternal(afile string, ofiles []string) error {
	dst, err := os.OpenFile(afile, os.O_WRONLY|os.O_APPEND, 0)
	if err != nil {
		return err
	}
	defer dst.Close() // only for error returns or panics
	w := bufio.NewWriter(dst)

	for _, ofile := range ofiles {
		src, err := os.Open(ofile)
		if err != nil {
			return err
		}
		fi, err := src.Stat()
		if err != nil {
			src.Close()
			return err
		}
		if filepath.Base(ofile) == "_go_.o" {
			header := []byte("!<arch>\n")
			b := make([]byte, len(header))
			// If this is an archive, copy the inner entries over.
			if _, err := io.ReadFull(src, b[:]); err == nil && bytes.Equal(header, b) {
				_, err := io.Copy(w, src)
				src.Close()
				if err != nil {
					return fmt.Errorf("copying %s to %s: %v", ofile, afile, err)
				}
				continue
			}
			// Otherwise, seek back to the beginning and continue to add
			// the full file to the archive.
			src.Seek(0, 0)
		}
		// Note: Not using %-16.16s format because we care
		// about bytes, not runes.
		name := fi.Name()
		if len(name) > 16 {
			if strings.HasSuffix(name, ".syso") {
				name = name[:16-len(".syso")] + ".syso"
			} else {
				name = name[:16]
			}
		} else {
			name += strings.Repeat(" ", 16-len(name))
		}
		size := fi.Size()
		fmt.Fprintf(w, "%s%-12d%-6d%-6d%-8o%-10d`\n",
			name, 0, 0, 0, 0644, size)
		n, err := io.Copy(w, src)
		src.Close()
		if err == nil && n < size {
			err = io.ErrUnexpectedEOF
		} else if err == nil && n > size {
			err = fmt.Errorf("file larger than size reported by stat")
		}
		if err != nil {
			return fmt.Errorf("copying %s to %s: %v", ofile, afile, err)
		}
		if size&1 != 0 {
			w.WriteByte(0)
		}
	}

	if err := w.Flush(); err != nil {
		return err
	}
	return dst.Close()
}

// setextld sets the appropriate linker flags for the specified compiler.
func setextld(ldflags []string, compiler []string) ([]string, error) {
	for _, f := range ldflags {
		if f == "-extld" || strings.HasPrefix(f, "-extld=") {
			// don't override -extld if supplied
			return ldflags, nil
		}
	}
	joined, err := quoted.Join(compiler)
	if err != nil {
		return nil, err
	}
	return append(ldflags, "-extld="+joined), nil
}

// addStaticLdflags returns ldflags with the flags added that make the
// linker build a statically linked executable for the link action root.
// They follow the flags that the user gave, and so take precedence.
// It may change the elements of ldflags.
func addStaticLdflags(ldflags []string, root *Action) []string {
	usesCgo := false
	for _, a := range root.Deps {
		if a.Package != nil && a.Package.ImportPath == "runtime/cgo" {
			usesCgo = true
			break
		}
	}
	if !usesCgo {
		// The Go linker builds a statically linked executable by itself
		// when nothing in the program needs dynamic linking, which is
		// the case for a program that does not use cgo on the systems
		// that support -static. Do not let GO_EXTLINK_ENABLED hand
		// the link to the external linker, which would link dynamically.
		ldflags = append(ldflags, "-linkmode=internal")
		switch cfg.Goos {
		case "js", "plan9", "wasip1":
			// There is no dynamic linking to rule out.
		default:
			// Report an error rather than build a dynamically linked
			// executable, should the program turn out to need one.
			ldflags = append(ldflags, "-d")
		}
		return ldflags
	}

	// A program that uses cgo depends on the C library, and only
	// the external linker knows how to link that statically.
	ldflags = addStaticExtldflag(ldflags)
	return append(ldflags, "-linkmode=external")
}

// addStaticExtldflag returns ldflags changed to have the linker pass
// -static to the external linker. If ldflags includes -extldflags, -static
// is added to the last instance, which is the one that the linker uses,
// so as to keep the flags that the user asked for.
// It may change the elements of ldflags.
func addStaticExtldflag(ldflags []string) []string {
	const static = "-static"
	for i := len(ldflags) - 1; i >= 0; i-- {
		name, value, hasValue := strings.Cut(ldflags[i], "=")
		if name != "-extldflags" && name != "--extldflags" {
			continue
		}
		valueIndex := i
		if !hasValue {
			// The value is the next argument.
			if i+1 == len(ldflags) {
				// There is none. Leave it to the linker to report.
				return ldflags
			}
			valueIndex = i + 1
			value = ldflags[valueIndex]
		}
		if flags, err := quoted.Split(value); err != nil || slices.Contains(flags, static) {
			return ldflags
		}
		value = strings.TrimSpace(value + " " + static)
		if hasValue {
			value = name + "=" + value
		}
		ldflags[valueIndex] = value
		return ldflags
	}
	return append(ldflags, "-extldflags="+static)
}

// pluginPath computes the package path for a plugin main package.
//
// This is typically the import path of the main package p, unless the
// plugin is being built directly from source files. In that case we
// combine the package build ID with the contents of the main package
// source files. This allows us to identify two different plugins
// built from two source files with the same name.
func pluginPath(a *Action) string {
	p := a.Package
	if p.ImportPath != "command-line-arguments" {
		return p.ImportPath
	}
	h := sha1.New()
	buildID := a.buildID
	if a.Mode == "link" {
		// For linking, use the main package's build ID instead of
		// the binary's build ID, so it is the same hash used in
		// compiling and linking.
		// When compiling, we use actionID/actionID/actionID, instead of
		// actionID/contentID(export)/contentID(object), as a temporary build ID to compute
		// the hash. Do the same here. (See buildid.go:useCache)
		// The build ID matters because it affects the overall hash
		// in the plugin's pseudo-import path returned below.
		// We need to use the same import path when compiling and linking.
		id := strings.Split(buildID, buildIDSeparator)
		buildID = id[1] + buildIDSeparator + id[1] + buildIDSeparator + id[1]
	}
	fmt.Fprintf(h, "build ID: %s\n", buildID)
	for _, file := range str.StringList(p.GoFiles, p.CgoFiles, p.SFiles) {
		data, err := os.ReadFile(filepath.Join(p.Dir, file))
		if err != nil {
			base.Fatalf("go: %s", err)
		}
		h.Write(data)
	}
	return fmt.Sprintf("plugin/unnamed-%x", h.Sum(nil))
}

func (gcToolchain) ld(b *Builder, root *Action, targetPath, importcfg, mainpkg string) error {
	cxx := len(root.Package.CXXFiles) > 0 || len(root.Package.SwigCXXFiles) > 0
	for _, a := range root.Deps {
		if a.Package != nil && (len(a.Package.CXXFiles) > 0 || len(a.Package.SwigCXXFiles) > 0) {
			cxx = true
		}
	}
	var ldflags []string
	if cfg.BuildContext.InstallSuffix != "" {
		ldflags = append(ldflags, "-installsuffix", cfg.BuildContext.InstallSuffix)
	}
	if root.Package.Internal.OmitDebug {
		ldflags = append(ldflags, "-s", "-w")
	}
	if cfg.BuildBuildmode == "plugin" {
		ldflags = append(ldflags, "-pluginpath", pluginPath(root))
	}
	if fips140.Enabled() {
		ldflags = append(ldflags, "-fipso", filepath.Join(root.Objdir, "fips.o"))
	}

	// Store BuildID inside toolchain binaries as a unique identifier of the
	// tool being run, for use by content-based staleness determination.
	if root.Package.Goroot && strings.HasPrefix(root.Package.ImportPath, "cmd/") {
		// External linking will include our build id in the external
		// linker's build id, which will cause our build id to not
		// match the next time the tool is built.
		// Rely on the external build id instead.
		if !platform.MustLinkExternal(cfg.Goos, cfg.Goarch, false) {
			ldflags = append(ldflags, "-X=cmd/internal/objabi.buildID="+root.buildID)
		}
	}

	// Store default GODEBUG in binaries.
	if root.Package.DefaultGODEBUG != "" {
		ldflags = append(ldflags, "-X=runtime.godebugDefault="+root.Package.DefaultGODEBUG)
	}

	// If the user has not specified the -extld option, then specify the
	// appropriate linker. In case of C++ code, use the compiler named
	// by the CXX environment variable or defaultCXX if CXX is not set.
	// Else, use the CC environment variable and defaultCC as fallback.
	var compiler []string
	if cxx {
		compiler = envList("CXX", cfg.DefaultCXX(cfg.Goos, cfg.Goarch))
	} else {
		compiler = envList("CC", cfg.DefaultCC(cfg.Goos, cfg.Goarch))
	}
	ldflags = append(ldflags, "-buildmode="+ldBuildmode)
	if root.buildID != "" {
		ldflags = append(ldflags, "-buildid="+root.buildID)
	}
	ldflags = append(ldflags, forcedLdflags...)
	ldflags = append(ldflags, root.Package.Internal.Ldflags...)
	if cfg.BuildStatic {
		ldflags = addStaticLdflags(ldflags, root)
	}
	if err := checkBindingExternalLinker(root, ldBuildmode, cxx, compiler, ldflags); err != nil {
		return err
	}
	ldflags, err := setextld(ldflags, compiler)
	if err != nil {
		return err
	}

	// On OS X when using external linking to build a shared library,
	// the argument passed here to -o ends up recorded in the final
	// shared library in the LC_ID_DYLIB load command.
	// To avoid putting the temporary output directory name there
	// (and making the resulting shared library useless),
	// run the link in the output directory so that -o can name
	// just the final path element.
	// On Windows, DLL file name is recorded in PE file
	// export section, so do like on OS X.
	// On Linux, for a shared object, at least with the Gold linker,
	// the output file path is recorded in the .gnu.version_d section.
	dir := "."
	if cfg.BuildBuildmode == "c-shared" || cfg.BuildBuildmode == "plugin" {
		dir, targetPath = filepath.Split(targetPath)
	}

	return b.Shell(root).run(dir, root.Package.ImportPath, linkEnv(), cfg.BuildToolexec, base.Tool("link"), "-o", targetPath, "-importcfg", importcfg, ldflags, mainpkg)
}

// linkEnv returns the environment for the linker.
func linkEnv() []string {
	env := append(slices.Clip(cfgChangedEnv), "GOROOT="+linkGOROOT())
	if cfg.RestrictedBuild() {
		env = append(env, "GORESTRICTEDBUILD=1")
	} else {
		env = append(env, "GORESTRICTEDBUILD=0")
	}
	return env
}

// linkGOROOT returns the GOROOT that the linker expands "$GOROOT" to.
// It is empty with -trimpath, to trim those paths instead.
func linkGOROOT() string {
	if cfg.BuildTrimpath {
		return ""
	}
	return cfg.GOROOT
}

// checkBindingExternalLinker reports an error if a program built with
// CGO_ENABLED=bindings must be linked externally on the target platform
// but no C toolchain for the target is available. Without this check,
// cross-compiling for such a target would silently invoke the host's C
// compiler as the external linker (for example, when building for
// android/amd64 on linux/amd64 with CC unset).
func checkBindingExternalLinker(root *Action, ldBuildmode string, cxx bool, compiler, ldflags []string) error {
	if cfg.BuildContext.CgoEnabled != build.CgoBindings || cfg.BuildN {
		return nil
	}
	if !bindingNeedsExternalLink(ldBuildmode) {
		return nil
	}
	// The link action depends on all packages in the program.
	if !slices.ContainsFunc(root.Deps, func(a *Action) bool { return a.Package != nil && a.Package.ImportPath == "runtime/cgo" }) {
		return nil
	}
	if cfg.RestrictedBuild() {
		return fmt.Errorf("cgo bindings on %s/%s require external linking, which is not allowed when GORESTRICTEDBUILD=1", cfg.Goos, cfg.Goarch)
	}
	if slices.ContainsFunc(ldflags, func(f string) bool {
		return f == "-extld" || f == "--extld" || strings.HasPrefix(f, "-extld=") || strings.HasPrefix(f, "--extld=")
	}) {
		return nil
	}
	envName, defaultCC := "CC", cfg.DefaultCC
	if cxx {
		envName, defaultCC = "CXX", cfg.DefaultCXX
	}
	// cmd/go sets CC and CXX in its own environment (see cfg.CmdEnv),
	// so check whether the user changed them rather than whether they
	// are set. Also treat the built-in generic defaults ("gcc", "clang",
	// "g++", "clang++") as unset for a cross-compile, since DefaultCC
	// returns "clang" on darwin/ios/freebsd/openbsd and "gcc" elsewhere
	// even when no target-specific cross-compiler was configured.
	ccChanged := slices.ContainsFunc(cfg.CmdEnv, func(e cfg.EnvVar) bool { return e.Name == envName && e.Changed })
	def := defaultCC(cfg.Goos, cfg.Goarch)
	crossWithoutCC := (cfg.Goos != runtime.GOOS || cfg.Goarch != runtime.GOARCH) && !ccChanged &&
		(def == defaultCC(runtime.GOOS, runtime.GOARCH) || def == "gcc" || def == "clang" || def == "g++" || def == "clang++")
	missingCC := len(compiler) == 0
	if !missingCC {
		_, err := pathcache.LookPath(compiler[0])
		missingCC = err != nil
	}
	if !crossWithoutCC && !missingCC {
		return nil
	}
	return fmt.Errorf("cgo bindings on %s/%s require an external linker (C toolchain); set %s or use CGO_ENABLED=0 (or pass -ldflags=-extld=<linker>)", cfg.Goos, cfg.Goarch, envName)
}

// bindingNeedsExternalLink reports whether cmd/link must use the external
// linker for a program using cgo bindings built with the given link
// buildmode. It mirrors mustLinkExternal in cmd/link/internal/ld.
func bindingNeedsExternalLink(ldBuildmode string) bool {
	// Programs using cgo bindings have no C host objects.
	if platform.MustLinkExternalWithoutHostObj(cfg.Goos, cfg.Goarch) {
		return true
	}
	switch ldBuildmode {
	case "c-shared", "plugin", "shared":
		// c-archive is not listed: the external linker for a c-archive
		// is the host archiver, not the C compiler.
		return cfg.Goarch != "wasm" && cfg.Goarch != "wasm32"
	case "pie":
		return !platform.InternalLinkPIESupported(cfg.Goos, cfg.Goarch)
	}
	return false
}

func (gcToolchain) ldShared(b *Builder, root *Action, toplevelactions []*Action, targetPath, importcfg string, allactions []*Action) error {
	ldflags := []string{"-installsuffix", cfg.BuildContext.InstallSuffix}
	ldflags = append(ldflags, "-buildmode=shared")
	ldflags = append(ldflags, forcedLdflags...)
	ldflags = append(ldflags, root.Package.Internal.Ldflags...)
	cxx := false
	for _, a := range allactions {
		if a.Package != nil && (len(a.Package.CXXFiles) > 0 || len(a.Package.SwigCXXFiles) > 0) {
			cxx = true
		}
	}
	// If the user has not specified the -extld option, then specify the
	// appropriate linker. In case of C++ code, use the compiler named
	// by the CXX environment variable or defaultCXX if CXX is not set.
	// Else, use the CC environment variable and defaultCC as fallback.
	var compiler []string
	if cxx {
		compiler = envList("CXX", cfg.DefaultCXX(cfg.Goos, cfg.Goarch))
	} else {
		compiler = envList("CC", cfg.DefaultCC(cfg.Goos, cfg.Goarch))
	}
	ldflags, err := setextld(ldflags, compiler)
	if err != nil {
		return err
	}
	for _, d := range toplevelactions {
		if !strings.HasSuffix(d.Target, ".a") { // omit unsafe etc and actions for other shared libraries
			continue
		}
		ldflags = append(ldflags, d.Package.ImportPath+"="+d.Target)
	}

	// On OS X when using external linking to build a shared library,
	// the argument passed here to -o ends up recorded in the final
	// shared library in the LC_ID_DYLIB load command.
	// To avoid putting the temporary output directory name there
	// (and making the resulting shared library useless),
	// run the link in the output directory so that -o can name
	// just the final path element.
	// On Windows, DLL file name is recorded in PE file
	// export section, so do like on OS X.
	// On Linux, for a shared object, at least with the Gold linker,
	// the output file path is recorded in the .gnu.version_d section.
	dir, targetPath := filepath.Split(targetPath)

	return b.Shell(root).run(dir, targetPath, linkEnv(), cfg.BuildToolexec, base.Tool("link"), "-o", targetPath, "-importcfg", importcfg, ldflags)
}

func (gcToolchain) cc(b *Builder, a *Action, ofile, cfile string) error {
	return fmt.Errorf("%s: C source files not supported without cgo", mkAbs(a.Package.Dir, cfile))
}
