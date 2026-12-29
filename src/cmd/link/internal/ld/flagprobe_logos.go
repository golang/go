// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ld

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"cmd/internal/quoted"
	"cmd/internal/sys"
)

var (
	logosProbeSeq       atomic.Uint64
	logosDriverProgMemo sync.Map
)

const (
	logosProbeCacheVersion      = "logos-linkprobe-v4"
	logosProbeMtimeRefreshEvery = time.Hour
)

type logosProbeCacheEntry struct {
	Supported  bool                `json:"supported"`
	LinkerPath string              `json:"linker_path"`
	RealPath   string              `json:"real_path"`
	Size       int64               `json:"size"`
	ModNano    int64               `json:"mod_nano"`
	SearchDirs []string            `json:"search_dirs,omitempty"`
	Searches   []logosLinkerSearch `json:"searches,omitempty"`
}

type logosLinkerSearch struct {
	Name   string `json:"name"`
	Winner string `json:"winner"`
}

func logosProbeCacheDir() string {
	if d := os.Getenv("GOCACHE"); d != "" {
		if d == "off" {
			return ""
		}
		return filepath.Join(d, logosProbeCacheVersion)
	}
	if d, err := os.UserCacheDir(); err == nil && d != "" {
		return filepath.Join(d, "go-build", logosProbeCacheVersion)
	}
	return ""
}

func logosNormalizeProbeFlag(flag string) string {
	if *flagTmpdir != "" && strings.HasPrefix(flag, "@") {
		cleanTmp := filepath.Clean(*flagTmpdir)
		cleanPath := filepath.Clean(flag[1:])
		if cleanPath == filepath.Join(cleanTmp, "response") {
			return "@$TMPDIR/response"
		}
	}
	return flag
}

func logosHasShimComponent(p string) bool {
	if p == "" {
		return false
	}
	for _, seg := range strings.Split(filepath.ToSlash(filepath.Clean(p)), "/") {
		switch strings.TrimSuffix(strings.ToLower(seg), ".exe") {
		case "swiftly", "xcrun", "asdf", "mise", "rustup", "shims", "pyenv", "rbenv":
			return true
		}
	}
	return false
}

type logosLinkerRouting struct {
	routingArgs []string
	bDirs       []string
	ldPathSpec  string
	fuseSpec    string
}

func logosExtractLinkerRouting(rawFlags []string) logosLinkerRouting {
	var r logosLinkerRouting
	for i := 0; i < len(rawFlags); i++ {
		arg := rawFlags[i]
		switch {
		case arg == "-B" && i+1 < len(rawFlags):
			dir := rawFlags[i+1]
			r.bDirs = append(r.bDirs, dir)
			r.routingArgs = append(r.routingArgs, "-B", dir)
			i++
		case strings.HasPrefix(arg, "-B") && len(arg) > 2:
			dir := arg[2:]
			r.bDirs = append(r.bDirs, dir)
			r.routingArgs = append(r.routingArgs, arg)
		case arg == "--ld-path" && i+1 < len(rawFlags):
			r.ldPathSpec = rawFlags[i+1]
			r.fuseSpec = ""
			r.routingArgs = append(r.routingArgs, "--ld-path="+r.ldPathSpec)
			i++
		case strings.HasPrefix(arg, "--ld-path="):
			r.ldPathSpec = strings.TrimPrefix(arg, "--ld-path=")
			r.fuseSpec = ""
			r.routingArgs = append(r.routingArgs, arg)
		case strings.HasPrefix(arg, "-fuse-ld="):
			r.fuseSpec = strings.TrimPrefix(arg, "-fuse-ld=")
			r.ldPathSpec = ""
			r.routingArgs = append(r.routingArgs, arg)
		case (arg == "-arch" || arg == "-target" || arg == "--target" || arg == "--sysroot" || arg == "-isysroot" || arg == "--gcc-toolchain") && i+1 < len(rawFlags):
			r.routingArgs = append(r.routingArgs, arg, rawFlags[i+1])
			i++
		case strings.HasPrefix(arg, "-target=") || strings.HasPrefix(arg, "--target=") ||
			strings.HasPrefix(arg, "--sysroot=") || strings.HasPrefix(arg, "--gcc-toolchain=") ||
			arg == "-m32" || arg == "-m64":
			r.routingArgs = append(r.routingArgs, arg)
		}
	}
	return r
}

func logosResolveRegularExecutable(p string) (cleanPath, realPath string, size, modNano int64, ok bool) {
	if p == "" {
		return "", "", 0, 0, false
	}
	cleanPath = filepath.Clean(p)
	realPath = cleanPath
	if resolved, err := filepath.EvalSymlinks(cleanPath); err == nil {
		realPath = filepath.Clean(resolved)
	}
	st, err := os.Stat(realPath)
	if err != nil || !st.Mode().IsRegular() {
		return "", "", 0, 0, false
	}
	return cleanPath, realPath, st.Size(), st.ModTime().UnixNano(), true
}

func logosSearchLinkerInDirs(name string, extraDirs []string) (string, bool) {
	if name == "" {
		return "", false
	}
	checkDir := func(dir string) (string, bool) {
		if dir == "" {
			return "", false
		}
		cand := filepath.Join(dir, name)
		st, err := os.Stat(cand)
		if err == nil && st.Mode().IsRegular() && (runtime.GOOS == "windows" || st.Mode()&0o111 != 0) {
			return filepath.Clean(cand), true
		}
		if runtime.GOOS == "windows" && !strings.HasSuffix(strings.ToLower(name), ".exe") {
			candExe := cand + ".exe"
			if st, err := os.Stat(candExe); err == nil && st.Mode().IsRegular() {
				return filepath.Clean(candExe), true
			}
		}
		return "", false
	}
	for _, dir := range extraDirs {
		if found, ok := checkDir(dir); ok {
			return found, true
		}
	}
	for _, dir := range filepath.SplitList(os.Getenv("COMPILER_PATH")) {
		if found, ok := checkDir(dir); ok {
			return found, true
		}
	}
	if lp, err := exec.LookPath(name); err == nil {
		return filepath.Clean(lp), true
	}
	return "", false
}

func logosIsDirectLinkerBinary(prog string) bool {
	base := strings.ToLower(filepath.Base(prog))
	base = strings.TrimSuffix(base, ".exe")
	return base == "ld" || base == "lld" || base == "lld-link" || base == "wasm-ld" || base == "link" ||
		base == "mold" || base == "gold" || base == "wild" || base == "bfd" ||
		strings.HasPrefix(base, "ld.") || strings.HasPrefix(base, "ld-") || strings.HasPrefix(base, "ld64") ||
		strings.HasSuffix(base, "-ld") || strings.Contains(base, "-ld.")
}

// logosQueryDriverLinkCommand inspects the driver's dry-run link command
// (-### -x c trivial.c) to establish the exact linker executable selected by
// the driver (including Clang installations configured to default to ld.gold or
// ld.lld, and GCC collect2 invocations resolved via -Wl,-debug -Wl,--version).
func logosQueryDriverLinkCommand(driverArg, driverReal string, routing logosLinkerRouting, trivialPath string) (string, []string, bool) {
	args := make([]string, 0, len(routing.routingArgs)+4)
	args = append(args, routing.routingArgs...)
	args = append(args, "-###", "-x", "c", trivialPath)
	cmd := exec.Command(driverArg, args...)
	cmd.Env = append([]string{"LC_ALL=C"}, os.Environ()...)
	out, err := cmd.CombinedOutput()
	if err != nil {
		return "", nil, false
	}

	searchDirs := append([]string(nil), routing.bDirs...)
	var lastSubExe string
	for _, line := range strings.Split(string(out), "\n") {
		trimmed := strings.TrimRight(line, "\r")
		if rest, found := strings.CutPrefix(trimmed, "COMPILER_PATH="); found {
			for _, d := range filepath.SplitList(strings.TrimSpace(rest)) {
				if d != "" && !slices.Contains(searchDirs, d) {
					searchDirs = append(searchDirs, d)
				}
			}
			continue
		}
		if !strings.HasPrefix(trimmed, " ") || strings.HasPrefix(trimmed, " (in-process)") {
			continue
		}
		fields, qerr := quoted.Split(strings.TrimSpace(trimmed))
		if qerr != nil || len(fields) == 0 || fields[0] == "" {
			continue
		}
		// Reject toolchain-selection shims (e.g. swiftly or xcrun) where the
		// invoked -cc1 frontend binary differs from the resolved driver binary.
		if slices.Contains(fields[1:], "-cc1") {
			cc1Exe := fields[0]
			if !filepath.IsAbs(cc1Exe) && !strings.ContainsAny(cc1Exe, `/\`) {
				if lp, lerr := exec.LookPath(cc1Exe); lerr == nil {
					cc1Exe = lp
				}
			}
			_, cc1Real, _, _, ok := logosResolveRegularExecutable(cc1Exe)
			if !ok || cc1Real != driverReal {
				return "", nil, false
			}
		}
		lastSubExe = fields[0]
	}

	if lastSubExe == "" {
		return "", nil, false
	}

	if logosIsDirectLinkerBinary(lastSubExe) {
		return lastSubExe, searchDirs, true
	}

	subBase := strings.TrimSuffix(strings.ToLower(filepath.Base(lastSubExe)), ".exe")
	if subBase == "collect2" {
		cArgs := make([]string, 0, len(routing.routingArgs)+4)
		cArgs = append(cArgs, routing.routingArgs...)
		if *flagTmpdir != "" {
			cOutPath := filepath.Join(*flagTmpdir, "collect2-probe-"+strconv.FormatUint(logosProbeSeq.Add(1), 10)+".out")
			defer os.Remove(cOutPath)
			cArgs = append(cArgs, "-o", cOutPath)
		}
		cArgs = append(cArgs, "-Wl,-debug", "-Wl,--version")
		cCmd := exec.Command(driverArg, cArgs...)
		cCmd.Env = append([]string{"LC_ALL=C"}, os.Environ()...)
		cOut, _ := cCmd.CombinedOutput()
		for _, line := range strings.Split(string(cOut), "\n") {
			k, v, found := strings.Cut(line, "=")
			if found && strings.TrimSpace(k) == "ld_file_name" {
				ldFile := strings.TrimSpace(v)
				if ldFile == "" || ldFile == "not found" {
					return "", nil, false
				}
				return ldFile, searchDirs, true
			}
		}
	}

	return "", nil, false
}

func logosResolvePrintedLinker(printed, driverReal string, searchDirs []string) (logosProbeCacheEntry, bool) {
	name := filepath.Base(printed)
	winner, found := logosSearchLinkerInDirs(name, searchDirs)
	path := printed
	if !filepath.IsAbs(printed) && !strings.ContainsAny(printed, `/\`) {
		if !found {
			return logosProbeCacheEntry{}, false
		}
		path = winner
	}
	cleanP, realP, sz, mod, ok := logosResolveRegularExecutable(path)
	if !ok || realP == driverReal || logosHasShimComponent(cleanP) || logosHasShimComponent(realP) {
		return logosProbeCacheEntry{}, false
	}
	if found && winner != cleanP {
		return logosProbeCacheEntry{}, false
	}
	searches := []logosLinkerSearch{{Name: name, Winner: winner}}
	if name != "ld" {
		ld, _ := logosSearchLinkerInDirs("ld", searchDirs)
		searches = append(searches, logosLinkerSearch{Name: "ld", Winner: ld})
	}
	return logosProbeCacheEntry{
		LinkerPath: cleanP,
		RealPath:   realP,
		Size:       sz,
		ModNano:    mod,
		SearchDirs: searchDirs,
		Searches:   searches,
	}, true
}

func logosEstablishUnderlyingLinker(driverArg, driverReal string, driverSize, driverModNano int64, routing logosLinkerRouting, trivialPath string) (logosProbeCacheEntry, bool) {
	if logosHasShimComponent(driverArg) || logosHasShimComponent(driverReal) {
		return logosProbeCacheEntry{}, false
	}
	if routing.ldPathSpec != "" && (filepath.IsAbs(routing.ldPathSpec) || strings.ContainsAny(routing.ldPathSpec, `/\`)) {
		cleanP, realP, sz, mod, ok := logosResolveRegularExecutable(routing.ldPathSpec)
		if !ok || logosHasShimComponent(cleanP) || logosHasShimComponent(realP) {
			return logosProbeCacheEntry{}, false
		}
		return logosProbeCacheEntry{
			LinkerPath: cleanP,
			RealPath:   realP,
			Size:       sz,
			ModNano:    mod,
		}, true
	}
	if routing.fuseSpec != "" && (filepath.IsAbs(routing.fuseSpec) || strings.ContainsAny(routing.fuseSpec, `/\`)) {
		cleanP, realP, sz, mod, ok := logosResolveRegularExecutable(routing.fuseSpec)
		if !ok || logosHasShimComponent(cleanP) || logosHasShimComponent(realP) {
			return logosProbeCacheEntry{}, false
		}
		return logosProbeCacheEntry{
			LinkerPath: cleanP,
			RealPath:   realP,
			Size:       sz,
			ModNano:    mod,
		}, true
	}
	if routing.ldPathSpec == "" && routing.fuseSpec == "" && (logosIsDirectLinkerBinary(driverArg) || logosIsDirectLinkerBinary(driverReal)) {
		cleanP, realP, sz, mod, ok := logosResolveRegularExecutable(driverReal)
		if !ok {
			return logosProbeCacheEntry{}, false
		}
		return logosProbeCacheEntry{
			LinkerPath: cleanP,
			RealPath:   realP,
			Size:       sz,
			ModNano:    mod,
		}, true
	}

	driverInvoked, _, _, _, _ := logosResolveDriverIdentity(driverArg)
	memoKey := logosProbeCacheKey(driverArg, driverInvoked, driverReal, driverSize, driverModNano, []string{driverArg}, routing.routingArgs)
	if cached, ok := logosDriverProgMemo.Load(memoKey); ok {
		entry := cached.(logosProbeCacheEntry)
		if logosValidateProbeCacheEntry(entry) {
			return entry, true
		}
	}
	linkerSpec, searchDirs, ok := logosQueryDriverLinkCommand(driverArg, driverReal, routing, trivialPath)
	if !ok {
		return logosProbeCacheEntry{}, false
	}
	entry, ok := logosResolvePrintedLinker(linkerSpec, driverReal, searchDirs)
	if ok {
		logosDriverProgMemo.Store(memoKey, entry)
	}
	return entry, ok
}

func logosValidateProbeCacheEntry(entry logosProbeCacheEntry) bool {
	if entry.LinkerPath == "" || entry.RealPath == "" {
		return false
	}
	for _, search := range entry.Searches {
		winner, _ := logosSearchLinkerInDirs(search.Name, entry.SearchDirs)
		if winner != search.Winner {
			return false
		}
	}
	cleanP, realP, sz, mod, ok := logosResolveRegularExecutable(entry.LinkerPath)
	if !ok {
		return false
	}
	return cleanP == entry.LinkerPath && realP == entry.RealPath && sz == entry.Size && mod == entry.ModNano
}

func logosResolveDriverIdentity(linker string) (invoked, prog string, size, modNano int64, ok bool) {
	if logosHasShimComponent(linker) {
		return "", "", 0, 0, false
	}
	prog = linker
	if !filepath.IsAbs(prog) {
		lp, err := exec.LookPath(prog)
		if err != nil {
			return "", "", 0, 0, false
		}
		prog = lp
	}
	invoked = filepath.Clean(prog)
	if logosHasShimComponent(invoked) {
		return "", "", 0, 0, false
	}
	if resolved, err := filepath.EvalSymlinks(invoked); err == nil {
		prog = resolved
	}
	prog = filepath.Clean(prog)
	if logosHasShimComponent(prog) {
		return "", "", 0, 0, false
	}
	st, err := os.Stat(prog)
	if err != nil || !st.Mode().IsRegular() {
		return "", "", 0, 0, false
	}
	return invoked, prog, st.Size(), st.ModTime().UnixNano(), true
}

func logosProbeCacheKey(driverArg, driverInvoked, driverReal string, driverSize, driverModNano int64, probeFlags, routingArgs []string) string {
	h := sha256.New()
	tok := func(s string) {
		h.Write([]byte(s))
		h.Write([]byte{0})
	}
	tok(logosProbeCacheVersion)
	tok(driverArg)
	tok(driverInvoked)
	tok(driverReal)
	tok(strconv.FormatInt(driverSize, 10))
	tok(strconv.FormatInt(driverModNano, 10))
	for _, f := range probeFlags {
		tok(f)
	}
	tok("--routing--")
	for _, r := range routingArgs {
		tok(r)
	}
	for _, k := range []string{
		"PATH",
		"COMPILER_PATH",
		"LIBRARY_PATH",
		"GCC_EXEC_PREFIX",
		"SDKROOT",
		"DEVELOPER_DIR",
		"MACOSX_DEPLOYMENT_TARGET",
		"CCC_OVERRIDE_OPTIONS",
		"LOGOS_RELINK_CC",
	} {
		tok(k + "=" + os.Getenv(k))
	}
	return hex.EncodeToString(h.Sum(nil))
}

func logosWriteProbeCache(cacheDir, cacheKey string, entry logosProbeCacheEntry) {
	if cacheDir == "" || cacheKey == "" || entry.LinkerPath == "" || entry.RealPath == "" {
		return
	}
	raw, err := json.Marshal(entry)
	if err != nil {
		return
	}
	if err := os.MkdirAll(cacheDir, 0o777); err != nil {
		return
	}
	tmp, err := os.CreateTemp(cacheDir, "probe-*")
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
	if err := os.Rename(tmpName, filepath.Join(cacheDir, cacheKey)); err != nil {
		os.Remove(tmpName)
	}
}

func logosFlagRejectionTokens(flag string) []string {
	low := strings.ToLower(strings.TrimSpace(flag))
	if low == "" {
		return nil
	}
	var toks []string
	add := func(s string) {
		s = strings.TrimSpace(s)
		if len(s) >= 3 {
			toks = append(toks, s)
		}
	}
	add(low)
	inner := strings.TrimPrefix(low, "-wl,")
	add(inner)
	for _, part := range strings.FieldsFunc(inner, func(r rune) bool { return r == ',' || r == '=' }) {
		add(part)
		add(strings.TrimLeft(part, "-"))
	}
	return toks
}

func logosIsConfirmedFlagRejection(flag string, out []byte, state *os.ProcessState) bool {
	if state == nil || !state.Exited() {
		return false
	}
	msg := strings.ToLower(string(out))
	if strings.TrimSpace(msg) == "" {
		return false
	}
	for _, transient := range []string{
		"no space left",
		"disk quota",
		"read-only file system",
		"permission denied",
		"resource temporarily unavailable",
		"cannot allocate memory",
		"out of memory",
		"input/output error",
		"too many open files",
		"file table overflow",
		"text file busy",
		"interrupted system call",
		"broken pipe",
		"segmentation fault",
		"bus error",
		"internal compiler error",
		"cannot create temp",
		"cannot create temporary",
		"unable to make temporary",
		"cannot open output file",
		"error writing",
	} {
		if strings.Contains(msg, transient) {
			return false
		}
	}

	if strings.HasPrefix(flag, "@") {
		lowFlag := strings.ToLower(flag)
		if strings.Contains(msg, lowFlag) &&
			(strings.Contains(msg, "no such file") || strings.Contains(msg, "cannot find") || strings.Contains(msg, "cannot open")) {
			return true
		}
	}

	matchedPhrase := false
	for _, phrase := range []string{
		"unrecognized command-line option",
		"unrecognized command line option",
		"unrecognized option",
		"unrecognized argument",
		"unrecognized -",
		"unknown argument",
		"unknown option",
		"unknown warning option",
		"unknown command-line",
		"unknown -z ",
		"unknown target cpu",
		"unsupported option",
		"unsupported argument",
		"illegal option",
		"invalid option",
		"invalid argument",
		"invalid linker name in argument",
		"argument unused during compilation",
	} {
		if strings.Contains(msg, phrase) {
			matchedPhrase = true
			break
		}
	}
	if !matchedPhrase && strings.Contains(msg, "bad value ") &&
		(strings.Contains(msg, " switch") || strings.Contains(msg, "for '-m") || strings.Contains(msg, "for \"-m")) {
		matchedPhrase = true
	}
	if !matchedPhrase {
		return false
	}

	for _, tok := range logosFlagRejectionTokens(flag) {
		if strings.Contains(msg, tok) {
			return true
		}
	}
	if strings.ContainsAny(msg, "'\"`\u2018\u2019\u201c\u201d") {
		return false
	}
	return true
}

func logosEnsureTrivialC(trivialPath string) bool {
	if st, err := os.Stat(trivialPath); err == nil && st.Mode().IsRegular() && st.Size() > 0 {
		return true
	}
	if err := os.WriteFile(trivialPath, []byte("int main() { return 0; }"), 0o666); err != nil {
		Errorf("WriteFile trivial.c failed: %v", err)
		return false
	}
	return true
}

func logosLinkerFlagSupported(arch *sys.Arch, command []string, altLinker, flag string) bool {
	linker := command[0]
	archArgs := hostlinkArchArgs(arch)
	untrimmedExtra := append(append([]string(nil), ldflag...), flagExtldflags...)
	flags := slices.Concat(command[1:], archArgs)
	flags = append(flags, trimLinkerArgv(untrimmedExtra)...)
	if altLinker != "" {
		flags = append(flags, "-fuse-ld="+altLinker)
	}

	normFlag := logosNormalizeProbeFlag(flag)
	rawRoutingInput := make([]string, 0, len(archArgs)+len(untrimmedExtra)+2)
	rawRoutingInput = append(rawRoutingInput, archArgs...)
	rawRoutingInput = append(rawRoutingInput, untrimmedExtra...)
	if altLinker != "" {
		rawRoutingInput = append(rawRoutingInput, "-fuse-ld="+altLinker)
	}
	rawRoutingInput = append(rawRoutingInput, normFlag)
	routing := logosExtractLinkerRouting(rawRoutingInput)

	keyFlags := append(append([]string(nil), flags...), normFlag)
	cacheDir := logosProbeCacheDir()
	cacheKey := ""
	driverInvoked, driverReal, driverSize, driverMod, driverOK := logosResolveDriverIdentity(linker)
	// A wrapper may select another compiler using its own arguments.
	// The cache validates one driver and its linker, not that extra tool.
	if len(command) == 1 && cacheDir != "" && driverOK {
		cacheKey = logosProbeCacheKey(linker, driverInvoked, driverReal, driverSize, driverMod, keyFlags, routing.routingArgs)
		if cacheKey != "" {
			cachePath := filepath.Join(cacheDir, cacheKey)
			if info, err := os.Lstat(cachePath); err == nil && info.Mode().IsRegular() {
				if raw, err := os.ReadFile(cachePath); err == nil {
					var entry logosProbeCacheEntry
					if json.Unmarshal(raw, &entry) == nil && logosValidateProbeCacheEntry(entry) {
						if now := time.Now(); now.Sub(info.ModTime()) >= logosProbeMtimeRefreshEvery {
							_ = os.Chtimes(cachePath, now, now)
						}
						return entry.Supported
					}
					_ = os.Remove(cachePath)
				}
			}
		}
	}

	trivialPath := filepath.Join(*flagTmpdir, "trivial.c")
	if !logosEnsureTrivialC(trivialPath) {
		return false
	}

	seq := logosProbeSeq.Add(1)
	outPath := filepath.Join(*flagTmpdir, "probe-"+strconv.FormatUint(seq, 10)+".out")
	defer os.Remove(outPath)

	runFlags := append(flags, "-o", outPath, flag, trivialPath)
	cmd := exec.Command(linker, runFlags...)
	cmd.Env = append([]string{"LC_ALL=C"}, os.Environ()...)
	out, err := cmd.CombinedOutput()
	supported := err == nil && !bytes.Contains(out, []byte("unrecognized")) && !bytes.Contains(out, []byte("unknown"))
	if cacheDir != "" && cacheKey != "" && driverOK {
		if supported {
			if entry, ok := logosEstablishUnderlyingLinker(linker, driverReal, driverSize, driverMod, routing, trivialPath); ok {
				entry.Supported = true
				logosWriteProbeCache(cacheDir, cacheKey, entry)
			}
		} else if logosIsConfirmedFlagRejection(flag, out, cmd.ProcessState) {
			if entry, ok := logosEstablishUnderlyingLinker(linker, driverReal, driverSize, driverMod, routing, trivialPath); ok {
				entry.Supported = false
				logosWriteProbeCache(cacheDir, cacheKey, entry)
			}
		}
	}
	return supported
}
