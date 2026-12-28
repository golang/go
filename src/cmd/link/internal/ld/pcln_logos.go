// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ld

import (
	"flag"
	"internal/abi"
	"path"
	"strings"

	"cmd/internal/goobj"
	"cmd/link/internal/loader"
	"cmd/link/internal/sym"
)

var flagLogosPclntab = flag.String("logos.pclntab", "full", "pclntab name/file table mode: full, short, or strip")

func logosNormalizedPclntabMode() string {
	switch *flagLogosPclntab {
	case "short", "strip":
		return *flagLogosPclntab
	default:
		return "full"
	}
}

func logosValidatePclntabFlag() string {
	switch *flagLogosPclntab {
	case "", "full":
		return "full"
	case "short", "strip":
		return *flagLogosPclntab
	default:
		Errorf("invalid -logos.pclntab value %q (want full, short, or strip)", *flagLogosPclntab)
		return "full"
	}
}

func logosCloneBaseName(name string) string {
	var base []byte
	rest := name
	for {
		i := strings.Index(rest, abi.LogosCtInstanceInfix)
		if i < 0 {
			break
		}
		id := rest[i+len(abi.LogosCtInstanceInfix):]
		if len(base)+i == 0 || !logosCtInstanceID(id) {
			base = append(base, rest[:i+len(abi.LogosCtInstanceInfix)]...)
			rest = id
			continue
		}
		base = append(base, rest[:i]...)
		rest = id[abi.LogosCtInstanceIDLen:]
	}
	if base == nil {
		return name
	}
	return string(append(base, rest...))
}

func logosCtInstanceID(s string) bool {
	if len(s) < abi.LogosCtInstanceIDLen {
		return false
	}
	for _, c := range []byte(s[:abi.LogosCtInstanceIDLen]) {
		if (c < '0' || c > '9') && (c < 'a' || c > 'f') {
			return false
		}
	}
	return len(s) == abi.LogosCtInstanceIDLen || s[abi.LogosCtInstanceIDLen] == '.'
}

// logosPreserveRuntimeFuncName reports whether Go runtime unwinding, GC stack
// frame argument-map extraction, async-preemption safety checks
// (runtime.isAsyncSafePoint in src/runtime/preempt.go), panic formatting, or
// sigprof atomic checks match name by prefix.
func logosPreserveRuntimeFuncName(name string) bool {
	return strings.HasPrefix(name, "runtime.") ||
		strings.HasPrefix(name, "internal/runtime/") ||
		strings.HasPrefix(name, "reflect.")
}

func logosCompactFuncName(name, mode string) string {
	switch mode {
	case "strip":
		if logosPreserveRuntimeFuncName(name) {
			return name
		}
		if strings.IndexByte(name, '.') >= 0 {
			return "_._"
		}
		return ""
	case "short":
		if logosPreserveRuntimeFuncName(name) {
			return name
		}
		end := len(name)
		if i := strings.IndexAny(name, "[("); i >= 0 {
			end = i
		}
		if slash := strings.LastIndexByte(name[:end], '/'); slash >= 0 {
			shortened := name[slash+1:]
			if logosPreserveRuntimeFuncName(shortened) {
				return name
			}
			return shortened
		}
		return name
	default:
		return name
	}
}

func logosCompactFileName(expanded, mode string) string {
	switch mode {
	case "strip":
		return "?"
	case "short":
		norm := strings.ReplaceAll(expanded, "\\", "/")
		base := path.Base(norm)
		if base == "." || base == "/" || base == "" {
			return expanded
		}
		return base
	default:
		return expanded
	}
}

func logosDisplayName(ldr *loader.Loader, s loader.Sym) string {
	name := ldr.SymName(s)
	if ldr.SymAttr(s)&goobj.SymFlagLogosCtClone != 0 {
		name = logosCloneBaseName(name)
	}
	return logosCompactFuncName(name, logosNormalizedPclntabMode())
}

func (state *pclntab) logosGenerateFuncnametab(ctxt *Link, funcs []loader.Sym) map[loader.Sym]uint32 {
	_ = logosValidatePclntabFlag()
	nameOffsets := make(map[loader.Sym]uint32, state.nfunc)
	dedupOffsets := make(map[string]uint32, state.nfunc)
	type uniqueEntry struct {
		off  int64
		name string
	}
	unique := make([]uniqueEntry, 0, state.nfunc+1)

	// Reserve offset 0 as an empty C-string sentinel because
	// runtime.moduledata.funcName treats nameOff == 0 as "".
	dedupOffsets[""] = 0
	unique = append(unique, uniqueEntry{off: 0, name: ""})
	size := int64(1)
	walkFuncs(ctxt, funcs, func(s loader.Sym) {
		name := logosDisplayName(ctxt.loader, s)
		if off, ok := dedupOffsets[name]; ok {
			nameOffsets[s] = off
			return
		}
		off := uint32(size)
		dedupOffsets[name] = off
		nameOffsets[s] = off
		unique = append(unique, uniqueEntry{off: size, name: name})
		size += int64(len(name) + 1)
	})

	writeFuncNameTab := func(ctxt *Link, s loader.Sym) {
		symtab := ctxt.loader.MakeSymbolUpdater(s)
		for _, e := range unique {
			symtab.AddCStringAt(e.off, e.name)
		}
	}

	state.funcnametab = state.addGeneratedSym(ctxt, "runtime.funcnametab", size, 1, writeFuncNameTab)
	return nameOffsets
}

func (state *pclntab) logosGenerateFilenameTabs(ctxt *Link, compUnits []*sym.CompilationUnit, funcs []loader.Sym) []uint32 {
	mode := logosNormalizedPclntabMode()
	cuEntries := make([]goobj.CUFileIndex, len(compUnits))
	fileOffsets := make(map[string]uint32)
	emittedOffsets := make(map[string]uint32)
	type uniqueFile struct {
		off  int64
		name string
	}
	var unique []uniqueFile

	var fileSize int64
	walkFilenames(ctxt, funcs, func(cu *sym.CompilationUnit, i goobj.CUFileIndex) {
		filename := cu.FileTable[i]
		if _, ok := fileOffsets[filename]; !ok {
			emitted := logosCompactFileName(expandFile(filename), mode)
			off, seen := emittedOffsets[emitted]
			if !seen {
				off = uint32(fileSize)
				emittedOffsets[emitted] = off
				unique = append(unique, uniqueFile{off: fileSize, name: emitted})
				fileSize += int64(len(emitted) + 1)
			}
			fileOffsets[filename] = off
		}
		if cuEntries[cu.PclnIndex] < i+1 {
			cuEntries[cu.PclnIndex] = i + 1
		}
	})

	var totalEntries uint32
	cuOffsets := make([]uint32, len(cuEntries))
	for i, entries := range cuEntries {
		cuOffsets[i] = totalEntries
		totalEntries += uint32(entries)
	}

	writeCutab := func(ctxt *Link, s loader.Sym) {
		sb := ctxt.loader.MakeSymbolUpdater(s)
		var off int64
		for i, max := range cuEntries {
			cu := compUnits[i]
			for j := goobj.CUFileIndex(0); j < max; j++ {
				fileOffset, ok := fileOffsets[cu.FileTable[j]]
				if !ok {
					fileOffset = ^uint32(0)
				}
				off = sb.SetUint32(ctxt.Arch, off, fileOffset)
			}
		}
	}
	state.cutab = state.addGeneratedSym(ctxt, "runtime.cutab", int64(totalEntries*4), 4, writeCutab)

	writeFiletab := func(ctxt *Link, s loader.Sym) {
		sb := ctxt.loader.MakeSymbolUpdater(s)
		for _, e := range unique {
			sb.AddCStringAt(e.off, e.name)
		}
	}
	state.nfiles = uint32(len(unique))
	state.filetab = state.addGeneratedSym(ctxt, "runtime.filetab", fileSize, 1, writeFiletab)
	return cuOffsets
}

// wasmFindFuncTab emits a 4-byte placeholder runtime.findfunctab on Wasm,
// because runtime.findfunc indexes datap.ftab directly via pcOff.
func (ctxt *Link) wasmFindFuncTab(state *pclntab) bool {
	if !ctxt.IsWasm() {
		return false
	}
	ldr := ctxt.loader
	state.findfunctab = ctxt.createGeneratorSymbol("runtime.findfunctab", 0, sym.SPCLNTAB, 4, func(_ *Link, s loader.Sym) {
		t := ldr.MakeSymbolUpdater(s)
		t.SetUint32(ctxt.Arch, 0, 0)
	})
	ldr.SetSymAlign(state.findfunctab, 4)
	ldr.SetAttrReachable(state.findfunctab, true)
	ldr.SetAttrLocal(state.findfunctab, true)
	return true
}
