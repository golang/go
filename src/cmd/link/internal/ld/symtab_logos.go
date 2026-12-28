// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ld

import (
	"flag"
	"os"
	"os/exec"
	"strings"

	"cmd/internal/objabi"
	"cmd/link/internal/loader"
	"cmd/link/internal/sym"
)

var flagLogosSymstrip = flag.Bool("logos.symstrip", false, "prune compiler-synthetic non-text metadata symbols from OS symbol tables")

// LogosOmitWasmProducerSec reports whether optional WebAssembly "producers"
// custom toolchain-identification metadata should be omitted.
func LogosOmitWasmProducerSec() bool {
	return *FlagS || *flagLogosSymstrip
}

func logosMustPreserveHostSymtab(ctxt *Link) bool {
	if ctxt == nil {
		return false
	}
	if ctxt.linkShared || ctxt.canUsePlugins || len(ctxt.Shlibs) > 0 || (ctxt.Loaded && ctxt.DynlinkingGo()) {
		return true
	}
	switch ctxt.BuildMode {
	case BuildModePlugin, BuildModeShared, BuildModeCArchive:
		return true
	}
	return false
}

// logosDarwinHostlinkStripArgs returns external linker flags for Darwin when
// symbol table suppression (-s) is active. Because -s implies -w, combineDwarf
// is disabled on Darwin, so passing -Wl,-S ensures ld suppresses STAB debug
// entries directly during external linking.
func logosDarwinHostlinkStripArgs(ctxt *Link) []string {
	if ctxt == nil || ctxt.HeadType != objabi.Hdarwin {
		return nil
	}
	if (!*FlagS && !debug_s) || logosMustPreserveHostSymtab(ctxt) {
		return nil
	}
	return []string{"-Wl,-S"}
}

// logosDarwinHostlinkPostStrip runs `strip -S -x` on Darwin external links when
// -s (debug_s) disabled combineDwarf, removing non-global local symbols before
// UUID rewriting and Mach-O code signing while preserving dynamically exported
// symbols.
func logosDarwinHostlinkPostStrip(ctxt *Link, combineDwarf bool) {
	if ctxt == nil || ctxt.HeadType != objabi.Hdarwin || combineDwarf {
		return
	}
	if (!*FlagS && !debug_s) || logosMustPreserveHostSymtab(ctxt) {
		return
	}
	stripCmd := ctxt.findExtLinkTool("strip")
	if _, err := exec.LookPath(stripCmd); err != nil {
		return
	}
	stripArgs := []string{"-S", "-x", *flagOutfile}
	if ctxt.Debugvlog != 0 {
		ctxt.Logf("host link strip: %q", stripCmd)
		for _, v := range stripArgs {
			ctxt.Logf(" %q", v)
		}
		ctxt.Logf("\n")
	}
	cmd := exec.Command(stripCmd, stripArgs...)
	if out, err := cmd.CombinedOutput(); err != nil {
		Exitf("%s: running strip failed: %v\n%s\n%s", os.Args[0], err, cmd, out)
	}
}

// logosShouldPruneSyntheticDataSym reports whether a non-text, untyped symbol
// is a compiler- or linker-generated auxiliary record identified by non-identifier
// compiler symbol syntax (such as "..stmp_", "..inittask", "..dict", content-hashed
// "$f32."/"$f64." literal pools, or content-hashed "gclocals·"/"gcargs·" bitmaps)
// rather than a user-declared package global or runtime/buildinfo marker.
//
// Per-function metadata symbols whose names use ordinary single-dot suffixes
// (such as ".arginfo0", ".wrapnil", ".stkobj", or ".opendefer") are never
// matched by name alone, because user globals like `var arginfo0 = 1` produce
// `pkg.arginfo0`; those are pruned exclusively via object-file Aux provenance
// on ctxt.Textp functions in logosCollectFuncMetadataAuxSyms.
func logosShouldPruneSyntheticDataSym(name string, st sym.SymKind, contentHashed, hasGoType bool) bool {
	if hasGoType || name == "" || name[0] == '.' {
		return false
	}
	if strings.HasPrefix(name, "runtime.") || strings.HasPrefix(name, "go:build") {
		return false
	}
	if isStaticTmp(name) {
		return true
	}
	if strings.HasSuffix(name, "..inittask") {
		return true
	}
	if st != sym.SRODATA {
		return false
	}
	if strings.Contains(name, "..dict") {
		return true
	}
	if contentHashed && (strings.HasPrefix(name, "$f32.") || strings.HasPrefix(name, "$f64.")) {
		return true
	}
	if contentHashed && (strings.HasPrefix(name, "gclocals·") || strings.HasPrefix(name, "gcargs·")) {
		return true
	}
	return false
}

// logosCollectFuncMetadataAuxSyms gathers auxiliary FUNCDATA, PCDATA, and SEH
// unwind symbols attached directly to reachable text functions via goobj.Aux
// records in the object loader.
func (ctxt *Link) logosCollectFuncMetadataAuxSyms() map[loader.Sym]struct{} {
	ldr := ctxt.loader
	auxSet := make(map[loader.Sym]struct{}, len(ctxt.Textp)*2)
	var scratch []loader.Sym
	add := func(s loader.Sym) {
		if s != 0 {
			auxSet[s] = struct{}{}
		}
	}
	for _, fn := range ctxt.Textp {
		if !ldr.SymType(fn).IsText() {
			continue
		}
		for _, fd := range ldr.Funcdata(fn, scratch) {
			add(fd)
		}
		pcsp, pcfile, pcline, pcinline, pcdata := ldr.PcdataAuxs(fn, scratch)
		add(pcsp)
		add(pcfile)
		add(pcline)
		add(pcinline)
		for _, pd := range pcdata {
			add(pd)
		}
		add(ldr.SEHUnwindSym(fn))
	}
	return auxSet
}

func (ctxt *Link) logosPruneSyntheticSymtab() {
	if !*flagLogosSymstrip || *FlagS {
		return
	}
	if ctxt.IsExternal() || ctxt.DynlinkingGo() || ctxt.BuildMode == BuildModePlugin || ctxt.CanUsePlugins() {
		return
	}
	ldr := ctxt.loader
	funcAux := ctxt.logosCollectFuncMetadataAuxSyms()
	nsym := loader.Sym(ldr.NSym())
	for s := loader.Sym(1); s < nsym; s++ {
		if !ldr.AttrReachable(s) || ldr.AttrSpecial(s) || ldr.AttrNotInSymbolTable(s) {
			continue
		}
		if ldr.AttrCgoExport(s) {
			continue
		}
		st := ldr.SymType(s)
		if st.IsText() || st == sym.SHOSTOBJ || st == sym.SDYNIMPORT || st == sym.SUNDEFEXT || st == sym.STLSBSS {
			continue
		}
		hasGoType := ldr.SymGoType(s) != 0
		if _, isAux := funcAux[s]; isAux && !hasGoType {
			name := ldr.SymName(s)
			if !strings.HasPrefix(name, "runtime.") && !strings.HasPrefix(name, "go:build") {
				ldr.SetAttrNotInSymbolTable(s, true)
				continue
			}
		}
		if logosShouldPruneSyntheticDataSym(ldr.SymName(s), st, ldr.IsContentHashed(s), hasGoType) {
			ldr.SetAttrNotInSymbolTable(s, true)
		}
	}
}
