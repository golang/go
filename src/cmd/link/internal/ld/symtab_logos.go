// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ld

import (
	"cmd/internal/objabi"
	"flag"
	"os"
	"os/exec"
	"strings"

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

func logosIsFIPSSymName(name string) bool {
	if !strings.HasPrefix(name, "go:") {
		return false
	}
	switch name {
	case "go:fipsinfo",
		"go:textfipsstart", "go:textfipsend",
		"go:rodatafipsstart", "go:rodatafipsend",
		"go:noptrdatafipsend", "go:noptrdatafipsstart",
		"go:datafipsstart", "go:datafipsend":
		return true
	}
	return strings.HasPrefix(name, "go:fips")
}

func logosIsPreservedSymName(name string) bool {
	if name == "" || name[0] == '.' {
		return true
	}
	if name == "runtime..inittask" || (strings.HasPrefix(name, "runtime.") && !strings.HasPrefix(name, "runtime..")) {
		return true
	}
	return strings.HasPrefix(name, "go:build") ||
		logosIsFIPSSymName(name) ||
		strings.HasPrefix(name, "go:link.") ||
		strings.HasPrefix(name, "go:plugin.")
}

// logosSymLocalName returns the package-local portion of a Go linker symbol
// name after stripping its objabi.PathToPrefix-encoded package prefix and
// separating dot. Because objabi.PathToPrefix leaves '/' unescaped and escapes
// every '.' in the final path element as "%2e", the first '.' after the last
// package-path '/' (prior to any '[...]' type-argument list) marks the
// package/symbol boundary even when earlier path segments contain dots such as
// "example.com/a..dict/pkg.Counter".
func logosSymLocalName(name, pkg string) string {
	if pkg != "" {
		prefix := objabi.PathToPrefix(pkg)
		if len(name) > len(prefix) && strings.HasPrefix(name, prefix) && name[len(prefix)] == '.' {
			return name[len(prefix)+1:]
		}
	}
	head := name
	if br := strings.IndexByte(head, '['); br >= 0 {
		head = head[:br]
	}
	afterSlash := name
	if slash := strings.LastIndexByte(head, '/'); slash >= 0 {
		afterSlash = name[slash+1:]
	}
	dot := strings.IndexByte(afterSlash, '.')
	if dot <= 0 {
		return ""
	}
	return afterSlash[dot+1:]
}

func logosStripTypeArgBrackets(s string) string {
	if strings.IndexByte(s, '[') < 0 {
		return s
	}
	var b strings.Builder
	b.Grow(len(s))
	depth := 0
	for i := 0; i < len(s); i++ {
		switch s[i] {
		case '[':
			depth++
		case ']':
			if depth > 0 {
				depth--
			}
		default:
			if depth == 0 {
				b.WriteByte(s[i])
			}
		}
	}
	return b.String()
}

func logosHasSyntheticDoubleDotMarker(local string) bool {
	if local == "" {
		return false
	}
	if local == ".inittask" ||
		strings.HasPrefix(local, ".stmp_") ||
		strings.HasPrefix(local, ".dict") ||
		strings.HasPrefix(local, ".typeAssert.") ||
		strings.HasPrefix(local, ".interfaceSwitch.") ||
		strings.HasPrefix(local, ".gobytes.") {
		return true
	}
	clean := logosStripTypeArgBrackets(local)
	return strings.Contains(clean, "..stmp_") ||
		strings.Contains(clean, "..dict") ||
		strings.Contains(clean, "..typeAssert.") ||
		strings.Contains(clean, "..interfaceSwitch.") ||
		strings.Contains(clean, "..gobytes.")
}

// logosShouldPruneSyntheticDataSym reports whether a non-text symbol is a
// compiler- or linker-generated metadata record identified by non-identifier
// symbol syntax (such as "type:*", "go:itab.*", "go:func.*"/"go:funcdesc",
// "go:string.*", "go:map.*", "*·f", package-local "..stmp_", "..inittask",
// "..dict", "..typeAssert.", "..interfaceSwitch.", "..gobytes.", content-hashed
// "$f32."/"$f64."/"$i32."/"$i64."/"$i128." literal pools, or content-hashed
// "gclocals·"/"gcargs·" bitmaps) rather than a user-declared package global or
// runtime/buildinfo/FIPS marker.
//
// Compiler-emitted descriptors using reserved `:`/`·`/`..` syntax (such as
// `..stmp_*`, `..dict*`, `..typeAssert.*`, and `..interfaceSwitch.*`) often
// carry an Aux GoType for linker GC-mask generation, which is unaffected by
// AttrNotInSymbolTable; those are pruned regardless of hasGoType, matching
// double-dot markers strictly on the symbol's package-local name so import-path
// segments containing `..` (e.g. `example.com/a..dict/pkg.Counter`) are never
// misclassified.
//
// Per-function metadata symbols whose names use ordinary single-dot suffixes
// (such as ".arginfo0", ".wrapnil", ".stkobj", or ".opendefer") are never
// matched by name alone, because user globals like `var arginfo0 = 1` produce
// `pkg.arginfo0`; those are pruned exclusively via object-file Aux provenance
// on ctxt.Textp functions in logosCollectFuncMetadataAuxSyms.
func logosShouldPruneSyntheticDataSym(name string, st sym.SymKind, contentHashed, hasGoType bool) bool {
	return logosShouldPruneSyntheticDataSymInPkg(name, "", st, contentHashed, hasGoType)
}

func logosShouldPruneSyntheticDataSymInPkg(name, pkg string, st sym.SymKind, contentHashed, hasGoType bool) bool {
	if st.IsText() || logosIsPreservedSymName(name) {
		return false
	}
	if strings.HasPrefix(name, "type:") ||
		strings.HasPrefix(name, "go:itab.") ||
		name == "go:func.*" ||
		name == "go:funcdesc" ||
		strings.HasPrefix(name, "go:func.") ||
		strings.HasPrefix(name, "go:string.") ||
		strings.HasPrefix(name, "go:map.") ||
		name == "go:main.inittasks" ||
		name == "go:runtime.inittasks" ||
		strings.HasSuffix(name, "·f") {
		return true
	}
	if logosHasSyntheticDoubleDotMarker(logosSymLocalName(name, pkg)) {
		return true
	}
	if hasGoType || st != sym.SRODATA {
		return false
	}
	if contentHashed && (strings.HasPrefix(name, "$f32.") ||
		strings.HasPrefix(name, "$f64.") ||
		strings.HasPrefix(name, "$i32.") ||
		strings.HasPrefix(name, "$i64.") ||
		strings.HasPrefix(name, "$i128.")) {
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

type logosExtRelocHazards struct {
	anyTarget    loader.Bitmap
	directTarget loader.Bitmap
}

// logosCollectExtRelocHazards scans reachable symbols in external linking mode
// to identify (1) symbols targeted by at least one relocation and (2) symbols
// targeted by relocations that bypass FoldSubSymbolOffset (such as raw
// host-object relocations, TLS relocations, or DWARF relocations).
func (ctxt *Link) logosCollectExtRelocHazards(nsym loader.Sym) logosExtRelocHazards {
	ldr := ctxt.loader
	haz := logosExtRelocHazards{
		anyTarget:    loader.MakeBitmap(int(nsym) + 1),
		directTarget: loader.MakeBitmap(int(nsym) + 1),
	}
	for src := loader.Sym(1); src < nsym; src++ {
		if !ldr.AttrReachable(src) {
			continue
		}
		srcIsDWARF := ldr.SymType(src).IsDWARF()
		srcIsHost := ldr.SymType(src) == sym.SHOSTOBJ || ldr.SubSym(src) != 0 || ldr.AttrSubSymbol(src)
		relocs := ldr.Relocs(src)
		nrel := relocs.Count()
		for ri := 0; ri < nrel; ri++ {
			r := relocs.At(ri)
			if r.Siz() == 0 && r.Type() != objabi.R_XCOFFREF {
				continue
			}
			rs := r.Sym()
			if rs == 0 || rs >= nsym {
				continue
			}
			haz.anyTarget.Set(rs)
			rt := r.Type()
			if srcIsDWARF || srcIsHost ||
				rt >= objabi.ElfRelocOffset ||
				rt == objabi.R_TLS_LE ||
				rt == objabi.R_TLS_IE ||
				rt == objabi.R_XCOFFREF ||
				rt == objabi.R_DWARFSECREF {
				haz.directTarget.Set(rs)
			}
		}
	}
	return haz
}

type logosExtCarriers struct {
	ctxt      *Link
	rodata    loader.Sym
	rorelro   loader.Sym
	noptrdata loader.Sym
	data      loader.Sym
	bss       loader.Sym
	noptrbss  loader.Sym
	allowRW   bool
}

func logosValidExtCarrier(ldr *loader.Loader, c loader.Sym) loader.Sym {
	if c == 0 || !ldr.AttrReachable(c) || ldr.AttrNotInSymbolTable(c) {
		return 0
	}
	return c
}

func newLogosExtCarriers(ctxt *Link) logosExtCarriers {
	ldr := ctxt.loader
	// Darwin and Windows ARM64 external relocations use narrow 24-bit/21-bit
	// addends and rely on gensymlate offset labels derived from CarrierSymByType
	// sizes, which dodata tracks for read-only/RELRO sections. Keep writable
	// section folding disabled on those two targets so large writable sections
	// never exceed narrow addend limits.
	allowRW := !((ctxt.IsDarwin() || ctxt.IsWindows()) && ctxt.IsARM64())
	validBoundary := func(name string) loader.Sym {
		if !allowRW {
			return 0
		}
		s := logosValidExtCarrier(ldr, ldr.Lookup(name, 0))
		if s == 0 || len(ldr.Data(s)) != 0 || ldr.OuterSym(s) != 0 {
			return 0
		}
		return s
	}
	return logosExtCarriers{
		ctxt:      ctxt,
		rodata:    logosValidExtCarrier(ldr, CarrierSymByType[sym.SRODATA].Sym),
		rorelro:   logosValidExtCarrier(ldr, CarrierSymByType[sym.SRODATARELRO].Sym),
		noptrdata: validBoundary("runtime.noptrdata"),
		data:      validBoundary("runtime.data"),
		bss:       validBoundary("runtime.bss"),
		noptrbss:  validBoundary("runtime.noptrbss"),
		allowRW:   allowRW,
	}
}

func (ec *logosExtCarriers) ensureGroupCarrier(slot *loader.Sym, name string, kind sym.SymKind) loader.Sym {
	if *slot != 0 {
		return *slot
	}
	ldr := ec.ctxt.loader
	sb := ldr.CreateSymForUpdate(name, 0)
	sb.SetType(kind)
	sb.SetReachable(true)
	sb.SetSize(0)
	sb.SetAlign(int32(ec.ctxt.Arch.PtrSize))
	sb.SetLocal(true)
	c := sb.Sym()
	ldr.SetAttrNotInSymbolTable(c, false)
	if CarrierSymByType[kind].Sym == 0 {
		setCarrierSym(kind, c)
	} else {
		CarrierSymByType[kind].Sym = c
	}
	*slot = c
	return c
}

func (ec *logosExtCarriers) carrierFor(s loader.Sym, st sym.SymKind) loader.Sym {
	ldr := ec.ctxt.loader
	switch st {
	case sym.SRODATA:
		relocs := ldr.Relocs(s)
		if ec.ctxt.UseRelro() && relocs.Count() > 0 {
			return ec.ensureGroupCarrier(&ec.rorelro, "go:rodata.relro.*", sym.SRODATARELRO)
		}
		return ec.ensureGroupCarrier(&ec.rodata, "go:rodata.*", sym.SRODATA)
	case sym.SRODATARELRO:
		return ec.ensureGroupCarrier(&ec.rorelro, "go:rodata.relro.*", sym.SRODATARELRO)
	case sym.STYPE, sym.SGOFUNC, sym.SGOSTRING, sym.SGCBITS, sym.SGCMASK:
		return logosValidExtCarrier(ldr, CarrierSymByType[st].Sym)
	case sym.SNOPTRDATA:
		return ec.noptrdata
	case sym.SDATA:
		return ec.data
	case sym.SBSS:
		return ec.bss
	case sym.SNOPTRBSS:
		return ec.noptrbss
	default:
		return 0
	}
}

func logosIsActiveCarrierSym(s loader.Sym) bool {
	if s == 0 {
		return false
	}
	for i := range CarrierSymByType {
		if CarrierSymByType[i].Sym == s {
			return true
		}
	}
	return false
}

func (ctxt *Link) logosPruneSyntheticSymtab() {
	if !*flagLogosSymstrip || *FlagS {
		return
	}
	if ctxt.DynlinkingGo() || ctxt.BuildMode == BuildModePlugin || ctxt.CanUsePlugins() || ctxt.IsAIX() || ctxt.IsWasm() {
		return
	}
	isExt := ctxt.IsExternal()
	if isExt && ctxt.BuildMode != BuildModeExe && ctxt.BuildMode != BuildModePIE {
		return
	}

	ldr := ctxt.loader
	funcAux := ctxt.logosCollectFuncMetadataAuxSyms()
	nsym := loader.Sym(ldr.NSym())

	var hazards logosExtRelocHazards
	var extCarriers logosExtCarriers
	if isExt {
		hazards = ctxt.logosCollectExtRelocHazards(nsym)
		extCarriers = newLogosExtCarriers(ctxt)
	}

	for s := loader.Sym(1); s < nsym; s++ {
		if !ldr.AttrReachable(s) || ldr.AttrSpecial(s) || ldr.AttrNotInSymbolTable(s) {
			continue
		}
		if ldr.AttrCgoExport(s) || ldr.AttrSubSymbol(s) || ldr.SubSym(s) != 0 {
			continue
		}
		outer := ldr.OuterSym(s)
		if outer != 0 && ldr.SubSym(outer) != 0 {
			// Host-object interior symbol attached via AddInteriorSym.
			continue
		}
		st := ldr.SymType(s)
		if st.IsText() || st.IsDWARF() || st == sym.SHOSTOBJ || st == sym.SDYNIMPORT || st == sym.SUNDEFEXT || st == sym.STLSBSS || st == sym.SXREF {
			continue
		}
		name := ldr.SymName(s)
		if logosIsPreservedSymName(name) {
			continue
		}
		hasGoType := ldr.SymGoType(s) != 0
		_, isAux := funcAux[s]
		pkg := ldr.SymPkg(s)
		isCompilerLocal := isExt && ldr.IsFileLocal(s) && !ldr.IsFromAssembly(s) && pkg != ""
		if !(isAux && !hasGoType) && !(isCompilerLocal && !hasGoType) && !logosShouldPruneSyntheticDataSymInPkg(name, pkg, st, ldr.LogosIsContentAddressable(s), hasGoType) {
			continue
		}

		if !isExt {
			ldr.SetAttrNotInSymbolTable(s, true)
			continue
		}

		// External linking: keep active carrier symbols and any symbol targeted by
		// non-folding relocations; fold other relocated synthetic symbols into a
		// section-matched carrier so FoldSubSymbolOffset emits valid relocations.
		if logosIsActiveCarrierSym(s) || hazards.directTarget.Has(s) {
			continue
		}
		if outer != 0 {
			if !ldr.AttrNotInSymbolTable(outer) {
				ldr.SetAttrNotInSymbolTable(s, true)
			}
			continue
		}
		if !hazards.anyTarget.Has(s) {
			ldr.SetAttrNotInSymbolTable(s, true)
			continue
		}
		if ldr.SymSize(s) <= 0 || ldr.SymSect(s) != nil {
			continue
		}
		if c := extCarriers.carrierFor(s, st); c != 0 && c != s {
			ldr.SetCarrierSym(s, c)
			ldr.SetAttrNotInSymbolTable(s, true)
		}
	}
}
