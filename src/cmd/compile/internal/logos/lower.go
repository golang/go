// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package logos

import (
	"bytes"
	"fmt"
	"path/filepath"
	"slices"
	"strings"

	"cmd/compile/internal/base"
	"cmd/compile/internal/logos/facts"
	"cmd/compile/internal/syntax"
	"cmd/compile/internal/types2"
	"cmd/internal/logos/editmap"
	"cmd/internal/objabi"
	"cmd/internal/src"
)

// isGeneratedFile reports whether name is a compiler-generated input:
// a cgo output. Only generated inputs go through //line mapping below,
// so user //line directives in hand-written files keep their physical
// names exactly as before.
func isGeneratedFile(name string) bool {
	bn := filepath.Base(name)
	return strings.HasPrefix(bn, "_cgo_") || strings.HasSuffix(bn, ".cgo1.go") ||
		strings.HasSuffix(bn, ".cover.lgo") || strings.HasSuffix(bn, ".cover.go")
}

// siteDisplay reports the file and line a generated check site names:
// for a check under a //line directive in a generated input (the
// rewritten cgo user file, whose checks lowering adds after cmd/cgo
// mapped the positions back to the .lgo source), the directive's file
// and line, so the panic names the source the user wrote (SPEC T-202).
// Everywhere else it keeps the physical file and line, so no existing
// site moves.
func siteDisplay(pos syntax.Pos, base string, line uint) (string, uint) {
	if b := pos.Base(); b != nil && !b.IsFileBase() {
		if phys := pos.FileBase().Filename(); isGeneratedFile(phys) {
			return filepath.Base(pos.RelFilename()), pos.RelLine()
		}
	}
	return base, line
}

// Lower rewrites the loGo/s nodes of files to plain Go syntax and records
// the matching eject edits. pkg and info come from a successful types2
// check with Config.Logos; src holds the original bytes of the files Lower
// may rewrite. Files without an entry in src are left alone. Lower mutates
// the files in place and reports whether anything changed. A true result
// also covers a semantic-only change: const views that live purely in
// checker info (rt.Freeze results, with no ConstType node to erase) and
// one-value map reads whose bare option keeps its Go form still need the
// plain recheck, so the export writer and the backend only ever see
// Go-facing types. A surviving
// loGo/s node (TryExpr, ErrdeferStmt, SwitchExpr, ArmClause,
// AssertedStruct, OptionType, CoalesceExpr, OptSelectExpr, ConstType,
// YieldStmt, ScopeDeferStmt, or InterpExpr) is an internal error.
func Lower(pkg *types2.Package, info *types2.Info, files []*syntax.File, src map[*syntax.File][]byte) (bool, map[*syntax.File][]Edit) {
	clearRodataPackage(pkg.Path()) // fresh read-only marks per compile.
	clearOwnedConstants()
	var unionEdits map[*syntax.File][]Edit
	if base.LogosEject != "" {
		var err error
		unionEdits, err = EjectUnionEdits(info, files, src)
		if err != nil {
			base.Fatalf("logos eject: %v", err)
		}
	}
	f := facts.Write(pkg, info, files, src)
	f.BareUnions = bareUnions(pkg)
	f.DualUse = dualUseUnionNames(pkg, info, files)
	f.CheckedUnionTypes = true
	f.CtMethodTable = true
	facts.SetCurrent(f)
	shared := &packageLower{info: info, tpkg: pkg, files: files, src: src, constMaps: collectConstMaps(files, info)}
	origins := make(map[*types2.Var]ctByteOrigin)
	collectInstanceByteOrigins(info, origins)
	shared.importedMaps = map[*types2.Var]*constMapGen{}
	shared.importedDone = map[string]bool{}
	shared.composites, shared.compositeSeq = collectComposites(files, info)
	shared.importedComposites = map[*types2.Var]*importedComposite{}
	newCfExpander(shared, files, src) // comptime generics of every file, registered before any file lowers.
	if pkg.Name() != "main" {
		for _, def := range shared.ctExp.defs {
			if def.obj != nil && def.obj.Exported() && !def.forward {
				views := ctPackageViews{pkg: shared, instances: origins}
				views.prove()
				break
			}
		}
	}
	ctEjectBlanked = nil
	ctEjectRetained = nil
	capturedOptReceivers = nil
	var prepared *ctPreparedPackage
	if info.LogosCtImport != nil && len(info.LogosCtInst) != 0 {
		var err error
		prepared, err = stageCtPreparedPackage(shared, origins)
		if err != nil {
			base.Fatalf("%v", err)
		}
	}
	var traceFile *syntax.File
	edits := make(map[*syntax.File][]Edit)
	tupleFiles := make(map[string]int)
	changed := false
	var expanded []*fileLower
	for _, file := range files {
		data, ok := src[file]
		if !ok {
			continue
		}
		if traceFile == nil {
			traceFile = file
		}
		buf := slices.Clone(data)
		fl := &fileLower{
			pkg:           shared,
			file:          file,
			src:           buf,
			orig:          len(buf),
			base:          file.Pos().FileBase(),
			cgoSource:     hasCImport(file),
			start:         editmap.LineStarts(buf),
			loweredChains: make(map[*syntax.CallExpr]bool),
			compositeDone: make(map[syntax.Expr]bool),
			parenClaims:   make(map[int]bool),
			wrapSpan:      make(map[syntax.Expr]span),
			wrapOwner:     make(map[syntax.Expr]int),
		}
		fl.baseName = filepath.Base(fl.base.Filename())
		fl.tupleFile = tupleFiles[fl.baseName]
		tupleFiles[fl.baseName]++
		fl.srcMap = origBuf(buf)
		for _, e := range unionEdits[file] {
			fl.splices = append(fl.splices, splice{start: fl.off(e.Start), end: fl.off(e.End), text: e.Text})
		}
		fl.collectInterpKinds()
		fl.lowerComptime()
		expanded = append(expanded, fl)
	}
	shared.zeroCopyConversions = packageByteConversions(shared, origins)
	for _, fl := range expanded {
		if lowered := fl.lowerFile(src[fl.file]); len(lowered) != 0 {
			edits[fl.file] = lowered
		}
		changed = changed || fl.changed
	}
	if prepared != nil {
		if len(prepared.sites.decls) != 0 {
			if traceFile == nil {
				base.Fatalf("logos: no consumer source file for comptime trace sites")
			}
			prepared.sites.appendDecls(traceFile)
		}
		// Hoisted const-for-local declarations were moved to package
		// level after staging; link them to their original
		// iteration-local types so the finish pass rebinds instance
		// type references to the package-level declarations.
		if len(shared.ctLocalHoists) != 0 {
			if prepared.localDefs == nil {
				prepared.localDefs = make(map[*syntax.Name]*types2.TypeName)
			}
			for name, old := range shared.ctLocalHoists {
				prepared.localDefs[name] = old
			}
		}
		info.LogosCtFinish = prepared.finish
		changed = true
	}
	importEdits, err := unionImportEdits(info, src, edits, unionEdits)
	if err != nil {
		var pos syntax.Pos
		if e, ok := err.(*unionImportError); ok {
			pos, err = e.pos, e.err
		}
		base.ErrorfAt(new(fileLower).makeXPos(pos), 0, "logos eject: %v", err)
	}
	for file, blanks := range importEdits {
		edits[file] = append(edits[file], blanks...)
	}
	clear(interpKinds) // Kinds of originals a const for replaced are never consumed; drop them with the rest.
	if !changed {
		changed = infoHasConstView(info, files) || hasSynthStaticMethods(pkg) || infoHasInferredOption(pkg, info, files)
	}
	base.ExitIfErrors()
	for _, file := range files {
		rejectSurvivors(file)
	}
	return changed, edits
}

// hasSynthStaticMethods reports whether pkg holds a checker-synthesized
// serializer method, which the lowering must replace with a generated
// body.
func hasSynthStaticMethods(pkg *types2.Package) bool {
	scope := pkg.Scope()
	for _, name := range scope.Names() {
		tn, ok := scope.Lookup(name).(*types2.TypeName)
		if !ok {
			continue
		}
		named, ok := tn.Type().(*types2.Named)
		if !ok {
			continue
		}
		for i := range named.NumMethods() {
			m := named.Method(i)
			if m.Pos().IsKnown() {
				continue
			}
			if m.Name() == "MarshalJSON" || m.Name() == "UnmarshalJSON" || m.Name() == "MarshalBinary" || m.Name() == "UnmarshalBinary" || m.Name() == "AppendBinary" {
				return true
			}
		}
	}
	return false
}

// packageLower carries the state shared by every file of one package.
type packageLower struct {
	info               *types2.Info
	tpkg               *types2.Package
	siteSeq            int
	ejectNames         map[string]string
	ejectOwners        map[string]*types2.Package
	constMaps          map[*types2.Const]*constMapGen
	importedMaps       map[*types2.Var]*constMapGen
	importedSeq        int
	importedDone       map[string]bool
	composites         map[*types2.Const]*compositeInfo
	compositeSeq       int
	localConstSeq      int
	importedComposites map[*types2.Var]*importedComposite
	// zeroCopyConversions holds the package-wide immutable
	// string/bytes conversion decisions computed before any file
	// lowers and shared by every file of this single lowering
	// invocation.
	zeroCopyConversions map[*syntax.CallExpr]types2.BasicKind
	ctExp               *cfExpander
	jsonHelpers         map[string]*jsonHelperDef
	jsonHelperSeq       int
	jsonUnionKeys       map[string]bool
	freezeCopiers       []freezeEntry
	freezeSeq           int
	factoryPlan         map[string]string
	defaults            structDefaultState
	// Struct-default fill state, shared across files: inDefault marks
	// literals inside a field default's subtree, defInside maps such a
	// literal to the enclosing defaulted-field keys, and defEdges holds
	// the factory keys each defaulted field's subtree requires. The scan
	// covers every file of the package so cycles spanning files are
	// found; defScanned runs it once.
	inDefault  map[*syntax.CompositeLit]bool
	defInside  map[*syntax.CompositeLit][]string
	defEdges   map[string]map[string]bool
	defScanned bool
	files      []*syntax.File
	src        map[*syntax.File][]byte
	// ctLocalHoists maps hoisted const-for-local type declarations
	// (fresh nodes) to the original iteration-local types they were
	// copied from, so the finish pass can rebind instance type
	// references to the package-level declarations.
	ctLocalHoists map[*syntax.Name]*types2.TypeName
}

// fileLower carries the state of lowering one file.
type fileLower struct {
	pkg          *packageLower
	ct           *ctLowerContext
	caseAliases  *unionCaseAliases
	file         *syntax.File
	src          []byte
	keywords     facts.KeywordIndex
	srcMap       srcBuf
	orig         int
	start        []int
	base         *syntax.PosBase
	posBases     map[*syntax.PosBase]*src.PosBase
	baseName     string
	cgoSource    bool
	splices      []splice
	regions      []*cfRegion
	hosts        []*cfHost
	moves        []*chainMove
	changed      bool
	needRT       bool
	needRTText   bool // text-only rt need: eject output references rt, checked AST does not.
	needSimd     bool
	needSimdMath bool
	needJSON     bool
	needJSONText bool
	needBinary   bool
	needReflect  bool
	siteDecls    []*syntax.VarDecl
	// constDecls and constText hold the generated declarations of
	// this file, as parsed nodes and as eject text.
	constDecls                 []syntax.Decl
	constText                  string
	constMapMarks              map[string]constMapTextRef
	names                      map[*types2.Package]string
	genImps                    *genImports
	importsPendingGeneratedUse []*syntax.ImportDecl
	genImportsPendingNativeUse []*syntax.ImportDecl
	ejectSites                 map[syntax.Node]bool
	cfElems                    map[string]*cfElemBridge
	ctRuntimeUnsafe            bool // the ejected text imports unsafe for a comptime run-time body
	platformFills              []func()
	platformTypeAliases        map[types2.Type]string
	// Option lowering state: optMemo pins one lowering per shared
	// `T?` type node, narrowDone pins rewritten narrowed reads,
	// wrapSpan remembers original spans of synthetic wrapper tops for
	// wraps, wrapOwner maps a wrapped node to its wrapper ID for
	// boundary-insert drains, wrapSeq mints wrapper IDs, and
	// retResults maps each return to its function results.
	spreadSeq      int
	cswAlias       int // const-switch name counter; file-wide so a const switch inside a function literal cannot reuse an enclosing case's names
	rodataVars     []rodataVar
	optMemo        map[*syntax.OptionType]syntax.Expr
	optExprMemo    map[syntax.Expr]syntax.Expr
	parenClaims    map[int]bool
	narrowDone     map[*syntax.Name]bool
	optDeferGoPend map[*syntax.CallExpr]optDeferGoWork
	gotoTargets    map[*syntax.LabeledStmt]bool
	anchorBlocks   map[*syntax.BlockStmt]bool
	stubEnd        map[*syntax.Name]int
	armResult      map[*syntax.ReturnStmt]types2.Type
	switchZeros    map[syntax.Expr]syntax.Expr
	wrapSpan       map[syntax.Expr]span
	wrapOwner      map[syntax.Expr]int
	wrapSeq        int
	retResults     map[*syntax.ReturnStmt][]types2.Type
	// defFillBytes/defFillOver run the nested-default expansion budget.
	defFillBytes int
	defFillOver  bool
	// optBodyType stashes the checked type of a replaced top-level
	// lambda body (`??`/`?.`/property-read/interpolation): the
	// replacement is synthetic and carries no recorded type, but chain
	// prodType still needs the produced type afterwards (D4).
	optBodyType map[syntax.Expr]types2.Type
	// optBodySpan stashes the source span of a lambda body before the
	// capture pre-pass replaces it: positions of synthetic replacements
	// cannot recover the span (callBodySpan reads real parens), but the
	// capture text must cover the original extent (D7).
	optBodySpan map[*syntax.LambdaExpr]span
	erasedConst map[*syntax.ConstType]bool
	tupleArity  int
	tupleScope  syntax.Node
	tupleFile   int
	tupleSeq    int
	propEmitted map[int]bool
	stmtLimit   map[syntax.Stmt]int
	// funcHeadOffs caches the offsets of `func` keywords in source
	// order, built once per file by a single forward tokenization for
	// the option type-head lookup.
	funcHeadOffs     []int
	interpNeedConv   bool
	interpNeedUnsafe bool
	interpNeedFmt    bool
	// Chain lowering state: loweredChains pins one lowering per
	// chain call, so traversals over replaced trees never reprocess a
	// finished call with stale spans. transparent marks generated
	// option-wrapper literals, whose chains lower with the enclosing
	// function's results.
	loweredChains map[*syntax.CallExpr]bool
	transparent   map[*syntax.FuncLit]bool
	// stagedReplacements batches whole-tree expression swaps: passes
	// record old-to-new pairs while lowering and flush them with one
	// walk at the end of the pass, instead of rescanning the whole file
	// per replaced node.
	stagedReplacements map[syntax.Expr]syntax.Expr
	chainGrp           chainGroup               // group-body scope for chain results.
	chainExit          func(err string) string  // a header closure hands a failing hoist's error to its statement; nil returns it.
	groupDone          map[*syntax.FuncLit]bool // finished group closures, pruned by the literal scan.
	groupPlans         map[*syntax.BlockStmt]groupFrame
	groupRecvSelects   map[*syntax.SelectStmt]bool
	groupClosures      *groupClosureRegistry
	tupleFramePrefixes map[syntax.Node]ctTuplePrefixes
	groupJoins         map[syntax.Stmt]bool
	funcs              map[*syntax.BlockStmt]*funcLower
	unwindFlags        map[*syntax.BlockStmt]string // armed deferred literal body -> return flag of its errdefer frame.
	compositeDone      map[syntax.Expr]bool
}

// off converts a valid file position to a byte offset.
func (fl *fileLower) off(pos syntax.Pos) int {
	return fl.start[pos.Line()-1] + int(pos.Col()) - 1
}

func (fl *fileLower) makeXPos(pos syntax.Pos) src.XPos {
	if !pos.IsKnown() || base.Ctxt == nil || pos.Base() == nil {
		return src.NoXPos
	}
	return base.Ctxt.PosTable.XPos(src.MakePos(fl.makeSrcPosBase(pos.Base()), pos.Line(), pos.Col()))
}

func (fl *fileLower) makeSrcPosBase(b0 *syntax.PosBase) *src.PosBase {
	if b1, ok := fl.posBases[b0]; ok {
		return b1
	}
	if fl.posBases == nil {
		fl.posBases = make(map[*syntax.PosBase]*src.PosBase)
	}
	fn := b0.Filename()
	absfn := fn
	if !b0.Trimmed() {
		dir := ""
		if b0.IsFileBase() {
			dir = base.Ctxt.Pathname
		}
		absfn = objabi.AbsFile(dir, fn, base.Flag.TrimPath)
	}
	var b1 *src.PosBase
	if b0.IsFileBase() {
		b1 = src.NewFileBase(fn, absfn)
	} else {
		p0 := b0.Pos()
		p1 := src.MakePos(fl.makeSrcPosBase(p0.Base()), p0.Line(), p0.Col())
		b1 = src.NewLinePragmaBase(p1, fn, absfn, b0.Line(), b0.Col())
	}
	fl.posBases[b0] = b1
	return b1
}

func (fl *fileLower) reportForbid(rule string, start, end syntax.Pos, format string, args ...any) {
	base.LogosReport(base.LogosDiag{
		Rule:     rule,
		Severity: "forbid",
		Pos:      fl.makeXPos(start),
		End:      fl.makeXPos(end),
		Message:  fmt.Sprintf(format, args...),
	})
}

// appendSplice records one replacement splice in its narrowest owner: a
// moved region holding it, else its const for region, else the file. A
// zero-width splice on a move boundary stays outside the move, as textOf
// treats it, while region routing keeps the M7 boundary rule.
func (fl *fileLower) appendSplice(sp splice) {
	s := span{start: sp.start, end: sp.end}
	fl.placeSplice(sp, fl.narrowestMove(s, fl.coversOwnCopy(sp)))
}

func (fl *fileLower) clearMoved(s span) {
	fl.placeSplice(splice{start: s.start, end: s.end}, fl.moveAbove(s))
}

func (fl *fileLower) placeSplice(sp splice, m *chainMove) {
	fl.changed = true
	if m != nil {
		if foldIntoCover(&m.inner, sp, fl.src) {
			return
		}
		m.inner = append(m.inner, sp)
		return
	}
	r := fl.regionAt(sp.start, sp.end)
	if r == nil {
		if foldIntoCover(&fl.splices, sp, fl.src) {
			return
		}
		fl.splices = append(fl.splices, sp)
		return
	}
	if r.host != nil && r.host.retired {
		base.Fatalf("logos: edit [%d,%d) lands in a finished const for expansion", sp.start, sp.end)
	}
	if foldIntoCover(&r.splices, sp, fl.src) {
		return
	}
	r.splices = append(r.splices, sp)
}

// moveContaining returns the narrowest moved region holding s, or nil.
// A zero-width splice on the boundary stays outside, matching the
// partition rule textOf drains with.
func (fl *fileLower) moveContaining(s span) *chainMove {
	return fl.narrowestMove(s, false)
}

func (fl *fileLower) moveAbove(s span) *chainMove {
	return fl.narrowestMove(s, true)
}

func (fl *fileLower) narrowestMove(s span, properly bool) *chainMove {
	var best *chainMove
	for _, m := range fl.moves {
		r := m.region
		if s.start < r.start || s.end > r.end || (properly && s == r) {
			continue
		}
		if s.start == s.end && (s.start <= r.start || s.end >= r.end) {
			continue
		}
		if best == nil || r.end-r.start < best.region.end-best.region.start {
			best = m
		}
	}
	return best
}

func (fl *fileLower) coversOwnCopy(sp splice) bool {
	for _, m := range fl.moves {
		if m.region.start == sp.start && m.region.end == sp.end && strings.Contains(sp.text, m.mark) {
			return true
		}
	}
	return false
}

// ownerOfInsertion returns the list holding a zero-width splice at off:
// the narrowest moved region strictly holding it, else its const for
// region, else the file.
func (fl *fileLower) ownerOfInsertion(off int) *[]splice {
	if m := fl.moveContaining(span{start: off, end: off}); m != nil {
		return &m.inner
	}
	if r := fl.regionAt(off, off); r != nil {
		return &r.splices
	}
	return &fl.splices
}

// openMove registers r as a moved region and returns the list that held
// it, from which the edits inside r have left for the copy, and the mark
// that stands for the copy of r.
func (fl *fileLower) openMove(r span) (*[]splice, string) {
	outer := &fl.splices
	if m := fl.moveAbove(r); m != nil {
		outer = &m.inner
	} else if rg := fl.regionAt(r.start, r.end); rg != nil {
		outer = &rg.splices
	}
	kept, inner := partitionSplices(*outer, r)
	*outer = kept
	for i, sp := range inner {
		if sp.host == nil {
			continue
		}
		t := fl.retireHost(sp.host)
		inner[i] = splice{start: sp.start, end: sp.end, text: t.s, chunks: t.chunks, owner: sp.owner, placement: sp.placement}
	}
	for _, sp := range kept {
		if sp.host != nil && hostOverlaps(sp, r) {
			cutsHost(sp, r)
		}
	}

	m := &chainMove{region: r, mark: fmt.Sprintf("\x00move%d\x00", len(fl.moves)), inner: inner}
	fl.moves = append(fl.moves, m)
	fl.changed = true
	return outer, m.mark
}

func (fl *fileLower) add(start, end int, text string) {
	fl.appendSplice(splice{start: start, end: end, text: text})
}

func (fl *fileLower) addFirst(off int, text string) {
	list := fl.ownerOfInsertion(off)
	*list = slices.Insert(*list, 0, splice{start: off, end: off, text: text})
	fl.changed = true
}

func (fl *fileLower) addAfterExpression(off int, text string) {
	fl.appendSplice(splice{start: off, end: off, text: text, placement: placementAfterExpression})
}

// addOwned records one splice owned by one wrapper (a wrap ID from
// nextWrapID): a later wrap of the same wrapper drains its boundary
// inserts into fused text instead of leaving them to interleave.
func (fl *fileLower) addOwned(id, start, end int, text string) {
	fl.appendSplice(splice{start: start, end: end, text: text, owner: id})
}

// addT records one replacement whose text carries origin chunks.
func (fl *fileLower) addT(start, end int, t otext) {
	fl.appendSplice(splice{start: start, end: end, text: t.s, chunks: t.chunks})
}

// addOwnedT is addOwned for text that carries origin chunks.
func (fl *fileLower) addOwnedT(id, start, end int, t otext) {
	fl.appendSplice(splice{start: start, end: end, text: t.s, chunks: t.chunks, owner: id})
}

// chainMove is a source region that a hoist copies ahead of its statement
// while the region itself keeps a stub in place. The copy stands in the
// hoist text as mark; the edits inside the region, those already recorded
// and those that later passes record, belong to the copy, so the stub
// never overlaps them, and the copy is composed once every pass has run.
type chainMove struct {
	region span
	mark   string
	inner  []splice
	stub   *string
	host   *[]splice
}

// moveRegion turns r into a moved region whose place holds stub, and
// returns the mark that stands for the copy of r. The edits recorded inside
// r so far move to the copy.
func (fl *fileLower) moveRegion(r span, stub string) string {
	list, mark := fl.openMove(r)
	*list = append(*list, splice{start: r.start, end: r.end, text: stub})
	moved := fl.moves[len(fl.moves)-1]
	moved.stub, moved.host = &stub, list
	return mark
}

// copyRegion copies r into the text that carries the returned mark, for a
// caller that replaces r in place with a splice covering it. The edits
// inside r, recorded so far and recorded later, belong to the copy, so the
// covering splice never overlaps them.
func (fl *fileLower) copyRegion(r span) string {
	for _, m := range fl.moves {
		if m.stub != nil && m.region == r {
			return fl.consumeStub(m)
		}
	}
	_, mark := fl.openMove(r)
	return mark
}

func (fl *fileLower) consumeStub(m *chainMove) string {
	text := *m.stub
	r := m.region
	*m.host = slices.DeleteFunc(*m.host, func(sp splice) bool {
		return sp.start == r.start && sp.end == r.end && sp.text == text
	})
	m.stub = nil
	return text
}

func (fl *fileLower) lazyText(r span) otext {
	return gen(fl.copyRegion(r))
}

func (fl *fileLower) composeMove(m *chainMove) otext {
	r := m.region
	adj := make([]splice, len(m.inner))
	for j, sp := range m.inner {
		adj[j] = sp
		adj[j].start -= r.start
		adj[j].end -= r.start
	}
	out, err := applyChunks(fl.srcMap.sliceO(r.start, r.end), adj)
	if err != nil {
		base.Fatalf("logos: %v", err)
	}
	return out
}

func (fl *fileLower) settleMarks(t otext) otext {
	return substNul(t, func(mark string) (otext, bool) {
		if text, ok := fl.groupClosureText(mark); ok {
			return fl.settleMarks(text), true
		}
		for _, m := range fl.moves {
			if m.mark == mark {
				return fl.settleMarks(fl.composeMove(m)), true
			}
		}
		return otext{}, false
	})
}

// resolveChainMoves composes the copy of every moved region, with the
// edits of every pass inside it, into the texts that carry its mark.
// Regions resolve in the order they were moved, which puts a region
// nested in another one ahead of it. Marks substitute in the file, in
// every const for region (a chain inside a const for hoists into its
// region copy), and in later moves; finalizeConstFor then composes the
// regions with the copies inside, so this runs before it.
func (fl *fileLower) resolveChainMoves() {
	for i, m := range fl.moves {
		out := fl.composeMove(m)
		subst := func(list []splice) {
			for j := range list {
				t := substNul(otext{s: list[j].text, chunks: list[j].chunks}, func(mark string) (otext, bool) {
					if mark == m.mark {
						return out, true
					}
					return otext{}, false
				})
				list[j].text, list[j].chunks = t.s, t.chunks
			}
		}
		subst(fl.splices)
		for _, rg := range fl.regions {
			subst(rg.splices)
		}
		for _, later := range fl.moves[i+1:] {
			subst(later.inner)
		}
	}
	fl.moves = nil
}

// textOf returns the source of s with nested splices substituted,
// carrying origin: the untouched bytes keep their source offsets and
// every nested splice embeds its own chunks.
func (fl *fileLower) textOf(s span) otext {
	var inner []splice
	if m := fl.moveAbove(s); m != nil {
		var kept []splice
		kept, inner = partitionSplices(m.inner, s)
		m.inner = kept
	} else {
		inner = fl.drainInner(s)
	}
	adj := make([]splice, len(inner))
	for i, sp := range inner {
		adj[i] = sp
		adj[i].start -= s.start
		adj[i].end -= s.start
	}
	out, err := applyChunks(fl.srcMap.sliceO(s.start, s.end), adj)
	if err != nil {
		base.Fatalf("logos: %v", err)
	}
	return out
}

// srcUser returns the verbatim source of [start, end) with its origin:
// the bytes map to themselves in the original file.
func (fl *fileLower) srcUser(start, end int) otext {
	return fl.srcMap.sliceO(start, end)
}

func spanInside(sp splice, s span) bool {
	return sp.start >= s.start && sp.end <= s.end && (sp.end > sp.start || (sp.start > s.start && sp.end < s.end))
}

// chunkOffsetOf maps the source range [start, end) into a lowered text
// through the origin chunks of that text. It reports the offset only
// when one verbatim chunk covers the whole range: a chunk boundary
// inside the range means lowered bytes stand where source stood.
func chunkOffsetOf(chunks []chunk, start, end int) (int, bool) {
	for _, c := range chunks {
		if c.orig <= start && end <= c.orig+c.n {
			return c.out + start - c.orig, true
		}
	}
	return 0, false
}

// origRangeOf maps the working-buffer range [start, end) back to its
// source range through the file origin chunks. Copies of one const for
// body share the source range from different buffer ranges, so a frozen
// operand inside an unrolled copy maps to the source its lowered copies
// derive from. Const-for-substituted bytes are chunkless, so the range
// may span a gap, and an endpoint may land inside one: a start in a gap
// maps to the source the gap's substitution began at, an end to where it
// stopped, so an operand that begins or ends with generated text keeps a
// source range that covers the substituted source.
func (fl *fileLower) origRangeOf(start, end int) (int, int, bool) {
	if end <= start {
		return 0, 0, false
	}
	oS := -1
	oE := -1
	for i, c := range fl.srcMap.chunks {
		if c.out <= start && start < c.out+c.n {
			oS = c.orig + start - c.out
		}
		if oS < 0 && start < c.out && i > 0 {
			oS = fl.srcMap.chunks[i-1].orig + fl.srcMap.chunks[i-1].n
		}
		if c.out < end && end <= c.out+c.n {
			oE = c.orig + end - c.out
		}
		if oE < 0 && end <= c.out && i > 0 {
			oE = c.orig
		}
		if oS >= 0 && oE >= 0 {
			break
		}
	}
	if oS < 0 || oE < 0 || oE < oS {
		return 0, 0, false
	}
	return oS, oE, true
}

// loweredSpanOf maps the source range [oStart, oEnd) to the output span
// covering it in a lowered text. The span includes lowered bytes inserted
// between the range source bytes, so replacing the whole span drops the
// duplicate evaluation at the store site.
func loweredSpanOf(chunks []chunk, oStart, oEnd int) (int, int, bool) {
	if oEnd <= oStart {
		return 0, 0, false
	}
	sOut := -1
	eOut := -1
	for _, c := range chunks {
		if sOut < 0 && c.orig <= oStart && oStart < c.orig+c.n {
			sOut = c.out + oStart - c.orig
		}
		if c.orig < oEnd && oEnd <= c.orig+c.n {
			eOut = c.out + oEnd - c.orig
		}
		if sOut >= 0 && eOut >= 0 {
			break
		}
	}
	if sOut < 0 || eOut < 0 || eOut < sOut {
		return 0, 0, false
	}
	return sOut, eOut, true
}

// loweredAt maps the working-buffer range [sStart, sEnd) into a lowered
// text holding its source. The fast path covers a verbatim chunk; the
// span path covers a frozen operand split by an earlier lowering.
func (fl *fileLower) loweredAt(chunks []chunk, sStart, sEnd int) (int, int, bool) {
	oS, oE, ok := fl.origRangeOf(sStart, sEnd)
	if !ok {
		return 0, 0, false
	}
	if at, ok := chunkOffsetOf(chunks, oS, oE); ok {
		return at, at + (oE - oS), true
	}
	return loweredSpanOf(chunks, oS, oE)
}

// skipLiteral returns the index just past the string or rune literal
// starting at i, or i itself when the literal is unterminated.
func skipLiteral(text string, i int) int {
	q := text[i]
	j := i + 1
	for j < len(text) {
		c := text[j]
		if q != '`' && c == '\\' {
			j += 2
			continue
		}
		if c == q {
			return j + 1
		}
		j++
	}
	return i
}

// gapWrapExtend widens a slice computed by loweredAt inside a composed
// lowered text so the generated wrappers that enclose the operand stay
// part of it: an opening run like `any(` immediately before the slice
// and a closing run like `.(caseT)` immediately after are chunkless, so
// slicing between the operand's first and last verbatim bytes drops the
// opener while retaining the close. An endpoint strictly inside a
// verbatim chunk never extends.
func gapWrapExtend(chunks []chunk, text string, s, e int) (int, int) {
	inChunk := func(pos int) bool {
		for _, c := range chunks {
			if c.out < pos && pos < c.out+c.n {
				return true
			}
		}
		return false
	}
	if !inChunk(e) {
		hi := len(text)
		for _, c := range chunks {
			if c.out >= e && c.out < hi {
				hi = c.out
			}
		}
		for e < hi {
			b := text[e]
			switch {
			case b == ')' || b == '(' || b == ']' || b == '}' || b == '.':
				e++
			case 'a' <= b && b <= 'z' || 'A' <= b && b <= 'Z' || '0' <= b && b <= '9' || b == '_':
				e++
			case b == '"' || b == '\'' || b == '`':
				ne := skipLiteral(text, e)
				if ne == e {
					return s, e
				}
				e = ne
			default:
				return s, e
			}
		}
	}
	if s > 0 && !inChunk(s) && text[s-1] == '(' {
		lo := 0
		for _, c := range chunks {
			if c.out+c.n <= s && c.out+c.n > lo {
				lo = c.out + c.n
			}
		}
		// The opener's matching close must live inside the widened slice;
		// otherwise the wrap belongs to more than this operand and pulling
		// the opener in leaves the close behind.
		depth, bal := 0, true
		for i := lo; i < e; i++ {
			switch text[i] {
			case '(':
				depth++
			case ')':
				depth--
				if depth < 0 {
					bal = false
				}
			case '"', '\'', '`':
				ni := skipLiteral(text, i)
				if ni > i {
					i = ni - 1
				}
			case '/':
				// A quote inside a comment ("don't") would otherwise
				// start a fake literal that swallows a real opener and
				// leaves its close to drive depth negative.
				ni := commentEnd([]byte(text), i)
				if ni > i {
					i = ni - 1
				}
			}
			if !bal {
				break
			}
		}
		if bal && depth == 0 {
			s = lo
		}
	}
	return s, e
}

func partitionSplices(list []splice, s span) (kept, inner []splice) {
	kept = list[:0]
	for _, sp := range list {
		if spanInside(sp, s) {
			inner = append(inner, sp)
		} else {
			kept = append(kept, sp)
		}
	}
	return kept, inner
}

func (fl *fileLower) drainInner(s span) []splice {
	if r := fl.regionAt(s.start, s.end); r != nil {
		kept, inner := partitionSplices(r.splices, s)
		r.splices = kept
		return inner
	}
	kept := fl.splices[:0]
	var inner []splice
	for _, sp := range fl.splices {
		switch {
		case sp.host != nil && spanInside(sp, s):
			t := fl.retireHost(sp.host)
			inner = append(inner, splice{start: sp.start, end: sp.end, text: t.s, chunks: t.chunks, owner: sp.owner, placement: sp.placement})
		case sp.host != nil && hostOverlaps(sp, s):
			cutsHost(sp, s)
		case sp.host == nil && spanInside(sp, s):
			inner = append(inner, sp)
		default:
			kept = append(kept, sp)
		}
	}
	fl.splices = kept
	return inner
}

func hostOverlaps(sp splice, s span) bool {
	return sp.start < s.end && s.start < sp.end
}

func cutsHost(sp splice, s span) {
	base.Fatalf("logos: span [%d,%d) cuts the const for expansion at [%d,%d)", s.start, s.end, sp.start, sp.end)
}

func (fl *fileLower) dropInner(s span) []splice {
	if r := fl.regionAt(s.start, s.end); r != nil {
		kept, inner := partitionSplices(r.splices, s)
		r.splices = kept
		return inner
	}
	kept := fl.splices[:0]
	var inner []splice
	for _, sp := range fl.splices {
		switch {
		case sp.host != nil && spanInside(sp, s):
			sp.host.retired = true
		case sp.host != nil && hostOverlaps(sp, s):
			cutsHost(sp, s)
		case sp.host == nil && spanInside(sp, s):
			inner = append(inner, sp)
		default:
			kept = append(kept, sp)
		}
	}
	fl.splices = kept
	return inner
}

// newSite registers one package-level trace site and returns its spelling.
func (fl *fileLower) newSite(pos syntax.Pos, line uint) string {
	if r := fl.regionFor(pos); r != nil {
		line = r.owner.Line()
	}
	name := fmt.Sprintf("_logos_site%d", fl.pkg.siteSeq)
	fl.pkg.siteSeq++
	node := nameOf(pos, name)
	base, ln := siteDisplay(pos, fl.baseName, line)
	fl.siteDecls = append(fl.siteDecls, siteDecl(pos, node, base, ln))
	fl.needRT = true
	return name
}

// lowerFile lowers every function body of one file.
func (fl *fileLower) lowerFile(src []byte) []Edit {
	fl.eraseConstForUnions()
	fl.lowerStructDefaults()
	fl.scanRodataMarkers() // hand-written //logos:rodata lines.
	fl.lowerZeroCopy()     // zero-copy string/bytes conversions.
	fl.enrollLoweredConstMaps()
	fl.lowerCTFE()
	fl.lowerConstMapRanges()
	fl.eraseConstViews()  // erase const views and bound recorded slices; also erases readonly interface `const` qualifiers.
	fl.lowerConstSlices() // []C arguments to `const []I` parameters convert through rt.CovSlice.
	fl.lowerPlatform()    // MustNonNil wraps for platform-pointer stores.
	fl.hoistTryInits()    // switch-expression try inits out of IIFE closures.
	fl.lowerUnions()      // switch expressions and struct assertions.
	fl.lowerOptions()     // single-value map reads and ?? over them.
	fl.lowerViewAs()      // comptime.ViewAs calls to the rt helper.
	fl.lowerSpreads()     // `..src` spread elements.
	fl.lowerChains()      // collection chains fused into loops.
	fl.lowerMakeLen()     // products in make lengths to MulLen; sets needRT before the import; runs before func-lower so its splices predate caseBody text copies.
	for _, decl := range fl.file.DeclList {
		fn, ok := decl.(*syntax.FuncDecl)
		if ok && fn.Body != nil {
			newFuncLower(fl, fn.Type, fl.cfFuncSig(fn), fn.Body).run()
			continue
		}
		scanForLiterals(fl, decl)
	}
	fl.insertLocalCaseAliases() // captures requested during const-switch body lowering reach the AST.
	fl.endComptime()            // comptime import and erased-package imports, after pruning removed the dead branches.
	fl.lowerSimd()              // array operators and reductions to IIFEs.
	fl.lowerTuples()            // tuples to structs, pack/unpack.
	fl.lowerLambdas()           // lambdas to function literals.
	fl.lowerProperties()        // property accessors, selector lowering, prop facts.
	fl.lowerFreezes()

	fl.lowerStaticJSON() // generated MarshalJSON and UnmarshalJSON; sets needRT and needJSON before the imports.
	fl.flushTypeImports()
	fl.addSiteSplice()
	for _, decl := range fl.siteDecls {
		fl.file.DeclList = append(fl.file.DeclList, decl)
	}
	fl.file.DeclList = append(fl.file.DeclList, fl.constDecls...) // generated const map code.
	if fl.constText != "" {
		fl.add(fl.orig, fl.orig, fl.constText)
	}
	fl.lowerAddrFresh() // `&expr` to new(expr).
	fl.emitRodata()     // read-only vars, after every pass that creates them.
	fl.lowerInterp()    // interpolated strings (last: whole-span text drains inner splices).
	fl.resolveGroupClosureText()
	fl.resolveChainMoves() // copies of moved chain operands, after every edit inside them.
	fl.finalizeConstFor()
	fl.remapRegions()
	fl.finishConstMapEjectText()
	native := fl.cfDemoteImportsUnusedByGenerated()
	var edits []Edit
	if len(fl.splices) > 0 {
		edits = editsOf(src, fl.base, fl.splices)
	}
	if fl.needRT || fl.needRTText || fl.interpNeedUnsafe || fl.needSimd || fl.needSimdMath || fl.needJSON || fl.needJSONText || fl.needReflect || fl.needBinary {
		edits = fl.flushLogosImports(src, edits, native)
	}
	fl.desugarCtTupleCalls() // tuple-argument comptime calls to statement temporaries, last: ejected text already holds the original shape and no later pass disturbs the anchors.
	fl.registerCfElems()     // comptime.Elem placeholders to owned-type descriptors, after every pass that may rebuild their nodes.
	for _, fill := range fl.platformFills {
		fill()
	}
	return edits
}

// genImports tracks synthesized and reused imports for one file being lowered.
type genImports struct {
	qual      map[string]string          // pkg path -> alias, monotone, never deleted
	pkgs      map[string]*types2.Package // pkg path -> package object (if known)
	used      map[string]bool            // every alias bound in this file, source and generated
	order     []string                   // pkg paths in allocation order
	caseQual  map[string]string          // pkg path -> alias for alternate unshadowed qualifiers
	caseOrder []ctEjectImport            // alternate unshadowed qualifiers in allocation order
}

type logosImportSpec struct {
	need  bool
	alias string
	path  string
	make  func(syntax.Pos) *syntax.ImportDecl
}

func (fl *fileLower) emittedQualifiers(src []byte, edits []Edit) map[string]bool {
	text, err := ApplyEdits(src, fl.base, edits)
	if err != nil {
		base.Fatalf("logos: cannot compose lowered imports: %v", err)
	}
	file, err := syntax.Parse(fl.base, bytes.NewReader(text), nil, nil, 0)
	if err != nil {
		base.Fatalf("logos: cannot parse lowered imports: %v", err)
	}
	return cfFileNamesInUse(file, nil, nil)
}

func (fl *fileLower) logosImportSpecs() []logosImportSpec {
	specs := []logosImportSpec{
		{fl.needRT || fl.needRTText, rtAlias, rtImportPath, rtImport},
		{fl.interpNeedUnsafe, interpUnsafePkg, "unsafe", interpUnsafeImport},
		{fl.interpNeedFmt, interpFmtPkg, "fmt", interpFmtImport},
		{fl.needJSON, jsonAlias, jsonImportPath, jsonImport},
		{fl.needJSONText, jsontextAlias, jsontextImportPath, jsontextImport},
		{fl.needReflect, reflectAlias, "reflect", reflectImport},
	}
	for _, item := range binaryImportTable {
		need := fl.needBinary && strings.Contains(fl.constText, item.alias+".")
		specs = append(specs, logosImportSpec{need, item.alias, item.path, item.decl})
	}
	return append(specs,
		logosImportSpec{fl.needSimd, logosSimdAlias, logosSimdPath, simdImport},
		logosImportSpec{fl.needSimdMath, logosSimdMathAlias, logosSimdMathPath, simdMathImport},
	)
}

func (fl *fileLower) getGenImports() *genImports {
	if fl.genImps != nil {
		return fl.genImps
	}
	used := map[string]bool{interpConvPkg: true}
	for _, spec := range fl.logosImportSpecs() {
		used[spec.alias] = true
	}
	for _, name := range fl.importNames() {
		if name != "" {
			used[name] = true
		}
	}
	fl.genImps = &genImports{
		qual: make(map[string]string),
		pkgs: make(map[string]*types2.Package),
		used: used,
	}
	return fl.genImps
}

func (fl *fileLower) flushLogosImports(src []byte, edits []Edit, native map[string]bool) []Edit {
	emitted := native
	if base.LogosEject != "" && fl.ejectSites != nil && base.Errors() == 0 {
		emitted = fl.emittedQualifiers(src, edits)
	}
	var decls []syntax.Decl
	var text strings.Builder
	for _, spec := range fl.logosImportSpecs() {
		if !spec.need {
			continue
		}
		live := emitted[spec.alias] || spec.path == rtImportPath && fl.needRTText
		if live {
			fmt.Fprintf(&text, "\n\nimport %s %q", spec.alias, spec.path)
		}
		if !native[spec.alias] {
			continue
		}
		decl := spec.make(fl.file.Pos())
		decls = append(decls, decl)
		if !live {
			hideEjectImport(decl)
		}
	}
	insertAt := 0
	for i, decl := range fl.file.DeclList {
		if _, ok := decl.(*syntax.ImportDecl); !ok {
			break
		}
		insertAt = i + 1
	}
	fl.file.DeclList = slices.Insert(fl.file.DeclList, insertAt, decls...)
	if text.Len() == 0 {
		return edits
	}
	pos := fl.file.PkgName.Pos()
	at := syntax.MakePos(fl.base, pos.Line(), pos.Col()+uint(len(fl.file.PkgName.Value)))
	fl.changed = true
	return append(edits, Edit{Start: at, End: at, Text: text.String()})
}

func (fl *fileLower) addSiteSplice() {
	if len(fl.siteDecls) > 0 {
		text := "\n\n"
		for i, decl := range fl.siteDecls {
			if i > 0 {
				text += "\n"
			}
			text += "var " + decl.NameList[0].Value + " = " + rtAlias + ".Site{" + siteText(decl) + "}\n"
		}
		fl.add(fl.orig, fl.orig, text)
	}
}

// siteText spells the keyed elements of a Site literal for ejected text.
func siteText(decl *syntax.VarDecl) string {
	lit, _ := decl.Values.(*syntax.CompositeLit)
	var file, ln string
	for _, e := range lit.ElemList {
		kv, ok := e.(*syntax.KeyValueExpr)
		if !ok {
			continue
		}
		key, _ := kv.Key.(*syntax.Name)
		val, _ := kv.Value.(*syntax.BasicLit)
		switch key.Value {
		case "File":
			file = "File: " + val.Value
		case "Line":
			ln = "Line: " + val.Value
		}
	}
	return file + ", " + ln
}

// scanForLiterals lowers the function literals under root, skipping none.
// Lowered literals are pruned so their bodies are visited exactly once.
func scanForLiterals(fl *fileLower, root syntax.Node) {
	if root == nil {
		return
	}
	syntax.Inspect(root, func(n syntax.Node) bool {
		lit, ok := n.(*syntax.FuncLit)
		if !ok {
			return true
		}
		if fl.groupDone[lit] { // group closures lower eagerly.
			return false
		}
		if fl.groupClosurePending(lit) {
			return false
		}
		newFuncLower(fl, lit.Type, fl.cfLitSig(lit), lit.Body).run()
		return false
	})
}

// resultSpec describes one function result.
type resultSpec struct {
	field    *syntax.Field
	name     *syntax.Name
	typ      types2.Type
	typeExpr syntax.Expr
	isErr    bool
}

type hoistedVar struct {
	name   string
	native syntax.Expr
	eject  string
}

// cswName mints a const-switch lowering name unique within the file: a const
// switch inside a function literal gets a fresh funcLower, so a per-function
// counter would reuse an enclosing case's alias.
func (fl *fileLower) cswName(prefix string) string {
	fl.cswAlias++
	return fmt.Sprintf("_logos_%s%d", prefix, fl.cswAlias)
}

// funcLower carries the state of lowering one function body.
type funcLower struct {
	fl               *fileLower
	ft               *syntax.FuncType
	body             *syntax.BlockStmt
	specs            []resultSpec
	ctYield          *ctYieldFrame
	errName          string
	hasDeferTry      bool
	hasErrdefer      bool
	hasScopeDefer    bool
	okName           string
	unwindFlag       string // return flag of the errdefer frame that defers this literal; see armDeferredLiterals.
	errSeq           int
	funSeq           int
	argSeq           int
	tmpSeq           int
	scopeSeq         int
	groupSeq         int          // group temporary counter.
	groupStack       []groupFrame // group frames under lowering.
	elementFrame     bool
	scopeParents     map[syntax.Node]syntax.Node
	scopeLabels      map[string]*syntax.LabeledStmt
	scopeDeferLabels map[string]int
	scopeCtxs        []*scopeDeferCtx
	groupCtxs        map[syntax.Node]*scopeDeferCtx
	scopeHoists      []string
	hoisted          []hoistedVar
	hoistSubs        []hoistSub
	label            *syntax.LabeledStmt
	yieldSpellings   []string // non-nil when lowerYield wrapped the body: the element spellings of the yield callback.
}

func (fl *fileLower) resultSpecs(ft *syntax.FuncType, sig *types2.Signature) []resultSpec {
	n := len(ft.ResultList)
	specs := make([]resultSpec, n)
	for i, field := range ft.ResultList {
		typ := fl.pkg.info.TypeOf(field.Type)
		if sig != nil {
			typ = sig.Results().At(i).Type()
		}
		specs[i] = resultSpec{field: field, name: field.Name, typ: typ, typeExpr: field.Type, isErr: i == n-1}
	}
	return specs
}

// newFuncLower builds the lowering state of one function body.
func newFuncLower(fl *fileLower, ft *syntax.FuncType, sig *types2.Signature, body *syntax.BlockStmt) *funcLower {
	if fc, ok := fl.funcs[body]; ok {
		return fc
	}
	fc := &funcLower{fl: fl, ft: ft, body: body, specs: fl.resultSpecs(ft, sig)}
	if fl.funcs == nil {
		fl.funcs = make(map[*syntax.BlockStmt]*funcLower)
	}
	fl.funcs[body] = fc
	if n := len(fc.specs); n > 0 {
		fc.errName = namedValue(fc.specs[n-1].name)
	}
	return fc
}

// namedValue returns the spelling of a result name.
func namedValue(name *syntax.Name) string {
	if name == nil {
		return ""
	}
	return name.Value
}

// run prepares and lowers one function body.
func (fc *funcLower) run() {
	defer fc.groupClosureOwner()()
	fc.lower()
	fc.flushHoists()
}

func (fc *funcLower) lower() {
	fc.lowerYield()
	fc.detectCleanups()
	if fc.hasDeferTry || fc.hasErrdefer || fc.hasScopeDefer {
		fc.ensureNamed()
	}
	if fc.hasErrdefer {
		fc.armOkFlag()
		fc.armDeferredLiterals()
	}
	fc.lowerConstIf()
	fc.lowerScopeDefers()
	fc.unwindFlag = fc.fl.unwindFlags[fc.body]
	exits := endsInReturn(fc.body.List)
	fc.body.List = fc.lowerList(fc.body.List)
	fc.armUnwindText(exits)
}

// detectCleanups records whether the body holds a defer? or an errdefer
// outside nested function literals and lambdas.
func (fc *funcLower) detectCleanups() {
	fc.hasDeferTry, fc.hasErrdefer, fc.hasScopeDefer = cleanupsIn(fc.body)
}

func cleanupsIn(body *syntax.BlockStmt) (deferTry, errdefer, scopeDefer bool) {
	syntax.Inspect(body, func(n syntax.Node) bool {
		switch n := n.(type) {
		case *syntax.FuncLit:
			return n.Body == body
		case *syntax.GroupChild:
			return n.Body == body
		case *syntax.LambdaExpr:
			return false
		case *syntax.CallStmt:
			if n.Tok == syntax.Defer {
				if _, ok := syntax.Unparen(n.Call).(*syntax.TryExpr); ok {
					deferTry = true
				}
			}
		case *syntax.ErrdeferStmt:
			errdefer = true
		case *syntax.ScopeDeferStmt:
			scopeDefer = true
		}
		return true
	})
	return
}

// ensureNamed gives every result an assignable name when a defer? or an
// errdefer must reference the error result.
func (fc *funcLower) ensureNamed() {
	if len(fc.specs) == 0 {
		return
	}
	count := 0
	for i := range fc.specs {
		sp := &fc.specs[i]
		if sp.name != nil && sp.name.Value != "_" {
			continue
		}
		spelling := "_logos_err"
		if !sp.isErr {
			spelling = fmt.Sprintf("_logos_r%d", count)
			count++
		}
		fc.renameResult(sp, spelling)
	}
	fc.errName = namedValue(fc.specs[len(fc.specs)-1].name)
}

// renameResult assigns a synthetic name to one result in the tree and text.
func (fc *funcLower) renameResult(sp *resultSpec, spelling string) {
	pos := sp.typeExpr.Pos()
	if sp.name != nil {
		off := fc.fl.off(sp.name.Pos())
		sp.name.Value = spelling
		fc.fl.add(off, off+1, spelling)
		return
	}
	sp.name = nameOf(pos, spelling)
	sp.field.Name = sp.name
	typeOff := fc.resultTypeHead(sp.typeExpr)
	if len(fc.specs) > 1 || openParenBefore(fc.fl.src, typeOff) {
		fc.fl.addFirst(typeOff, spelling+" ")
		return
	}
	braceOff := fc.fl.off(fc.body.Pos())
	fc.fl.addFirst(typeOff, "("+spelling+" ")
	fc.fl.add(braceOff, braceOff, ") ")
}

// resultTypeHead returns the offset of the first byte of a result type.
// An option type T? has its position at the question mark, and so does
// the rt.Option[T] expression it lowers to, so the head of either is the
// head of its element, where the option wrapper text also starts; the
// name is inserted first there and so precedes the wrapper.
func (fc *funcLower) resultTypeHead(e syntax.Expr) int {
	switch t := syntax.Unparen(e).(type) {
	case *syntax.OptionType:
		return fc.fl.optTypeHead(t.Elem)
	case *syntax.IndexExpr:
		if isRTOption(t.X) {
			return fc.fl.optTypeHead(t.Index)
		}
	}
	return fc.fl.off(leftmostOf(e))
}

// isRTOption reports whether e is the selector rt.Option that an option
// type lowers to.
func isRTOption(e syntax.Expr) bool {
	sel, ok := e.(*syntax.SelectorExpr)
	if !ok || sel.Sel.Value != "Option" {
		return false
	}
	pkg, ok := sel.X.(*syntax.Name)
	return ok && pkg.Value == rtAlias
}

// openParenBefore reports whether the previous token before off is "(".
func openParenBefore(src []byte, off int) bool {
	for i := off - 1; i >= 0; i-- {
		switch src[i] {
		case ' ', '\t', '\n', '\r':
			continue
		case '(':
			return true
		}
		return false
	}
	return false
}

func (fc *funcLower) armOkFlag() {
	fc.okName = "_logos_ok"
	fc.hoistTemp(fc.okName, nameOf(fc.body.Pos(), "bool"), "bool")
}

func (fc *funcLower) hoistTemp(name string, native syntax.Expr, eject string) {
	if slices.ContainsFunc(fc.hoisted, func(h hoistedVar) bool { return h.name == name }) {
		return
	}
	fc.hoisted = append(fc.hoisted, hoistedVar{name: name, native: native, eject: eject})
}

func (fc *funcLower) prependHoists() string {
	pos := fc.body.Pos()
	decls := make([]syntax.Stmt, 0, len(fc.hoisted))
	var text strings.Builder
	for _, h := range fc.hoisted {
		decls = append(decls, typedVarDecl(pos, nameOf(pos, h.name), h.native))
		text.WriteString(" var " + h.name + " " + h.eject + ";")
	}
	fc.body.List = append(decls, fc.body.List...)
	return text.String()
}

func (fc *funcLower) flushHoists() {
	if len(fc.hoisted) == 0 {
		return
	}
	braceOff := fc.fl.off(fc.body.Pos())
	fc.fl.add(braceOff+1, braceOff+1, fc.prependHoists())
}

// rejectSurvivors reports any loGo/s node that lowering failed to remove.
func rejectSurvivors(file *syntax.File) {
	syntax.Inspect(file, func(n syntax.Node) bool {
		switch n.(type) {
		case *syntax.TryExpr, *syntax.ErrdeferStmt, *syntax.SwitchExpr, *syntax.ArmClause, *syntax.AssertedStruct,
			*syntax.OptionType, *syntax.CoalesceExpr, *syntax.OptSelectExpr, *syntax.ConstType, *syntax.ConstFuncDecl,
			*syntax.YieldStmt, *syntax.ScopeDeferStmt, *syntax.FieldDefault, *syntax.SpreadExpr, *syntax.InterpExpr,
			*syntax.TupleType, *syntax.TupleLit, *syntax.LambdaExpr, *syntax.ConstIfStmt, *syntax.ConstSwitchStmt,
			*syntax.ConstForStmt, *syntax.FieldProjExpr, *syntax.GroupStmt, *syntax.GroupChild:
			base.Fatalf("logos: %T survived lowering at %s", n, n.Pos().String())
		}
		return true
	})
}
