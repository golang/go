// Copyright 2011 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// This file implements the Check function, which drives type-checking.

package types2

import (
	"cmd/compile/internal/syntax"
	"fmt"
	"go/constant"
	. "internal/types/errors"
	"os"
)

// nopos indicates an unknown position
var nopos syntax.Pos

// debugging/development support
const debug = false // leave on during development

// position tracing for panics during type checking
const tracePos = true

// exprInfo stores information about an untyped expression.
type exprInfo struct {
	isLhs bool // expression is lhs operand of a shift with delayed type-check
	mode  operandMode
	typ   *Basic
	val   constant.Value // constant value; or nil (if not a constant)
}

// An environment represents the environment within which an object is
// type-checked.
type environment struct {
	decl             *declInfo                 // package-level declaration whose init expression/function body is checked
	scope            *Scope                    // top-most scope for lookups
	version          goVersion                 // current accepted language version; changes across files
	iota             constant.Value            // value of iota in a constant declaration; nil otherwise
	errpos           syntax.Pos                // if valid, identifier position of a constant with inherited initializer
	inTParamList     bool                      // set if inside a type parameter list
	sig              *Signature                // function signature if inside a function; nil otherwise
	isPanic          map[*syntax.CallExpr]bool // set of panic call expressions (used for termination check)
	hasLabel         bool                      // set if a function makes use of labels (only ~1% of functions); unused outside functions
	hasCallOrRecv    bool                      // set if an expression contains a function call or channel receive operation
	chainRets        *chainReturnState
	logosFlowTargets []*logosFlowTarget
}

// lookupScope looks up name in the current environment and if an object
// is found it returns the scope containing the object and the object.
// Otherwise it returns (nil, nil).
//
// Note that obj.Parent() may be different from the returned scope if the
// object was inserted into the scope and already had a parent at that
// time (see Scope.Insert). This can only happen for dot-imported objects
// whose parent is the scope of the package that exported them.
func (env *environment) lookupScope(name string) (*Scope, Object) {
	for s := env.scope; s != nil; s = s.parent {
		if obj := s.Lookup(name); obj != nil {
			return s, obj
		}
	}
	return nil, nil
}

// lookup is like lookupScope but it only returns the object (or nil).
func (env *environment) lookup(name string) Object {
	_, obj := env.lookupScope(name)
	return obj
}

// An importKey identifies an imported package by import path and source directory
// (directory containing the file containing the import). In practice, the directory
// may always be the same, or may not matter. Given an (import path, directory), an
// importer must always return the same package (but given two different import paths,
// an importer may still return the same package by mapping them to the same package
// paths).
type importKey struct {
	path, dir string
}

// A dotImportKey describes a dot-imported object in the given scope.
type dotImportKey struct {
	scope *Scope
	name  string
}

// An action describes a (delayed) action.
type action struct {
	version goVersion   // applicable language version
	f       func()      // action to be executed
	desc    *actionDesc // action description; may be nil, requires debug to be set
}

// If debug is set, describef sets a printf-formatted description for action a.
// Otherwise, it is a no-op.
func (a *action) describef(pos poser, format string, args ...any) {
	if debug {
		a.desc = &actionDesc{pos, format, args}
	}
}

// An actionDesc provides information on an action.
// For debugging only.
type actionDesc struct {
	pos    poser
	format string
	args   []any
}

// A Checker maintains the state of the type checker.
// It must be created with NewChecker.
type Checker struct {
	// package information
	// (initialized by NewChecker, valid for the life-time of checker)
	conf *Config
	ctxt *Context // context for de-duplicating instances
	pkg  *Package
	*Info
	nextID            uint64                                // unique Id for type parameters (first valid Id is 1)
	objMap            map[Object]*declInfo                  // maps package-level objects and (non-interface) methods to declaration info
	objList           []Object                              // source-ordered keys of objMap
	logosBodies       map[string]*syntax.FuncDecl           // logos M5-S2: plain function bodies by path+"\x00"+object for transitive const evaluation
	logosConstSyntax  map[*syntax.FuncDecl]bool             // logos M5-S2: inner FuncDecls declared through `const func`
	logosMemoized     map[syntax.Expr]ctfeMemo              // logos M5-S2: one const evaluation per initializer
	logosConstFnUnits map[string]*logosConstFnUnit          // logos constfn: parsed imported constfn records by path+"\x00"+object
	logosConstFnBases map[*syntax.PosBase]*logosConstFnUnit // logos constfn: defining-context lookup by record file base
	logosConstFnBusy  map[string]bool                       // logos constfn: in-progress admission by path+"\x00"+object
	impMap            map[importKey]*Package                // maps (import path, source directory) to (complete or fake) package
	// see TODO in validtype.go
	// valids  instanceLookup      // valid *Named (incl. instantiated) types per the validType check

	// pkgPathMap maps package names to the set of distinct import paths we've
	// seen for that name, anywhere in the import graph. It is used for
	// disambiguating package names in error messages.
	//
	// pkgPathMap is allocated lazily, so that we don't pay the price of building
	// it on the happy path. seenPkgMap tracks the packages that we've already
	// walked.
	pkgPathMap map[string]map[string]bool
	seenPkgMap map[*Package]bool

	// information collected during type-checking of a set of package files
	// (initialized by Files, valid only for the duration of check.Files;
	// maps and lists are allocated on demand)
	files         []*syntax.File             // list of package files
	versions      map[*syntax.PosBase]string // maps files to version strings (each file has an entry); shared with Info.FileVersions if present; may be unaltered Config.GoVersion
	imports       []*PkgName                 // list of imported packages
	dotImportMap  map[dotImportKey]*PkgName  // maps dot-imported objects to the package they were dot-imported through
	brokenAliases map[*TypeName]bool         // set of aliases with broken (not yet determined) types
	unionTypeSets map[*Union]*_TypeSet       // computed type sets for union types
	usedVars      map[*Var]bool              // set of used variables
	usedPkgNames  map[*PkgName]bool          // set of used package names
	mono          monoGraph                  // graph for detecting non-monomorphizable instantiation loops

	firstErr            error                         // first error encountered
	logosConforms       map[*Named][]Type             // logos M4-S1 hook: explicit `: I` property-interface conformances per struct
	logosPropSel        map[*syntax.SelectorExpr]bool // logos M4-S1 hook: property selectors typed through a property interface
	logosNarrow         map[*Var]int                  // logos M3-S4 hook: active non-nil narrowings per variable (refcount)
	logosNarrowStack    [][]*Var                      // logos M3-S4 hook: scoped narrowing push frames
	logosCondition      *logosCondition
	logosPreparedRecv   *operand
	logosInPlace        map[*syntax.LambdaExpr]bool
	logosEFBody         *syntax.BlockStmt
	logosEFResults      []*Var
	logosDisqual        []LogosNarrowFrame              // logos M3-S4 hook: per-function disqualified names
	logosLHS            []*Var                          // logos M3-S4 hook: assignment-target suppression stack
	logosCurStmt        syntax.Stmt                     // logos M3-S4 hook: innermost enclosing statement for joint-use scan
	logosAssertDecls    map[*Signature]*logosAssertDecl // logos hook: per-declaration generic assertion effects (T-201 Qual)
	logosAssertRoots    []logosAssertRoot               // logos hook: package-level instantiations to validate at package end
	logosFuncSigs       []*Signature                    // logos hook: enclosing function signature stack (funcBody)
	logosDerivedVar     map[*Var]bool                   // logos M3-S5 hook: inferred vars holding Go-derived values.
	logosDerivedExpr    map[syntax.Expr]bool            // logos M3-S5 hook: synthetic tuple dummies from Go/generic calls.
	logosTupleSources   map[syntax.Expr]logosTupleSource
	logosPlatformVar    map[*Var]bool        // logos M3-S5 hook: inferred vars holding platform pointers from generic calls (may be nil, not Go memory).
	logosPlatformExpr   map[syntax.Expr]bool // logos M3-S5 hook: synthetic tuple dummies holding platform pointers from generic calls.
	logosGoCall         []bool               // logos M3-S5 hook: Go-callee argument scope stack.
	logosGenericCall    []logosGenericScope  // logos M3-S5 hook: generic-callee argument scope stack.
	logosGoStore        []bool               // logos M3-S5 hook: assignment-LHS Go-location suppression stack.
	logosCSwitch        []logosIfaceCase     // logos M7-S4 hook: active interface-case stack for `const switch`.
	logosReturnProof    *[]logosReturnStep
	logosUnionFixed     map[Object]bool
	logosGroup          []logosGroupFrame       // logos M8-S2 hook: lexical go-group nesting per function.
	logosFieldVars      map[*Var]*LogosConstFor // logos M7-S2 hook: const-for field variables.
	logosIndexVars      map[*Var]bool
	logosLiteralMethod  literalMethod
	logosRegionLit      map[*syntax.FuncLit]bool       // logos M18-S7 hook: literals capturing a region value.
	logosRegionVar      map[*Var]bool                  // logos M18-S7 hook: locals holding such literals.
	logosFieldPend      map[*syntax.Name]*Var          // logos M7-S2 hook: bare field-variable uses awaiting consumption.
	logosFieldBind      *logosFieldBinding             // logos M7-S2 hook: per-iteration field meaning over concrete structs.
	logosFieldBound     map[syntax.Expr]bool           // logos M7-S2 hook: f.Type exprs resolved to a concrete field type.
	logosFieldTypeOwner map[syntax.Expr]*LogosConstFor // logos M7-S2 hook: unbound f.Type exprs and the const for that owns them.
	logosFieldNarrow    map[*LogosConstFor]Type        // logos M7-S2 hook: field type narrowed by the const-switch case under check.
	logosConstForBudget int
	logosConstForDepth  int
	logosLambdaPending  map[*syntax.LambdaExpr]bool
	logosComptimeCallee map[*syntax.SelectorExpr]bool
	logosPred           logosPredState // logos M7-S3 hook: `const if` condition context for comptime predicates.
	logosDeclInfo       *Info
	logosCtDeclCheck    bool // logos comptime instantiation: true while a comptime generic declaration itself is being checked.
	logosCtTParamDecl   bool // logos comptime instantiation: true while any generic declaration is being checked.
	logosCtForwarding   bool
	logosTypeOfDeferred map[syntax.Expr]bool // logos comptime instantiation: TypeOf calls whose argument is still a type parameter.
	logosCtSubst        map[*TypeParam]Type  // logos comptime instantiation: substitution for the running analysis.
	logosCtFuncDecl     *syntax.FuncDecl     // logos comptime instantiation: cloned declaration of the running instance check, for Error liveness.
	logosCtAbstract     map[Object]Type
	logosCtPos          []syntax.Pos       // logos comptime instantiation: call site of the current exact body check.
	logosCtNotes        []syntax.Pos       // logos comptime instantiation: parent positions for instantiated-here notes; visit pushes parent, analyze pushes instance site.
	logosCtChain        []int              // logos comptime instantiation: body-node frame per active instance; const-for iterations accrue to the top frame.
	logosCtKeys         []string           // logos comptime instantiation: instance key per active analysis frame; visit pops each key when its instance completes.
	logosCtCharge       map[string]int     // logos comptime instantiation: completed instances map to their own charge plus their maximum descendant chain, so cache hits validate the same budget.
	logosCtIfaceSites   []logosCtIfaceSite // logos comptime instantiation: interface formations to recheck in drain when generics are known.
	logosCtAssertions   logosCtAssertionChecks
	logosCtLocalDefs    map[*syntax.Name]*TypeName
	logosTypeOfFact     map[syntax.Expr]Type     // logos comptime instantiation: concrete types of comptime.TypeOf calls.
	logosUnknownCache   map[Type]bool            // logos comptime instantiation: completed unknown-type query results.
	methods             map[*TypeName][]*Func    // maps package scope type names to associated non-blank (non-interface) methods
	untyped             map[syntax.Expr]exprInfo // map of expressions without final type
	delayed             []action                 // stack of delayed action segments; segments are processed in FIFO order
	objPath             []Object                 // path of object dependencies during type-checking (for cycle reporting)
	objPathIdx          map[Object]int           // map of object to object path index during type-checking (for cycle reporting)
	cleaners            []cleaner                // list of types that may need a final cleanup at the end of type-checking

	// environment within which the current object is type-checked (valid only
	// for the duration of type-checking a specific object)
	environment
	logosCopy bool

	logosTainted      map[syntax.Pos]bool
	logosCaseBindings map[*Var]syntax.Pos
	logosLitSave      []map[*Var]int

	// debugging
	posStack []syntax.Pos // stack of source positions seen; used for panic tracing
	indent   int          // indentation for tracing
}

// addDeclDep adds the dependency edge (check.decl -> to) if check.decl exists
func (check *Checker) addDeclDep(to Object) {
	from := check.decl
	if from == nil {
		return // not in a package-level init expression
	}
	if _, found := check.objMap[to]; !found {
		return // to is not a package-level object
	}
	from.addDep(to)
}

func (check *Checker) rememberUntyped(e syntax.Expr, lhs bool, mode operandMode, typ *Basic, val constant.Value) {
	m := check.untyped
	if m == nil {
		m = make(map[syntax.Expr]exprInfo)
		check.untyped = m
	}
	m[e] = exprInfo{lhs, mode, typ, val}
}

// later pushes f on to the stack of actions that will be processed later;
// either at the end of the current statement, or in case of a local constant
// or variable declaration, before the constant or variable is in scope
// (so that f still sees the scope before any new declarations).
// later returns the pushed action so one can provide a description
// via action.describef for debugging, if desired.
func (check *Checker) later(f func()) *action {
	i := len(check.delayed)
	check.delayed = append(check.delayed, action{version: check.version, f: f})
	return &check.delayed[i]
}

// push pushes obj onto the object path and records its index in the path index map.
func (check *Checker) push(obj Object) {
	if check.objPathIdx == nil {
		check.objPathIdx = make(map[Object]int)
	}
	check.objPathIdx[obj] = len(check.objPath)
	check.objPath = append(check.objPath, obj)
}

// pop pops an object from the object path and removes it from the path index map.
func (check *Checker) pop() {
	i := len(check.objPath) - 1
	obj := check.objPath[i]
	check.objPath[i] = nil // help the garbage collector
	check.objPath = check.objPath[:i]
	delete(check.objPathIdx, obj)
}

type cleaner interface {
	cleanup()
}

// needsCleanup records objects/types that implement the cleanup method
// which will be called at the end of type-checking.
func (check *Checker) needsCleanup(c cleaner) {
	check.cleaners = append(check.cleaners, c)
}

// NewChecker returns a new Checker instance for a given package.
// Package files may be added incrementally via checker.Files.
func NewChecker(conf *Config, pkg *Package, info *Info) *Checker {
	// make sure we have a configuration
	if conf == nil {
		conf = new(Config)
	}

	// make sure we have an info struct
	if info == nil {
		info = new(Info)
		if conf.Logos {
			info.Uses = make(map[*syntax.Name]Object)
			info.Instances = make(map[*syntax.Name]Instance)
		}
	}

	// Note: clients may call NewChecker with the Unsafe package, which is
	// globally shared and must not be mutated. Therefore NewChecker must not
	// mutate *pkg.
	//
	// (previously, pkg.goVersion was mutated here: go.dev/issue/61212)

	return &Checker{
		conf:         conf,
		ctxt:         conf.Context,
		pkg:          pkg,
		Info:         info,
		objMap:       make(map[Object]*declInfo),
		impMap:       make(map[importKey]*Package),
		usedVars:     make(map[*Var]bool),
		usedPkgNames: make(map[*PkgName]bool),
	}
}

// initFiles initializes the files-specific portion of checker.
// The provided files must all belong to the same package.
func (check *Checker) initFiles(files []*syntax.File) {
	// start with a clean slate (check.Files may be called multiple times)
	// TODO(gri): what determines which fields are zeroed out here, vs at the end
	// of checkFiles?
	check.files = nil
	check.imports = nil
	check.dotImportMap = nil

	check.firstErr = nil
	check.methods = nil
	check.untyped = nil
	check.delayed = nil
	check.objPath = nil
	check.objPathIdx = nil
	check.cleaners = nil

	// We must initialize usedVars and usedPkgNames both here and in NewChecker,
	// because initFiles is not called in the CheckExpr or Eval codepaths, yet we
	// want to free this memory at the end of Files ('used' predicates are
	// only needed in the context of a given file).
	check.usedVars = make(map[*Var]bool)
	check.usedPkgNames = make(map[*PkgName]bool)

	// determine package name and collect valid files
	pkg := check.pkg
	for _, file := range files {
		switch name := file.PkgName.Value; pkg.name {
		case "":
			if name != "_" {
				pkg.name = name
			} else {
				check.error(file.PkgName, BlankPkgName, "invalid package name _")
			}
			fallthrough

		case name:
			check.files = append(check.files, file)

		default:
			check.errorf(file, MismatchedPkgName, "package %s; expected package %s", name, pkg.name)
			// ignore this file
		}
	}

	// reuse Info.FileVersions if provided
	versions := check.Info.FileVersions
	if versions == nil {
		versions = make(map[*syntax.PosBase]string)
	}
	check.versions = versions

	pkgVersion := asGoVersion(check.conf.GoVersion)
	if pkgVersion.isValid() && len(files) > 0 && pkgVersion.cmp(go_current) > 0 {
		check.errorf(files[0], TooNew, "package requires newer Go version %v (application built with %v)",
			pkgVersion, go_current)
	}

	// determine Go version for each file
	for _, file := range check.files {
		// use unaltered Config.GoVersion by default
		// (This version string may contain dot-release numbers as in go1.20.1,
		// unlike file versions which are Go language versions only, if valid.)
		v := check.conf.GoVersion

		// If the file specifies a version, use max(fileVersion, go1.21).
		if fileVersion := asGoVersion(file.GoVersion); fileVersion.isValid() {
			// Go 1.21 introduced the feature of allowing //go:build lines
			// to sometimes set the Go version in a given file. Versions Go 1.21 and later
			// can be set backwards compatibly as that was the first version
			// files with go1.21 or later build tags could be built with.
			//
			// Set the version to max(fileVersion, go1.21): That will allow a
			// downgrade to a version before go1.22, where the for loop semantics
			// change was made, while being backwards compatible with versions of
			// go before the new //go:build semantics were introduced.
			v = string(versionMax(fileVersion, go1_21))

			// Report a specific error for each tagged file that's too new.
			// (Normally the build system will have filtered files by version,
			// but clients can present arbitrary files to the type checker.)
			if fileVersion.cmp(go_current) > 0 {
				// Use position of 'package [p]' for types/types2 consistency.
				// (Ideally we would use the //build tag itself.)
				check.errorf(file.PkgName, TooNew, "file requires newer Go version %v", fileVersion)
			}
		}
		versions[file.Pos().FileBase()] = v // file.Pos().FileBase() may be nil for tests
	}
}

func versionMax(a, b goVersion) goVersion {
	if a.cmp(b) > 0 {
		return a
	}
	return b
}

// pushPos pushes pos onto the pos stack.
func (check *Checker) pushPos(pos syntax.Pos) {
	check.posStack = append(check.posStack, pos)
}

// popPos pops from the pos stack.
func (check *Checker) popPos() {
	check.posStack = check.posStack[:len(check.posStack)-1]
}

// A bailout panic is used for early termination.
type bailout struct{}

func (check *Checker) handleBailout(err *error) {
	switch p := recover().(type) {
	case nil, bailout:
		// normal return or early exit
		*err = check.firstErr
	default:
		if len(check.posStack) > 0 {
			doPrint := func(ps []syntax.Pos) {
				for i := len(ps) - 1; i >= 0; i-- {
					fmt.Fprintf(os.Stderr, "\t%v\n", ps[i])
				}
			}

			fmt.Fprintln(os.Stderr, "The following panic happened checking types near:")
			if len(check.posStack) <= 10 {
				doPrint(check.posStack)
			} else {
				// if it's long, truncate the middle; it's least likely to help
				doPrint(check.posStack[len(check.posStack)-5:])
				fmt.Fprintln(os.Stderr, "\t...")
				doPrint(check.posStack[:5])
			}
		}

		// re-panic
		panic(p)
	}
}

// Files checks the provided files as part of the checker's package.
func (check *Checker) Files(files []*syntax.File) (err error) {
	if check.pkg == Unsafe {
		// Defensive handling for Unsafe, which cannot be type checked, and must
		// not be mutated. See https://go.dev/issue/61212 for an example of where
		// Unsafe is passed to NewChecker.
		return nil
	}

	// Avoid early returns here! Nearly all errors can be
	// localized to a piece of syntax and needn't prevent
	// type-checking of the rest of the package.

	defer check.handleBailout(&err)
	check.checkFiles(files)
	return
}

// checkFiles type-checks the specified files. Errors are reported as
// a side effect, not by returning early, to ensure that well-formed
// syntax is properly type annotated even in a package containing
// errors.
func (check *Checker) checkFiles(files []*syntax.File) {
	print := func(msg string) {
		if check.conf.Trace {
			fmt.Println()
			fmt.Println(msg)
		}
	}

	if check.conf.Logos {
		check.Info.LogosImporter = check.conf.Importer // logos M7-S3 hook: comptime copies open the packages their text names.
		check.Info.LogosContext = check.context()      // logos M7-S3 hook: comptime copies share the canonical instance context.
	}

	print("== initFiles ==")
	check.initFiles(files)

	print("== collectObjects ==")
	check.collectObjects()

	print("== sortObjects ==")
	check.sortObjects()

	print("== directCycles ==")
	check.directCycles()

	print("== packageObjects ==")
	check.packageObjects()

	print("== processDelayed ==")
	check.processDelayed(0) // incl. all functions

	print("== cleanup ==")
	check.cleanup()

	print("== initOrder ==")
	check.initOrder()

	if !check.conf.DisableUnusedImportCheck {
		print("== unusedImports ==")
		check.unusedImports()
	}

	print("== recordUntyped ==")
	check.recordUntyped()

	forwards := check.logosCtForwarders()

	if check.firstErr == nil {
		check.monomorph()
		check.logosCtDrain(forwards)
	} else {
		// Upstream disables cycle reports once prior errors exist;
		// still collect the boundary silently so Logos proofs terminate.
		check.collectMonoCycle()
	}
	check.logosAssertValidateRoots() // logos T-201: concrete proofs require finite valid instantiations.

	check.pkg.goVersion = check.conf.GoVersion
	check.pkg.complete = true

	// no longer needed - release memory
	check.imports = nil
	check.dotImportMap = nil
	check.pkgPathMap = nil
	check.seenPkgMap = nil
	check.brokenAliases = nil
	check.unionTypeSets = nil
	check.usedVars = nil
	check.usedPkgNames = nil
	check.ctxt = nil

	// TODO(gri): shouldn't the cleanup above occur after the bailout?
	// TODO(gri) There's more memory we should release at this point.
}

// processDelayed processes all delayed actions pushed after top.
func (check *Checker) processDelayed(top int) {
	// If each delayed action pushes a new action, the
	// stack will continue to grow during this loop.
	// However, it is only processing functions (which
	// are processed in a delayed fashion) that may
	// add more actions (such as nested functions), so
	// this is a sufficiently bounded process.
	savedVersion := check.version
	for i := top; i < len(check.delayed); i++ {
		a := &check.delayed[i]
		if check.conf.Trace {
			if a.desc != nil {
				check.trace(a.desc.pos.Pos(), "-- "+a.desc.format, a.desc.args...)
			} else {
				check.trace(nopos, "-- delayed %p", a.f)
			}
		}
		check.version = a.version // reestablish the effective Go version captured earlier
		a.f()                     // may append to check.delayed
		if check.conf.Trace {
			fmt.Println()
		}
	}
	assert(top <= len(check.delayed)) // stack must not have shrunk
	check.delayed = check.delayed[:top]
	check.version = savedVersion
}

// cleanup runs cleanup for all collected cleaners.
func (check *Checker) cleanup() {
	// Don't use a range clause since Named.cleanup may add more cleaners.
	for i := 0; i < len(check.cleaners); i++ {
		check.cleaners[i].cleanup()
	}
	check.cleaners = nil
	check.logosAssertFinalDrain() // logos T-201 hook: enforce instantiations recorded by later cleaners (ctfe).
}

// types2-specific support for recording type information in the syntax tree.
func (check *Checker) recordTypeAndValueInSyntax(x syntax.Expr, mode operandMode, typ Type, val constant.Value) {
	if check.StoreTypesInSyntax {
		x.SetTypeInfo(LogosCtTypeAndValue(TypeAndValue{mode, typ, val}))
	}
}

// types2-specific support for recording type information in the syntax tree.
func (check *Checker) recordCommaOkTypesInSyntax(x syntax.Expr, t0, t1 Type) {
	if check.StoreTypesInSyntax {
		// Note: this loop is duplicated because the type of tv is different.
		// Above it is types2.TypeAndValue, here it is syntax.TypeAndValue.
		for {
			tv := x.GetTypeInfo()
			assert(tv.Type != nil) // should have been recorded already
			pos := x.Pos()
			tv.Type = NewTuple(
				NewParam(pos, check.pkg, "", t0),
				NewParam(pos, check.pkg, "", t1),
			)
			x.SetTypeInfo(tv)
			p, _ := x.(*syntax.ParenExpr)
			if p == nil {
				break
			}
			x = p.X
		}
	}
}

// instantiatedIdent determines the identifier of the type instantiated in expr.
// Helper function for recordInstance in recording.go.
func instantiatedIdent(expr syntax.Expr) *syntax.Name {
	var selOrIdent syntax.Expr
	switch e := expr.(type) {
	case *syntax.IndexExpr:
		selOrIdent = e.X
	case *syntax.SelectorExpr, *syntax.Name:
		selOrIdent = e
	}
	switch x := selOrIdent.(type) {
	case *syntax.Name:
		return x
	case *syntax.SelectorExpr:
		return x.Sel
	}

	// extra debugging of go.dev/issue/63933
	panic(sprintf(nil, true, "instantiated ident not found; please report: %s", expr))
}
