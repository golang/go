// Copyright 2018 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Indexed package import.
// See iexport.go for the export data format.

package exportdata

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"go/constant"
	"go/token"
	"go/types"
	"io"
	"math/big"
	"slices"
	"sort"
	"strings"
)

type intReader struct {
	*bytes.Reader
	path string
}

func (r *intReader) int64() int64 {
	i, err := binary.ReadVarint(r.Reader)
	if err != nil {
		errorf("import %q: read varint error: %v", r.path, err)
	}
	return i
}

func (r *intReader) uint64() uint64 {
	i, err := binary.ReadUvarint(r.Reader)
	if err != nil {
		errorf("import %q: read varint error: %v", r.path, err)
	}
	return i
}

// Keep this in sync with constants in iexport.go.
const (
	iexportVersionGo1_11   = 0
	iexportVersionPosCol   = 1
	iexportVersionGo1_18   = 2
	iexportVersionGenerics = 2
	// TODO(adonovan): reject versions older than this.
	iexportVersionGenericMethods = 3
	iexportVersionRationalFloats = 4 // allow float constants to be represented as multiprecision rationals
	iexportVersionShallowFlag    = 5 // header records deep/shallow mode
	iexportVersionFullPos        = 6 // both modes use posV3 and a file table, which records //line info
	iexportVersion               = iexportVersionFullPos

	iexportVersionCurrent = 6
)

type ident struct {
	pkg  *types.Package
	name string
}

const predeclReserved = 32

type itag uint64

// Tags for the encoding of float constant values
// (iexportVersionRationalFloats and later); see (*exportWriter).float.
const (
	floatTagInt   = iota // integer-valued big.Rat: mpint (untyped sizing)
	floatTagRat          // other big.Rat: numerator and denominator, each a bigInt
	floatTagFloat        // big.Float: mpfloat

	// untypedMaxBytes is the maximum magnitude size of an mpint
	// encoded with untyped sizing; see [intSize].
	untypedMaxBytes = 64
)

const (
	// Types
	definedType itag = iota
	pointerType
	sliceType
	arrayType
	chanType
	mapType
	signatureType
	structType
	interfaceType
	typeParamType
	instanceType
	unionType
	aliasType
	externalType // shallow mode only
)

// Object tags
const (
	varTag          = 'V'
	funcTag         = 'F'
	genericFuncTag  = 'G'
	constTag        = 'C'
	aliasTag        = 'A'
	genericAliasTag = 'B'
	typeParamTag    = 'P'
	typeTag         = 'T'
	genericTypeTag  = 'U'
)

// iimportCommon decodes export data (without the leading 'i' tag byte).
// See [Decode] for the contract of getPackages.
func iimportCommon(fset *token.FileSet, getPackages func([]PackageRef) ([]*types.Package, error), data []byte, path string) (_ *types.Package, err error) {
	const currentVersion = iexportVersionCurrent
	version := int64(-1)
	if !debug {
		defer func() {
			if e := recover(); e != nil {
				if version > currentVersion {
					err = fmt.Errorf("cannot import %q (%v), export data is newer version - update tool", path, e)
				} else {
					err = fmt.Errorf("internal error while importing %q (%v); please report an issue", path, e)
				}
			}
		}()
	}

	r := &intReader{bytes.NewReader(data), path}

	version = int64(r.uint64())
	switch version {
	case iexportVersionFullPos, iexportVersionShallowFlag, iexportVersionRationalFloats, iexportVersionGenericMethods, iexportVersionGo1_18, iexportVersionPosCol, iexportVersionGo1_11:
		// known version
	default:
		// unknown version
		if version > iexportVersionFullPos {
			errorf("unstable iexport format version %d, just rebuild compiler and std library", version)
		} else {
			errorf("unknown iexport format version %d", version)
		}
	}

	shallow := version >= iexportVersionShallowFlag && r.uint64() != 0

	sLen := int64(r.uint64())
	var fLen int64
	if version >= iexportVersionFullPos {
		fLen = int64(r.uint64())
	}
	dLen := int64(r.uint64())

	whence, _ := r.Seek(0, io.SeekCurrent)
	stringData := data[whence : whence+sLen]
	fileData := data[whence+sLen : whence+sLen+fLen]
	declData := data[whence+sLen+fLen : whence+sLen+fLen+dLen]
	r.Seek(sLen+fLen+dLen, io.SeekCurrent)

	p := iimporter{
		fset:    fset,
		version: int(version),
		ipath:   path,
		shallow: shallow,

		stringData:  stringData,
		stringCache: make(map[uint64]string),
		fileData:    fileData,
		pkgCache:    make(map[uint64]*types.Package),

		declData: declData,
		pkgIndex: make(map[*types.Package]map[string]uint64),
		typCache: make(map[uint64]types.Type),
		// Separate map for typeparams, keyed by their package and unique
		// name.
		tparamIndex: make(map[ident]types.Type),
	}
	if version < iexportVersionFullPos {
		p.fake = fakeFileSet{
			fset:  fset,
			files: make(map[string]*fileInfo),
		}
		defer p.fake.setLines() // set lines for files in fset
	}

	for i, pt := range predeclared() {
		p.typCache[uint64(i)] = pt
	}

	// Gather the relevant packages from the manifest.
	n := r.uint64()
	var (
		refs        = make([]PackageRef, n)
		pathOffsets = make([]uint64, n)
		nameIndexes = make([]map[string]uint64, n)
	)
	for i := range refs {
		pkgPathOff := r.uint64()
		pkgPath := p.stringAt(pkgPathOff)
		pkgName := p.stringAt(r.uint64())
		_ = r.uint64() // package height; unused by go/types

		if pkgPath == "" {
			pkgPath = path
		}
		refs[i] = PackageRef{Path: pkgPath, Name: pkgName}
		pathOffsets[i] = pkgPathOff

		// Read index for package.
		nameIndex := make(map[string]uint64)
		nSyms := r.uint64()
		// In shallow mode, only the current package (i=0) has an index.
		assert(!(shallow && i > 0 && nSyms != 0))
		for ; nSyms > 0; nSyms-- {
			name := p.stringAt(r.uint64())
			nameIndex[name] = r.uint64()
		}

		nameIndexes[i] = nameIndex
	}

	if version >= iexportVersionFullPos {
		p.fileOffset = make([]uint64, r.uint64())
		for i := range p.fileOffset {
			p.fileOffset[i] = r.uint64()
		}
		p.fileCache = make([]*token.File, len(p.fileOffset))
	}

	// Request packages all at once from the client,
	// enabling a parallel implementation.
	pkgList, err := getPackages(refs)
	if err != nil {
		return nil, err // don't wrap this error
	}
	if len(pkgList) != len(refs) {
		errorf("internal error: getPackages returned %d packages, want %d", len(pkgList), len(refs))
	}

	// Check the results and complete the index.
	for i, ref := range refs {
		pkg := pkgList[i]
		if pkg == nil {
			errorf("internal error: getPackages returned nil package for %q", ref.Path)
		} else if pkg.Path() != ref.Path {
			errorf("internal error: getPackages returned wrong path %q, want %q", pkg.Path(), ref.Path)
		} else if pkg.Name() != ref.Name {
			errorf("internal error: getPackages returned wrong name %s for package %q, want %s", pkg.Name(), ref.Path, ref.Name)
		}
		p.pkgCache[pathOffsets[i]] = pkg
		p.pkgIndex[pkg] = nameIndexes[i]
	}

	if len(pkgList) == 0 {
		errorf("no packages found for %s", path)
		panic("unreachable")
	}
	pkgs := pkgList[:1]

	// record all referenced packages as imports
	list := slices.Clone(pkgList[1:])
	sort.Sort(byPath(list))
	pkgs[0].SetImports(list)

	for _, pkg := range pkgs {
		if pkg.Complete() {
			continue
		}

		names := make([]string, 0, len(p.pkgIndex[pkg]))
		for name := range p.pkgIndex[pkg] {
			names = append(names, name)
		}
		sort.Strings(names)
		for _, name := range names {
			p.doDecl(pkg, name)
		}

		// package was imported completely and without errors
		pkg.MarkComplete()
	}

	// SetConstraint can't be called if the constraint type is not yet complete.
	// When type params are created in the typeParamTag case of (*importReader).obj(),
	// the associated constraint type may not be complete due to recursion.
	// Therefore, we defer calling SetConstraint there, and call it here instead
	// after all types are complete.
	for _, d := range p.later {
		d.t.SetConstraint(d.constraint)
	}

	for _, typ := range p.interfaceList {
		typ.Complete()
	}

	// Workaround for golang/go#61561. See the doc for instanceList for details.
	for _, typ := range p.instanceList {
		if iface, _ := typ.Underlying().(*types.Interface); iface != nil {
			iface.Complete()
		}
	}

	return pkgs[0], nil
}

type setConstraintArgs struct {
	t          *types.TypeParam
	constraint types.Type
}

type iimporter struct {
	fset    *token.FileSet
	version int
	ipath   string

	shallow bool

	stringData  []byte
	stringCache map[uint64]string
	fileOffset  []uint64 // fileOffset[i] is offset in fileData for info about file encoded as i
	fileData    []byte
	fileCache   []*token.File // memoized decoding of file encoded as i
	pkgCache    map[uint64]*types.Package

	declData    []byte
	pkgIndex    map[*types.Package]map[string]uint64
	typCache    map[uint64]types.Type
	tparamIndex map[ident]types.Type

	fake          fakeFileSet
	interfaceList []*types.Interface

	// Workaround for the go/types bug golang/go#61561: instances produced during
	// instantiation may contain incomplete interfaces. Here we only complete the
	// underlying type of the instance, which is the most common case but doesn't
	// handle parameterized interface literals defined deeper in the type.
	instanceList []types.Type // instances for later completion (see golang/go#61561)

	// Arguments for calls to SetConstraint that are deferred due to recursive types
	later []setConstraintArgs

	indent int // for tracing support
}

func (p *iimporter) trace(format string, args ...any) {
	if !trace {
		// Call sites should also be guarded, but having this check here allows
		// easily enabling/disabling debug trace statements.
		return
	}
	fmt.Printf(strings.Repeat("..", p.indent)+format+"\n", args...)
}

func (p *iimporter) doDecl(pkg *types.Package, name string) {
	if debug {
		p.trace("import decl %s", name)
		p.indent++
		defer func() {
			p.indent--
			p.trace("=> %s", name)
		}()
	}
	// See if we've already imported this declaration.
	if obj := pkg.Scope().Lookup(name); obj != nil {
		return
	}

	off, ok := p.pkgIndex[pkg][name]
	if !ok {
		// In deep mode, the index should be complete. In shallow
		// mode, we should have already recursively loaded necessary
		// dependencies so the above Lookup succeeds.
		errorf("%v.%v not in index", pkg, name)
	}

	r := &importReader{p: p}
	r.declReader.Reset(p.declData[off:])

	r.obj(pkg, name)
}

func (p *iimporter) stringAt(off uint64) string {
	if s, ok := p.stringCache[off]; ok {
		return s
	}

	slen, n := binary.Uvarint(p.stringData[off:])
	if n <= 0 {
		errorf("varint failed")
	}
	spos := off + uint64(n)
	s := string(p.stringData[spos : spos+slen])
	p.stringCache[off] = s
	return s
}

// fileAt returns the decoded token.File for index, decoding it lazily
// (avoiding work for files of already-complete dependencies in deep mode).
func (p *iimporter) fileAt(index int) *token.File {
	file := p.fileCache[index]
	if file == nil {
		off := p.fileOffset[index]
		file = p.decodeFile(intReader{bytes.NewReader(p.fileData[off:]), p.ipath})
		p.fileCache[index] = file
	}
	return file
}

func (p *iimporter) decodeFile(rd intReader) *token.File {
	filename := p.stringAt(rd.uint64())
	size := int(rd.uint64())
	nlines := int(rd.uint64()) // total line count (see TODO below)
	file := p.fset.AddFile(filename, -1, size)

	avg := size / max(1, nlines)
	sparse := readLines(rd, avg)

	// Expand the sparse line starts into a dense slice for SetLines,
	// which requires a strictly increasing sequence of offsets < size.
	//
	// We truncate the line table after the last needed line: lines
	// beyond it are never referenced by any encoded position, and
	// this saves memory. (The cost is that File.LineCount is not
	// faithful.)
	//
	// Each gap (prev, line.index) between needed lines is filled with
	// consecutive offsets ending at line.offset - 1. Because the
	// original file had at least (line.index - prev - 1) bytes of
	// intervening lines, the first filler offset is >= the true end of
	// line prev, so every byte on a needed line---such as the end of an
	// identifier [start, start+len(name)]---remains on that line. This
	// avoids having to record the actual end offset of each needed line.
	//
	// TODO(adonovan): the dense line table required by SetLines
	// dominates the decoder's allocation; most of its entries are
	// filler. When this code moves to std, consider using go/token
	// internals to install a sparse (or more compact) line table,
	// which would also permit a faithful LineCount using nlines.
	//
	// TODO(adonovan): let Decode calls that share a FileSet also share
	// token.Files that are commonly mentioned by deep export data
	// (e.g. reflect/value.go), merging their needed lines.
	//
	// Neither TODO requires a change to the format.
	var lines []int
	if n := len(sparse); n > 0 {
		lines = make([]int, sparse[n-1].index+1)
		prev := 0
		for _, line := range sparse {
			for j := prev + 1; j < line.index; j++ {
				lines[j] = line.offset - (line.index - j)
			}
			lines[line.index] = line.offset
			prev = line.index
		}
	}
	if len(lines) > 1 && !file.SetLines(lines) { // AddFile already set lines to []int{0}
		errorf("SetLines failed: %d", lines) // can't happen
	}

	// Restore //line directive information (alternative positions).
	// See writeLineInfos.
	offset := 0
	for n := int(rd.uint64()); n > 0; n-- {
		offset += int(rd.uint64())
		altFile := p.stringAt(rd.uint64())
		line := int(rd.uint64())
		column := int(rd.uint64())
		file.AddLineColumnInfo(offset, altFile, line, column)
	}
	return file
}

// readLines reads a sparse list of line starts. See [writeLines].
func readLines(rd intReader, avg int) []lineStart {
	lines := make([]lineStart, rd.uint64())
	var prev lineStart
	for i := range lines {
		index := prev.index + int(rd.uint64())
		offset := predictLineStart(prev, index, avg) + int(rd.int64())
		lines[i] = lineStart{index, offset}
		prev = lines[i]
	}
	return lines
}

func (p *iimporter) pkgAt(off uint64) *types.Package {
	if pkg, ok := p.pkgCache[off]; ok {
		return pkg
	}
	path := p.stringAt(off)
	errorf("missing package %q in %q", path, p.ipath)
	return nil
}

func (p *iimporter) typAt(off uint64, base *types.Named) types.Type {
	if t, ok := p.typCache[off]; ok && canReuse(base, t) {
		return t
	}

	if off < predeclReserved {
		errorf("predeclared type missing from cache: %v", off)
	}

	r := &importReader{p: p}
	r.declReader.Reset(p.declData[off-predeclReserved:])
	t := r.doType(base)

	if canReuse(base, t) {
		p.typCache[off] = t
	}
	return t
}

// canReuse reports whether the type rhs on the RHS of the declaration for def
// may be re-used.
//
// Specifically, if def is non-nil and rhs is an interface type with methods, it
// may not be re-used because we have a convention of setting the receiver type
// for interface methods to def.
func canReuse(def *types.Named, rhs types.Type) bool {
	if def == nil {
		return true
	}
	iface, _ := types.Unalias(rhs).(*types.Interface)
	if iface == nil {
		return true
	}
	// Don't use iface.Empty() here as iface may not be complete.
	return iface.NumEmbeddeds() == 0 && iface.NumExplicitMethods() == 0
}

type importReader struct {
	p          *iimporter
	declReader bytes.Reader

	// posV0/posV1 state
	prevFile   string
	prevLine   int64
	prevColumn int64

	// posV3 state (initially file 0, offset 0)
	prevFileIdx int
	prevOffset  int64
}

// markBlack is redefined in iimport_go123.go, to work around golang/go#69912.
//
// If TypeNames are not marked black (in the sense of go/types cycle
// detection), they may be mutated when dot-imported. Fix this by punching a
// hole through the type, when compiling with Go 1.23. (The bug has been fixed
// for 1.24, but the fix was not worth back-porting).
var markBlack = func(name *types.TypeName) {}

// obj decodes and declares the package-level object denoted by (pkg, name).
func (r *importReader) obj(pkg *types.Package, name string) {
	tag := r.byte()
	pos := r.pos()

	switch tag {
	case aliasTag, genericAliasTag:
		var tparams []*types.TypeParam
		if tag == genericAliasTag {
			tparams = r.tparamList()
		}
		rhs := r.typ()
		// Decoding rhs may have declared this alias already, through a
		// reference back to it, for example from a method of the aliased
		// type (go.dev/issue/84178). That alias owns the type parameters,
		// so keep it.
		if pkg.Scope().Lookup(name) != nil {
			return
		}
		obj := types.NewTypeName(pos, pkg, name, nil)
		types.NewAlias(obj, rhs).SetTypeParams(tparams)
		markBlack(obj) // workaround for golang/go#69912
		r.declare(obj)

	case constTag:
		typ, val := r.value()

		r.declare(types.NewConst(pos, pkg, name, typ, val))

	case funcTag, genericFuncTag:
		var tparams []*types.TypeParam
		if tag == genericFuncTag {
			tparams = r.tparamList()
		}
		sig := r.signature(pkg, nil, nil, tparams)
		r.declare(types.NewFunc(pos, pkg, name, sig))

	case typeTag, genericTypeTag:
		// Types can be recursive. We need to setup a stub
		// declaration before recursing.
		obj := types.NewTypeName(pos, pkg, name, nil)
		named := types.NewNamed(obj, nil, nil)

		markBlack(obj) // workaround for golang/go#69912

		// Declare obj before calling r.tparamList, so the new type name is recognized
		// if used in the constraint of one of its own typeparams (see #48280).
		r.declare(obj)
		if tag == genericTypeTag {
			tparams := r.tparamList()
			named.SetTypeParams(tparams)
		}

		underlying := r.p.typAt(r.uint64(), named).Underlying()
		named.SetUnderlying(underlying)

		if !isInterface(underlying) {
			for n := r.uint64(); n > 0; n-- {
				mpos := r.pos()
				mname := r.ident()
				var tpars []*types.TypeParam
				if r.p.version >= iexportVersionGenericMethods && r.bool() {
					tpars = r.tparamList()
				}
				recv := r.param(pkg, types.RecvVar)

				// If the receiver has any targs, set those as the
				// rparams of the method (since those are the
				// typeparams being used in the method sig/body).
				//
				// Avoid dependency on typesinternal.RecvBase here.
				t := recv.Type()
				if ptr, ok := types.Unalias(t).(*types.Pointer); ok {
					t = ptr.Elem()
				}
				targs := types.Unalias(t).(*types.Named).TypeArgs()
				var rparams []*types.TypeParam
				if targs.Len() > 0 {
					rparams = make([]*types.TypeParam, targs.Len())
					for i := range rparams {
						rparams[i] = types.Unalias(targs.At(i)).(*types.TypeParam)
					}
				}
				msig := r.signature(pkg, recv, rparams, tpars)
				named.AddMethod(types.NewFunc(mpos, pkg, mname, msig))
			}
		}

	case typeParamTag:
		// We need to "declare" a typeparam in order to have a name that
		// can be referenced recursively (if needed) in the type param's
		// bound.
		if r.p.version < iexportVersionGenerics {
			errorf("unexpected type param type")
		}
		name0 := tparamName(name)
		tn := types.NewTypeName(pos, pkg, name0, nil)
		t := types.NewTypeParam(tn, nil)

		// To handle recursive references to the typeparam within its
		// bound, save the partial type in tparamIndex before reading the bounds.
		id := ident{pkg, name}
		r.p.tparamIndex[id] = t
		var implicit bool
		if r.p.version >= iexportVersionGo1_18 {
			implicit = r.bool()
		}
		constraint := r.typ()
		if implicit {
			iface, _ := types.Unalias(constraint).(*types.Interface)
			if iface == nil {
				errorf("non-interface constraint marked implicit")
			}
			iface.MarkImplicit()
		}
		// The constraint type may not be complete, if we
		// are in the middle of a type recursion involving type
		// constraints. So, we defer SetConstraint until we have
		// completely set up all types in ImportData.
		r.p.later = append(r.p.later, setConstraintArgs{t: t, constraint: constraint})

	case varTag:
		typ := r.typ()

		v := types.NewVar(pos, pkg, name, typ)
		v.SetKind(types.PackageVar)
		r.declare(v)

	default:
		errorf("unexpected tag: %v", tag)
	}
}

func (r *importReader) declare(obj types.Object) {
	obj.Pkg().Scope().Insert(obj)
}

func (r *importReader) value() (typ types.Type, val constant.Value) {
	typ = r.typ()
	if r.p.version >= iexportVersionGo1_18 {
		// TODO: add support for using the kind.
		if constant.Kind(r.int64()) == constant.Unknown {
			// The exporter writes no value for unknown constants (go.dev/issue/60605).
			return typ, constant.MakeUnknown()
		}
	}

	switch b := typ.Underlying().(*types.Basic); b.Info() & types.IsConstType {
	case types.IsBoolean:
		val = constant.MakeBool(r.bool())

	case types.IsString:
		val = constant.MakeString(r.string())

	case types.IsInteger:
		var x big.Int
		r.mpint(&x, b)
		val = constant.Make(&x)

	case types.IsFloat:
		val = r.float(b)

	case types.IsComplex:
		re := r.float(b)
		im := r.float(b)
		val = constant.BinaryOp(re, token.ADD, constant.MakeImag(im))

	default:
		if b.Kind() == types.Invalid {
			val = constant.MakeUnknown()
			return
		}
		errorf("unexpected type %v", typ) // panics
		panic("unreachable")
	}

	return
}

func intSize(b *types.Basic) (signed bool, maxBytes uint) {
	if (b.Info() & types.IsUntyped) != 0 {
		return true, untypedMaxBytes
	}

	switch b.Kind() {
	case types.Float32, types.Complex64:
		return true, 3
	case types.Float64, types.Complex128:
		return true, 7
	}

	signed = (b.Info() & types.IsUnsigned) == 0
	switch b.Kind() {
	case types.Int8, types.Uint8:
		maxBytes = 1
	case types.Int16, types.Uint16:
		maxBytes = 2
	case types.Int32, types.Uint32:
		maxBytes = 4
	default:
		maxBytes = 8
	}

	return
}

func (r *importReader) mpint(x *big.Int, typ *types.Basic) {
	signed, maxBytes := intSize(typ)

	maxSmall := 256 - maxBytes
	if signed {
		maxSmall = 256 - 2*maxBytes
	}
	if maxBytes == 1 {
		maxSmall = 256
	}

	n, _ := r.declReader.ReadByte()
	if uint(n) < maxSmall {
		v := int64(n)
		if signed {
			v >>= 1
			if n&1 != 0 {
				v = ^v
			}
		}
		x.SetInt64(v)
		return
	}

	v := -n
	if signed {
		v = -(n &^ 1) >> 1
	}
	if v < 1 || uint(v) > maxBytes {
		errorf("weird decoding: %v, %v => %v", n, signed, v)
	}
	b := make([]byte, v)
	io.ReadFull(&r.declReader, b)
	x.SetBytes(b)
	if signed && n&1 != 0 {
		x.Neg(x)
	}
}

func (r *importReader) mpfloat(typ *types.Basic) constant.Value {
	var mant big.Int
	r.mpint(&mant, typ)
	var f big.Float
	f.SetInt(&mant)
	if f.Sign() != 0 {
		f.SetMantExp(&f, int(r.int64()))
	}
	return constant.Make(&f)
}

// float decodes a float constant encoded by (*exportWriter).float.
func (r *importReader) float(typ *types.Basic) constant.Value {
	if r.p.version < iexportVersionRationalFloats {
		// 512-bit binary f.p. (legacy)
		return r.mpfloat(typ)
	}
	switch tag := r.uint64(); tag {
	case floatTagInt:
		// exact integer
		var n big.Int
		r.mpint(&n, types.Typ[types.UntypedFloat])
		return constant.ToFloat(constant.Make(&n))
	case floatTagRat:
		// exact rational
		num := r.bigInt()
		denom := r.bigInt()
		return constant.Make(new(big.Rat).SetFrac(num, denom))
	case floatTagFloat:
		// 512-bit binary f.p.
		return r.mpfloat(typ)
	default:
		errorf("unknown float tag %d", tag)
		panic("unreachable")
	}
}

// bigInt decodes an integer encoded by (*exportWriter).bigInt.
func (r *importReader) bigInt() *big.Int {
	v := new(big.Int).SetBytes([]byte(r.string())) // (big endian)
	if r.bool() {
		v.Neg(v)
	}
	return v
}

func (r *importReader) ident() string {
	return r.string()
}

func (r *importReader) qualifiedIdent() (*types.Package, string) {
	name := r.string()
	pkg := r.pkg()
	return pkg, name
}

func (r *importReader) pos() token.Pos {
	if r.p.version >= iexportVersionFullPos {
		return r.posV3()
	}
	if r.p.version >= iexportVersionPosCol {
		r.posV1()
	} else {
		r.posV0()
	}

	if r.prevFile == "" && r.prevLine == 0 && r.prevColumn == 0 {
		return token.NoPos
	}
	return r.p.fake.pos(r.prevFile, int(r.prevLine), int(r.prevColumn))
}

func (r *importReader) posV0() {
	delta := r.int64()
	if delta != deltaNewFile {
		r.prevLine += delta
	} else if l := r.int64(); l == -1 {
		r.prevLine += deltaNewFile
	} else {
		r.prevFile = r.string()
		r.prevLine = l
	}
}

func (r *importReader) posV1() {
	delta := r.int64()
	r.prevColumn += delta >> 1
	if delta&1 != 0 {
		delta = r.int64()
		r.prevLine += delta >> 1
		if delta&1 != 0 {
			r.prevFile = r.string()
		}
	}
}

// posV3 decodes a position. See [exportWriter.posV3] for the encoding.
func (r *importReader) posV3() token.Pos {
	switch x := r.int64(); {
	case x == -1: // NoPos
		return token.NoPos
	case x&1 == 0: // same file
		r.prevOffset += x >> 1
	default: // new file
		r.prevFileIdx = int(x >> 1)
		r.prevOffset = int64(r.uint64())
	}
	return r.p.fileAt(r.prevFileIdx).Pos(int(r.prevOffset))
}

func (r *importReader) typ() types.Type {
	return r.p.typAt(r.uint64(), nil)
}

func isInterface(t types.Type) bool {
	_, ok := types.Unalias(t).(*types.Interface)
	return ok
}

func (r *importReader) pkg() *types.Package { return r.p.pkgAt(r.uint64()) }
func (r *importReader) string() string      { return r.p.stringAt(r.uint64()) }

func (r *importReader) doType(base *types.Named) (res types.Type) {
	k := r.kind()
	if debug {
		r.p.trace("importing type %d (base: %v)", k, base)
		r.p.indent++
		defer func() {
			r.p.indent--
			r.p.trace("=> %s", res)
		}()
	}
	switch k {
	default:
		errorf("unexpected kind tag in %q: %v", r.p.ipath, k)
		return nil

	case aliasType, definedType:
		pkg, name := r.qualifiedIdent()
		r.p.doDecl(pkg, name)
		return pkg.Scope().Lookup(name).(*types.TypeName).Type()
	case pointerType:
		return types.NewPointer(r.typ())
	case sliceType:
		return types.NewSlice(r.typ())
	case arrayType:
		n := r.uint64()
		return types.NewArray(r.typ(), int64(n))
	case chanType:
		dir := chanDir(int(r.uint64()))
		return types.NewChan(dir, r.typ())
	case mapType:
		return types.NewMap(r.typ(), r.typ())
	case signatureType:
		paramPkg := r.pkg()
		return r.signature(paramPkg, nil, nil, nil)

	case structType:
		fieldPkg := r.pkg()

		fields := make([]*types.Var, r.uint64())
		tags := make([]string, len(fields))
		for i := range fields {
			fpos := r.pos()
			fname := r.ident()
			ftyp := r.typ()
			emb := r.bool()
			tag := r.string()

			// TODO(golang/go#61674): fields of instances of literals of
			// other packages should preserve identity (or Origin); see
			// exportWriter.externalLiteral.
			fields[i] = types.NewField(fpos, fieldPkg, fname, ftyp, emb)
			tags[i] = tag
		}
		return types.NewStruct(fields, tags)

	case interfaceType:
		methodPkg := r.pkg() // qualifies methods and their param/result vars

		embeddeds := make([]types.Type, r.uint64())
		for i := range embeddeds {
			_ = r.pos()
			embeddeds[i] = r.typ()
		}

		methods := make([]*types.Func, r.uint64())
		for i := range methods {
			mpos := r.pos()
			mname := r.ident()

			// TODO(mdempsky): Matches bimport.go, but I
			// don't agree with this.
			var recv *types.Var
			if base != nil {
				recv = types.NewVar(token.NoPos, methodPkg, "", base)
				recv.SetKind(types.RecvVar)
			}
			msig := r.signature(methodPkg, recv, nil, nil)

			// TODO(golang/go#61674): as for struct fields.
			methods[i] = types.NewFunc(mpos, methodPkg, mname, msig)
		}

		typ := types.NewInterfaceType(methods, embeddeds)
		r.p.interfaceList = append(r.p.interfaceList, typ)
		return typ

	case typeParamType:
		if r.p.version < iexportVersionGenerics {
			errorf("unexpected type param type")
		}
		pkg, name := r.qualifiedIdent()
		id := ident{pkg, name}
		if t, ok := r.p.tparamIndex[id]; ok {
			// We're already in the process of importing this typeparam.
			return t
		}
		// Otherwise, import the definition of the typeparam now.
		r.p.doDecl(pkg, name)
		return r.p.tparamIndex[id]

	case instanceType:
		if r.p.version < iexportVersionGenerics {
			errorf("unexpected instantiation type")
		}
		// pos does not matter for instances: they are positioned on the original
		// type.
		_ = r.pos()
		len := r.uint64()
		targs := make([]types.Type, len)
		for i := range targs {
			targs[i] = r.typ()
		}
		baseType := r.typ()
		// The imported instantiated type doesn't include any methods, so
		// we must always use the methods of the base (orig) type.
		// TODO provide a non-nil *Environment
		t, _ := types.Instantiate(nil, baseType, targs, false)

		// Workaround for golang/go#61561. See the doc for instanceList for details.
		r.p.instanceList = append(r.p.instanceList, t)
		return t

	case unionType:
		if r.p.version < iexportVersionGenerics {
			errorf("unexpected instantiation type")
		}
		terms := make([]*types.Term, r.uint64())
		for i := range terms {
			terms[i] = types.NewTerm(r.bool(), r.typ())
		}
		return types.NewUnion(terms)

	case externalType:
		if !r.p.shallow {
			errorf("unexpected external type in deep export data")
		}
		t := r.literalRef()
		switch t.(type) {
		case *types.Struct, *types.Interface:
		default:
			errorf("external type %v is not a struct or interface literal", t)
		}
		return t
	}
}

func (r *importReader) kind() itag {
	return itag(r.uint64())
}

// literalRef decodes a reference to a struct or interface literal
// of another package, written by [exportWriter.externalLiteral].
func (r *importReader) literalRef() types.Type {
	pkg := r.pkg()
	path := typePath{root: r.string()}
	path.steps = make([]int, r.uint64())
	for i := range path.steps {
		path.steps[i] = int(r.uint64())
	}
	return resolveTypePath(pkg, path)
}

func (r *importReader) signature(paramPkg *types.Package, recv *types.Var, rparams []*types.TypeParam, tparams []*types.TypeParam) *types.Signature {
	params := r.paramList(paramPkg, types.ParamVar)
	results := r.paramList(paramPkg, types.ResultVar)
	variadic := params.Len() > 0 && r.bool()
	return types.NewSignatureType(recv, rparams, tparams, params, results, variadic)
}

func (r *importReader) tparamList() []*types.TypeParam {
	n := r.uint64()
	if n == 0 {
		return nil
	}
	xs := make([]*types.TypeParam, n)
	for i := range xs {
		// Note: the standard library importer is tolerant of nil types here,
		// though would panic in SetTypeParams.
		xs[i] = types.Unalias(r.typ()).(*types.TypeParam)
	}
	return xs
}

func (r *importReader) paramList(pkg *types.Package, kind types.VarKind) *types.Tuple {
	xs := make([]*types.Var, r.uint64())
	for i := range xs {
		xs[i] = r.param(pkg, kind)
	}
	return types.NewTuple(xs...)
}

func (r *importReader) param(pkg *types.Package, kind types.VarKind) *types.Var {
	pos := r.pos()
	name := r.ident()
	typ := r.typ()
	param := types.NewParam(pos, pkg, name, typ)
	param.SetKind(kind) // ∈ {Recv,Param,Result}Var
	return param
}

func (r *importReader) bool() bool {
	return r.uint64() != 0
}

func (r *importReader) int64() int64 {
	n, err := binary.ReadVarint(&r.declReader)
	if err != nil {
		errorf("readVarint: %v", err)
	}
	return n
}

func (r *importReader) uint64() uint64 {
	n, err := binary.ReadUvarint(&r.declReader)
	if err != nil {
		errorf("readUvarint: %v", err)
	}
	return n
}

func (r *importReader) byte() byte {
	x, err := r.declReader.ReadByte()
	if err != nil {
		errorf("declReader.ReadByte: %v", err)
	}
	return x
}

type byPath []*types.Package

func (a byPath) Len() int           { return len(a) }
func (a byPath) Swap(i, j int)      { a[i], a[j] = a[j], a[i] }
func (a byPath) Less(i, j int) bool { return a[i].Path() < a[j].Path() }
