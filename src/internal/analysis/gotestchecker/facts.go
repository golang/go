// Copyright 2018 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package gotestchecker

// This file defines [factSet], a serializable set of [analysis.Fact].
// It was adapted from [golang.org/x/tools/internal/facts] for this
// driver, in which each analyzer has its own fact set.
//
// It provides a partial implementation of the Fact-related parts of the
// analysis.Pass interface for use in analysis drivers such as "go vet"
// and other build systems.
//
// The serial format is unspecified and may change, so the same version
// of this package must be used for reading and writing serialized facts.
//
// The handling of facts in the analysis system parallels the handling
// of type information in the compiler: during compilation of package P,
// the compiler emits an export data file that describes the type of
// every object (named thing) defined in package P, plus every object
// indirectly reachable from one of those objects. Thus the downstream
// compiler of package Q need only load one export data file per direct
// import of Q, and it will learn everything about the API of package P
// and everything it needs to know about the API of P's dependencies.
//
// Similarly, analysis of package P emits a fact set containing facts
// about all objects exported from P, plus additional facts about only
// those objects of P's dependencies that are reachable from the API of
// package P; the downstream analysis of Q need only load one fact set
// per direct import of Q.
//
// The notion of "exportedness" that matters here is that of the
// compiler. According to the language spec, a method pkg.T.f is
// unexported simply because its name starts with lowercase. But the
// compiler must nonetheless export f so that downstream compilations can
// accurately ascertain whether pkg.T implements an interface pkg.I
// defined as interface{f()}. Exported thus means "described in export
// data".
//
// Encoding: unlike x/tools, which gob-encodes the whole set as one
// stream, a fact set is encoded as a sequence of records, one per fact,
// each identifying the fact's type (an index into the analyzer's
// FactTypes), package, and object, and its value. Each value is encoded
// independently of the others, so that it can be decoded alone.
// Records are grouped by type and package, so that the records about a
// package of no interest to the importer can be skipped; object paths
// are prefix-compressed; and identical values are shared (see
// factsMagic).
//
// A Fact whose type is "plain old data" supported by package fob (see
// [fob.New]), as most are, is fob-encoded. Otherwise it is
// gob-encoded, by a fresh encoder, so that the encoding is
// self-contained (it defines the types it uses); this is expensive,
// but rare. Which encoding a fact type uses is determined by the type
// alone, so it need not be recorded.
//
// This design permits two optimizations of facts imported from
// dependencies, which typically far outnumber those of the package
// itself:
//   - lazy decoding: a value is decoded only if an analyzer asks for it
//     (ImportObjectFact, AllObjectFacts, etc); and
//   - re-export by copying: an imported fact that is re-exported is
//     copied, without decoding or re-encoding its value.
// (Facts cannot be modified, since a package may export facts only
// about its own objects.)
//
// TODO(adonovan): though ~95% of Fact types are now encoded with fob,
// the remainder are still encoded with gob, which is not
// deterministic. Consider fixing gob to make it deterministic (by
// sorting map entries, and using type ID numbering based on their
// appearance in the stream, not the registry); see
// https://go.dev/issue/82778.
//
// TODO(adonovan): opt: experiment with more compact encodings, e.g.
// prefix compression of the (sorted) package paths of successive
// groups, as is done for the object paths within a group.
//
// TODO(adonovan): opt: read the pass files of the imports in parallel.
// (On macOS, opening many small files may be the bigger bottleneck.)
//
// TODO(adonovan): opt: decode each analyzer's facts in its action in
// the analyzer graph (see run.go), so that decoding is parallel.

import (
	"bytes"
	"cmp"
	"encoding/binary"
	"encoding/gob"
	"errors"
	"fmt"
	"go/analysis"
	"go/types"
	"internal/analysis/gotestchecker/fob"
	"log"
	"math"
	"reflect"
	"slices"
	"sync"

	"golang.org/x/tools/go/types/objectpath"
)

const debugFacts = false

// A factSet is a set of [analysis.Fact].
//
// [newFactSet] decodes the facts of a package's direct imports into a
// new set, and [factSet.Encode] writes the set out. Between these
// operations, the Import and Export methods query and update the set.
//
// All of factSet's methods except String are safe to call concurrently.
type factSet struct {
	pkg *types.Package

	types    []reflect.Type       // types of Analyzer.FactTypes
	index    map[reflect.Type]int // index of above slice
	fobCodec []*fob.Codec         // codec of each fact type, or nil if gob-encoded

	// statistics of imported facts
	records   int // number of fact records read from the imports
	discarded int // number of those discarded (see [newFactSet])

	mu sync.Mutex
	m  map[factKey]*factValue
}

type factKey struct {
	pkg *types.Package
	obj types.Object // (object facts only)
	t   reflect.Type
}

// A factValue is a fact, decoded or not (or both), and, if imported,
// its encoded form.
//
// The pkgPath, objPath, and value fields of an exported (not imported)
// fact are set by [factSet.Encode].
type factValue struct {
	fact analysis.Fact // decoded value, or nil if not yet decoded

	pkgPath   string
	objPath   objectpath.Path // (object facts only)
	typeIndex int             // index of fact type in factSet.types
	value     []byte          // encoded value (may be empty), if imported or encoded
	imported  bool            // fact was imported, so value is valid
}

// exportedValue returns a factValue for a fact exported by the
// analyzer. It panics if the fact is nil or its type is not among
// the analyzer's FactTypes.
func (s *factSet) exportedValue(fact analysis.Fact) *factValue {
	i, ok := s.index[reflect.TypeOf(fact)]
	if !ok {
		panic(fmt.Sprintf("in package %s: can't export %T fact: type is not among the analyzer's FactTypes", s.pkg, fact))
	}
	if reflect.ValueOf(fact).IsNil() { // (fact types are pointers)
		panic(fmt.Sprintf("in package %s: can't export nil %T fact", s.pkg, fact))
	}
	return &factValue{fact: fact, typeIndex: i}
}

// get returns the fact value, decoding it if necessary.
// Precondition: s.mu is held.
func (s *factSet) get(v *factValue) analysis.Fact {
	if v.fact == nil {
		fact, err := s.decodeValue(v.typeIndex, v.value)
		if err != nil {
			// The encoding was produced by this program, so this
			// is an internal error (or an analyzer bug).
			panic(fmt.Sprintf("internal error: decoding %v fact: %v", s.types[v.typeIndex], err))
		}
		v.fact = fact
	}
	return v.fact
}

// ImportObjectFact implements analysis.Pass.ImportObjectFact.
func (s *factSet) ImportObjectFact(obj types.Object, ptr analysis.Fact) bool {
	key := factKey{pkg: obj.Pkg(), obj: obj, t: reflect.TypeOf(ptr)}
	s.mu.Lock()
	defer s.mu.Unlock()
	if v, ok := s.m[key]; ok {
		reflect.ValueOf(ptr).Elem().Set(reflect.ValueOf(s.get(v)).Elem())
		return true
	}
	return false
}

// ExportObjectFact implements analysis.Pass.ExportObjectFact.
func (s *factSet) ExportObjectFact(obj types.Object, fact analysis.Fact) {
	if obj.Pkg() != s.pkg {
		panic(fmt.Sprintf("in package %s: ExportObjectFact(%s, %T): can't set fact on object belonging another package",
			s.pkg, obj, fact))
	}
	key := factKey{pkg: obj.Pkg(), obj: obj, t: reflect.TypeOf(fact)}
	v := s.exportedValue(fact)
	s.mu.Lock()
	s.m[key] = v // clobber any existing entry
	s.mu.Unlock()
}

func (s *factSet) AllObjectFacts(filter map[reflect.Type]bool) []analysis.ObjectFact {
	var facts []analysis.ObjectFact
	s.mu.Lock()
	defer s.mu.Unlock()
	for k, v := range s.m {
		if k.obj != nil && filter[k.t] {
			facts = append(facts, analysis.ObjectFact{Object: k.obj, Fact: s.get(v)})
		}
	}
	return facts
}

// ImportPackageFact implements analysis.Pass.ImportPackageFact.
func (s *factSet) ImportPackageFact(pkg *types.Package, ptr analysis.Fact) bool {
	if pkg == nil {
		panic("nil package")
	}
	key := factKey{pkg: pkg, t: reflect.TypeOf(ptr)}
	s.mu.Lock()
	defer s.mu.Unlock()
	if v, ok := s.m[key]; ok {
		reflect.ValueOf(ptr).Elem().Set(reflect.ValueOf(s.get(v)).Elem())
		return true
	}
	return false
}

// ExportPackageFact implements analysis.Pass.ExportPackageFact.
func (s *factSet) ExportPackageFact(fact analysis.Fact) {
	key := factKey{pkg: s.pkg, t: reflect.TypeOf(fact)}
	v := s.exportedValue(fact)
	s.mu.Lock()
	s.m[key] = v // clobber any existing entry
	s.mu.Unlock()
}

func (s *factSet) AllPackageFacts(filter map[reflect.Type]bool) []analysis.PackageFact {
	var facts []analysis.PackageFact
	s.mu.Lock()
	defer s.mu.Unlock()
	for k, v := range s.m {
		if k.obj == nil && filter[k.t] {
			facts = append(facts, analysis.PackageFact{Package: k.pkg, Fact: s.get(v)})
		}
	}
	return facts
}

// appendValue appends to buf the encoding of the value of an exported
// fact (see file comment).
func (s *factSet) appendValue(buf []byte, v *factValue) ([]byte, error) {
	if codec := s.fobCodec[v.typeIndex]; codec != nil {
		return codec.Append(buf, reflect.ValueOf(v.fact).Elem().Interface()), nil
	}
	return gobAppend(buf, v.fact) // non-fobbable types fall back to gob
}

// gobAppend appends to buf the gob encoding of x,
// using a fresh encoder so that the encoding is self-contained.
func gobAppend(buf []byte, x any) ([]byte, error) {
	b := bytes.NewBuffer(buf)
	if err := gob.NewEncoder(b).Encode(x); err != nil {
		return buf, err
	}
	return b.Bytes(), nil
}

// decodeValue decodes a value of the ith fact type (see appendValue).
func (s *factSet) decodeValue(i int, value []byte) (analysis.Fact, error) {
	ptr := reflect.New(s.types[i].Elem()).Interface()
	if codec := s.fobCodec[i]; codec != nil {
		codec.Decode(value, ptr) // can't fail
	} else if err := gobDecode(value, ptr); err != nil {
		return nil, err
	}
	return ptr.(analysis.Fact), nil
}

func gobDecode(data []byte, ptr any) error {
	return gob.NewDecoder(bytes.NewReader(data)).Decode(ptr)
}

// newFactSet returns the set of facts relevant to the analysis of
// package pkg by an analyzer with the specified fact types, which must
// be pointers, decoding the facts of pkg's direct imports. The
// encodings map holds the encoded fact set of each direct import,
// keyed by package path; an import with no facts may be absent or have
// an empty encoding.
//
// The fact values are not decoded until needed (see file comment).
//
// A fact about a package (perhaps an indirect dependency) not in the
// imports map, which is typically the package map of the importer used
// to type-check pkg, is discarded: such a package cannot be the owner
// of an object or package that an analyzer could query, so facts about
// it are of no use. So is a fact about an object that cannot be found.
// The set records the number of facts read and discarded.
func newFactSet(pkg *types.Package, factTypes []analysis.Fact, imports map[string]*types.Package, encodings map[string][]byte) (*factSet, error) {
	s := &factSet{
		pkg:      pkg,
		types:    make([]reflect.Type, len(factTypes)),
		index:    make(map[reflect.Type]int),
		fobCodec: make([]*fob.Codec, len(factTypes)),
		m:        make(map[factKey]*factValue), // one big bucket
	}
	for i, f := range factTypes {
		t := reflect.TypeOf(f)
		s.types[i] = t
		s.index[t] = i
		if codec, err := fob.New(t.Elem()); err == nil {
			s.fobCodec[i] = codec
		} else if debugFacts {
			// See comment above about issue 82778.
			// We may want to try to migrate users
			// away from the need for gob.
			// (go test -debug-vetprofile lists such types.)
			log.Printf("fact type %v is gob-encoded: %v", t, err)
		}
	}

	// Facts may describe indirectly imported packages, or their objects.
	for path, data := range encodings {
		if len(data) == 0 {
			continue // no facts
		}
		if err := s.decodeFile(data, imports); err != nil {
			return nil, fmt.Errorf("decoding facts of %q: %v", path, err)
		}
	}
	return s, nil
}

// decodeFile adds to s the facts of one fact file (see factsMagic),
// except those about packages not in imports (see [newFactSet]).
func (s *factSet) decodeFile(data []byte, imports map[string]*types.Package) (err error) {
	rest, ok := bytes.CutPrefix(data, []byte(factsMagic))
	if !ok {
		return fmt.Errorf("not a facts encoding")
	}
	defer func() {
		if x := recover(); x != nil {
			if x != errCorruptFacts {
				panic(x)
			}
			err = errCorruptFacts
		}
	}()
	r := &reader{rest}

	// Read the table of values.
	nvalues := r.uvarint()
	if nvalues > len(r.data) { // (each value needs at least a byte)
		panic(errCorruptFacts)
	}
	values := make([][]byte, nvalues)
	for i := range values {
		values[i] = r.bytes()
	}

	// Conceptually the file is a relation (factType, package, objectpath, value).
	// We can skip entire (factType, package) groups for unreferenced packages.
	var prevObjPath []byte // object path of previous record in group (for prefix decompression)
	for len(r.data) > 0 {
		var (
			t       = r.index(len(s.types))
			pkgPath = r.bytes()
			count   = r.uvarint()
			group   = reader{r.bytes()} // the group's records
		)
		s.records += count
		factPkg := imports[string(pkgPath)] // possibly an indirect dependency
		if factPkg == nil {
			// Facts relate to a dependency that was
			// unused in this translation unit. Skip.
			s.discarded += count
			continue
		}
		factPkgPath := string(pkgPath)

		// Read the group's records.
		prevObjPath = prevObjPath[:0]
		for range count {
			var (
				shared = group.index(len(prevObjPath) + 1) // (shared <= len(prevObjPath))
				suffix = group.bytes()
				value  = values[group.index(len(values))]
			)
			prevObjPath = append(prevObjPath[:shared], suffix...)
			objPath := objectpath.Path(prevObjPath)
			key := factKey{pkg: factPkg, t: s.types[t]}
			if objPath != "" {
				obj, err := objectpath.Object(factPkg, objPath)
				if err != nil {
					// (most likely due to unexported object)
					// TODO(adonovan): audit for other possibilities.
					s.discarded++
					continue
				}
				key.obj = obj
			}
			// The value slice aliases data.
			s.m[key] = &factValue{pkgPath: factPkgPath, objPath: objPath, typeIndex: t, value: value, imported: true}
		}
		if len(group.data) > 0 {
			panic(errCorruptFacts) // records don't fill the group
		}
	}
	return nil
}

// errCorruptFacts is the panic value of a reader whose data are
// malformed, which decodeFile recovers.
var errCorruptFacts = errors.New("corrupt facts encoding")

// A reader reads the fields of a fact file (see factsMagic).
// Its methods panic with errCorruptFacts if the data are malformed.
type reader struct{ data []byte }

// uvarint reads a uvarint.
func (r *reader) uvarint() int {
	x, n := binary.Uvarint(r.data)
	if n <= 0 || x > math.MaxInt32 { // (no count, length, or index is so large)
		panic(errCorruptFacts)
	}
	r.data = r.data[n:]
	return int(x)
}

// index reads a uvarint, which must be less than n.
func (r *reader) index(n int) int {
	i := r.uvarint()
	if i >= n {
		panic(errCorruptFacts)
	}
	return i
}

// bytes reads a length-prefixed byte slice, which aliases the data.
func (r *reader) bytes() []byte {
	n := r.uvarint()
	if n > len(r.data) {
		panic(errCorruptFacts)
	}
	b := r.data[:n:n]
	r.data = r.data[n:]
	return b
}

// Encode encodes a set of facts to a memory buffer. It also returns
// the number of facts encoded about the package itself (own) and
// re-exported about objects of its dependencies (deps).
//
// It panics if one of the Facts cannot be gob-encoded, which is a sign
// of a bug in an Analyzer (see encodeFacts).
func (s *factSet) Encode() (data []byte, own, deps int) {
	encoder := new(objectpath.Encoder)

	// Gather all facts, including those from imported packages.
	var values []*factValue

	s.mu.Lock()
	defer s.mu.Unlock() // (encoding may panic)
	for k, v := range s.m {
		// Don't export facts that we imported from another
		// package, unless they represent fields or methods,
		// or package-level types.
		// (Facts about packages, and other package-level
		// objects, are only obtained from direct imports so
		// they needn't be reexported.)
		//
		// This is analogous to the pruning done by "deep"
		// export data for types, but not as precise because
		// we aren't careful about which structs or methods
		// we rexport: it should be only those referenced
		// from the API of s.pkg.
		// TODO(adonovan): opt: be more precise. e.g.
		// intersect with the set of objects reachable
		// from the API of s.pkg.
		if k.pkg != s.pkg {
			if k.obj == nil {
				continue // imported package fact
			}
			if _, isType := k.obj.(*types.TypeName); !isType &&
				k.obj.Parent() == k.obj.Pkg().Scope() {
				continue // imported fact about package-level non-type object
			}
		}

		if v.imported {
			// An imported fact: copy its encoding.
			values = append(values, v)
			continue
		}

		var objPath objectpath.Path
		if k.obj != nil {
			path, err := encoder.For(k.obj)
			if err != nil {
				if debugFacts {
					log.Printf("discarding fact %s about %s\n", v.fact, k.obj)
				}
				continue // object not accessible from package API; discard fact
			}
			objPath = path
		}
		// Defer encoding of the value until after sorting (see below).
		// To avoid allocation, record the paths in v itself.
		v.pkgPath = k.pkg.Path()
		v.objPath = objPath
		values = append(values, v)
		if k.pkg == s.pkg {
			own++
		}
	}

	// Sort facts by (type, package, object) for determinism.
	slices.SortFunc(values, func(x, y *factValue) int {
		if c := cmp.Compare(x.typeIndex, y.typeIndex); c != 0 {
			return c
		}
		if c := cmp.Compare(x.pkgPath, y.pkgPath); c != 0 {
			return c
		}
		return cmp.Compare(x.objPath, y.objPath)
	})

	// Encode the values of exported facts, in sorted order, so that
	// gob registers types in a deterministic order (see TODO at top).
	//
	// The values are appended to a single buffer, to reduce
	// allocation; each record's value is a subslice. When the buffer
	// grows, earlier records continue to refer to the old array,
	// whose contents remain valid.
	var buf []byte
	for _, v := range values {
		if !v.imported {
			start := len(buf)
			var err error
			buf, err = s.appendValue(buf, v)
			if err != nil {
				panic(fmt.Sprintf("internal error: encoding of analysis fact %T failed: %v; please report a bug against its package",
					v.fact, err))
			}
			v.value = buf[start:len(buf):len(buf)]
		}
	}

	data = encodeFactFile(values)

	if debugFacts {
		log.Printf("package %q: encode %d facts, %d bytes\n",
			s.pkg.Path(), len(values), len(data))
	}
	return data, own, len(values) - own
}

// The encoding of a fact set (see file comment) is:
//
//	file   = "fact" uvarint(n) value*n group*
//	value  = uvarint(len) bytes                          // distinct values, in order of first use
//	group  = uvarint(type) uvarint(len) pkgPath uvarint(count) uvarint(size) record*count
//	record = uvarint(shared) uvarint(len) suffix uvarint(value)
//
// A group holds the records, in size bytes, of the facts of one type
// (an index into the analyzer's FactTypes) about one package or its
// objects, so that the importer can skip the group if the package is of
// no interest to it. Within a group, records are in order of object
// path (empty for a package fact), and each record's object path is
// the first shared bytes of the previous one's followed by suffix.
// Each record's value is an index into the table of values.
const factsMagic = "fact"

// encodeFactFile encodes a sequence of fact records, sorted by (type,
// package, object), as a fact file.
func encodeFactFile(records []*factValue) []byte {
	if len(records) == 0 {
		return nil
	}

	putUvarint := func(buf []byte, x int) []byte {
		return binary.AppendUvarint(buf, uint64(x))
	}
	putBytes := func(buf []byte, b []byte) []byte {
		return append(putUvarint(buf, len(b)), b...)
	}
	putString := func(buf []byte, s string) []byte {
		return append(putUvarint(buf, len(s)), s...)
	}

	var (
		values     [][]byte               // distinct values
		valueIndex = make(map[string]int) // index of each in values
		groups     []byte                 // encoded groups
		group      []byte                 // encoded records of current group
	)
	for i := 0; i < len(records); {
		// Encode the group of records[i:j],
		// which have the same type and package.
		// Use prefix compression on successive object paths.
		first := records[i]
		group = group[:0]
		prevObjPath := ""
		j := i
		for ; j < len(records) && records[j].typeIndex == first.typeIndex && records[j].pkgPath == first.pkgPath; j++ {
			r := records[j]
			objPath := string(r.objPath)
			shared := commonPrefixLen(prevObjPath, objPath)
			group = putUvarint(group, shared)
			group = putString(group, objPath[shared:])
			index, ok := valueIndex[string(r.value)] // nonescaping
			if !ok {
				index = len(values)
				values = append(values, r.value)
				valueIndex[string(r.value)] = index // escaping
			}
			group = putUvarint(group, index)
			prevObjPath = objPath
		}
		groups = putUvarint(groups, first.typeIndex)
		groups = putString(groups, first.pkgPath)
		groups = putUvarint(groups, j-i)
		groups = putBytes(groups, group)
		i = j
	}

	buf := []byte(factsMagic)
	buf = putUvarint(buf, len(values))
	for _, value := range values {
		buf = putBytes(buf, value)
	}
	return append(buf, groups...)
}

// commonPrefixLen returns the length of the common prefix of x and y.
func commonPrefixLen(x, y string) int {
	n := min(len(x), len(y))
	for i := range n {
		if x[i] != y[i] {
			return i
		}
	}
	return n
}

// String is provided only for debugging, and must not be called
// concurrent with any Import/Export method.
func (s *factSet) String() string {
	var buf bytes.Buffer
	buf.WriteString("{")
	for k, v := range s.m {
		if buf.Len() > 1 {
			buf.WriteString(", ")
		}
		if k.obj != nil {
			buf.WriteString(k.obj.String())
		} else {
			buf.WriteString(k.pkg.Path())
		}
		fmt.Fprintf(&buf, ": %v", s.get(v))
	}
	buf.WriteString("}")
	return buf.String()
}
