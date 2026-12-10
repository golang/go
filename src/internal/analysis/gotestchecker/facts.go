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

import (
	"bytes"
	"encoding/gob"
	"fmt"
	"go/analysis"
	"go/types"
	"io"
	"log"
	"reflect"
	"sort"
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
	pkg       *types.Package
	factTypes map[reflect.Type]bool // types of Analyzer.FactTypes

	// statistics of imported facts
	records   int // number of fact records read from the imports
	discarded int // number of those discarded (see [newFactSet])

	mu sync.Mutex
	m  map[factKey]analysis.Fact
}

type factKey struct {
	pkg *types.Package
	obj types.Object // (object facts only)
	t   reflect.Type
}

// checkExport panics if a fact exported by the analyzer is nil or its
// type is not among the analyzer's FactTypes.
func (s *factSet) checkExport(fact analysis.Fact) {
	if !s.factTypes[reflect.TypeOf(fact)] {
		panic(fmt.Sprintf("in package %s: can't export %T fact: type is not among the analyzer's FactTypes", s.pkg, fact))
	}
	if reflect.ValueOf(fact).IsNil() { // (fact types are pointers)
		panic(fmt.Sprintf("in package %s: can't export nil %T fact", s.pkg, fact))
	}
}

// ImportObjectFact implements analysis.Pass.ImportObjectFact.
func (s *factSet) ImportObjectFact(obj types.Object, ptr analysis.Fact) bool {
	key := factKey{pkg: obj.Pkg(), obj: obj, t: reflect.TypeOf(ptr)}
	s.mu.Lock()
	defer s.mu.Unlock()
	if v, ok := s.m[key]; ok {
		reflect.ValueOf(ptr).Elem().Set(reflect.ValueOf(v).Elem())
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
	s.checkExport(fact)
	key := factKey{pkg: obj.Pkg(), obj: obj, t: reflect.TypeOf(fact)}
	s.mu.Lock()
	s.m[key] = fact // clobber any existing entry
	s.mu.Unlock()
}

func (s *factSet) AllObjectFacts(filter map[reflect.Type]bool) []analysis.ObjectFact {
	var facts []analysis.ObjectFact
	s.mu.Lock()
	for k, v := range s.m {
		if k.obj != nil && filter[k.t] {
			facts = append(facts, analysis.ObjectFact{Object: k.obj, Fact: v})
		}
	}
	s.mu.Unlock()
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
		reflect.ValueOf(ptr).Elem().Set(reflect.ValueOf(v).Elem())
		return true
	}
	return false
}

// ExportPackageFact implements analysis.Pass.ExportPackageFact.
func (s *factSet) ExportPackageFact(fact analysis.Fact) {
	s.checkExport(fact)
	key := factKey{pkg: s.pkg, t: reflect.TypeOf(fact)}
	s.mu.Lock()
	s.m[key] = fact // clobber any existing entry
	s.mu.Unlock()
}

func (s *factSet) AllPackageFacts(filter map[reflect.Type]bool) []analysis.PackageFact {
	var facts []analysis.PackageFact
	s.mu.Lock()
	for k, v := range s.m {
		if k.obj == nil && filter[k.t] {
			facts = append(facts, analysis.PackageFact{Package: k.pkg, Fact: v})
		}
	}
	s.mu.Unlock()
	return facts
}

// gobFact is the Gob declaration of a serialized fact.
type gobFact struct {
	PkgPath string          // path of package
	Object  objectpath.Path // optional path of object relative to package itself
	Fact    analysis.Fact   // type and value of user-defined Fact
}

// newFactSet returns the set of facts relevant to the analysis of
// package pkg by an analyzer with the specified fact types, which must
// be pointers, decoding the facts of pkg's direct imports. The
// encodings map holds the encoded fact set of each direct import,
// keyed by package path; an import with no facts may be absent or have
// an empty encoding.
//
// A fact about a package (perhaps an indirect dependency) not in the
// imports map, which is typically the package map of the importer used
// to type-check pkg, is discarded: such a package cannot be the owner
// of an object or package that an analyzer could query, so facts about
// it are of no use. So is a fact about an object that cannot be found.
// The set records the number of facts read and discarded.
func newFactSet(pkg *types.Package, factTypes []analysis.Fact, imports map[string]*types.Package, encodings map[string][]byte) (*factSet, error) {
	s := &factSet{
		pkg:       pkg,
		factTypes: make(map[reflect.Type]bool),
		m:         make(map[factKey]analysis.Fact), // one big bucket
	}
	for _, f := range factTypes {
		s.factTypes[reflect.TypeOf(f)] = true
		registerFactType(f)
	}

	// Facts may describe indirectly imported packages, or their objects.
	for path, data := range encodings {
		if len(data) == 0 {
			continue // no facts
		}
		var gobFacts []gobFact
		if err := gob.NewDecoder(bytes.NewReader(data)).Decode(&gobFacts); err != nil {
			return nil, fmt.Errorf("decoding facts for %q: %v", path, err)
		}
		s.records += len(gobFacts)
		for _, f := range gobFacts {
			factPkg := imports[f.PkgPath] // possibly an indirect dependency
			if factPkg == nil {
				// Fact relates to a dependency that was
				// unused in this translation unit. Skip.
				s.discarded++
				continue
			}
			key := factKey{pkg: factPkg, t: reflect.TypeOf(f.Fact)}
			if f.Object != "" {
				obj, err := objectpath.Object(factPkg, f.Object)
				if err != nil {
					// (most likely due to unexported object)
					// TODO(adonovan): audit for other possibilities.
					s.discarded++
					continue
				}
				key.obj = obj
			}
			s.m[key] = f.Fact
		}
	}
	return s, nil
}

// Encode encodes a set of facts to a memory buffer. It also returns
// the number of facts encoded about the package itself (own) and
// re-exported about objects of its dependencies (deps).
//
// It may fail if one of the Facts could not be gob-encoded, but this is
// a sign of a bug in an Analyzer.
func (s *factSet) Encode() (data []byte, own, deps int) {
	encoder := new(objectpath.Encoder)

	// TODO(adonovan): opt: use a more efficient encoding
	// that avoids repeating PkgPath for each fact.

	// Gather all facts, including those from imported packages.
	var gobFacts []gobFact

	s.mu.Lock()
	for k, fact := range s.m {
		if debugFacts {
			log.Printf("%v => %s\n", k, fact)
		}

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
		// TODO(adonovan): opt: implement "shallow" facts.
		if k.pkg != s.pkg {
			if k.obj == nil {
				continue // imported package fact
			}
			if _, isType := k.obj.(*types.TypeName); !isType &&
				k.obj.Parent() == k.obj.Pkg().Scope() {
				continue // imported fact about package-level non-type object
			}
		}

		var object objectpath.Path
		if k.obj != nil {
			path, err := encoder.For(k.obj)
			if err != nil {
				if debugFacts {
					log.Printf("discarding fact %s about %s\n", fact, k.obj)
				}
				continue // object not accessible from package API; discard fact
			}
			object = path
		}
		gobFacts = append(gobFacts, gobFact{
			PkgPath: k.pkg.Path(),
			Object:  object,
			Fact:    fact,
		})
		if k.pkg == s.pkg {
			own++
		} else {
			deps++
		}
	}
	s.mu.Unlock()

	// Sort facts by (package, object, type) for determinism.
	sort.Slice(gobFacts, func(i, j int) bool {
		x, y := gobFacts[i], gobFacts[j]
		if x.PkgPath != y.PkgPath {
			return x.PkgPath < y.PkgPath
		}
		if x.Object != y.Object {
			return x.Object < y.Object
		}
		tx := reflect.TypeOf(x.Fact)
		ty := reflect.TypeOf(y.Fact)
		if tx != ty {
			return tx.String() < ty.String()
		}
		return false // equal
	})

	var buf bytes.Buffer
	if len(gobFacts) > 0 {
		if err := gob.NewEncoder(&buf).Encode(gobFacts); err != nil {
			// Fact encoding should never fail. Identify the culprit.
			for _, gf := range gobFacts {
				if err := gob.NewEncoder(io.Discard).Encode(gf); err != nil {
					fact := gf.Fact
					pkgpath := reflect.TypeOf(fact).Elem().PkgPath()
					log.Panicf("internal error: gob encoding of analysis fact %s failed: %v; please report a bug against fact %T in package %q",
						fact, err, fact, pkgpath)
				}
			}
		}
	}

	if debugFacts {
		log.Printf("package %q: encode %d facts, %d bytes\n",
			s.pkg.Path(), len(gobFacts), buf.Len())
	}

	return buf.Bytes(), own, deps
}

// String is provided only for debugging, and must not be called
// concurrent with any Import/Export method.
func (s *factSet) String() string {
	var buf bytes.Buffer
	buf.WriteString("{")
	for k, f := range s.m {
		if buf.Len() > 1 {
			buf.WriteString(", ")
		}
		if k.obj != nil {
			buf.WriteString(k.obj.String())
		} else {
			buf.WriteString(k.pkg.Path())
		}
		fmt.Fprintf(&buf, ": %v", f)
	}
	buf.WriteString("}")
	return buf.String()
}
