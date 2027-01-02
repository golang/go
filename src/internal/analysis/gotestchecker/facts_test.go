// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package gotestchecker_test

import (
	"bytes"
	"encoding/gob"
	"fmt"
	"go/analysis"
	"go/ast"
	"go/parser"
	"go/token"
	"go/types"
	"reflect"
	"slices"
	"strings"
	"testing"

	"internal/analysis/gotestchecker"
)

type testFact struct{ N int }

func (*testFact) AFact() {}

func (f *testFact) String() string { return fmt.Sprintf("testFact(%d)", f.N) }

// An ifaceFact is a fact with an interface-typed field.
type ifaceFact struct{ V any }

func (*ifaceFact) AFact() {}

func (f *ifaceFact) String() string { return fmt.Sprintf("ifaceFact(%v)", f.V) }

type ifaceValue struct{ N int }

// TestFactsTwoHops checks the encoding of fact sets (see facts.go)
// across two hops of the import graph, c -> b -> a: facts exported by
// a, decoded (lazily) by b, re-exported by b (by copying, without
// decoding), and decoded by c; and the pruning of facts that are not
// re-exported (package facts, and facts about package-level non-type
// objects, of dependencies).
func TestFactsTwoHops(t *testing.T) {
	gob.Register(ifaceValue{})
	factTypes := []analysis.Fact{new(testFact), new(ifaceFact)}

	// Type-check the packages from source.
	fset := token.NewFileSet()
	pkgs := make(map[string]*types.Package)
	check := func(path, src string) *types.Package {
		t.Helper()
		f, err := parser.ParseFile(fset, path+".go", src, 0)
		if err != nil {
			t.Fatal(err)
		}
		conf := types.Config{Importer: importerFunc(func(path string) (*types.Package, error) {
			return pkgs[path], nil
		})}
		pkg, err := conf.Check(path, fset, []*ast.File{f}, nil)
		if err != nil {
			t.Fatal(err)
		}
		pkgs[path] = pkg
		return pkg
	}
	a := check("a", `package a; type T struct{ F int }; func (T) M() {}; func G() {}`)
	b := check("b", `package b; import "a"; type U struct{ a.T }; func H() a.T { return a.T{} }`)
	c := check("c", `package c; import "b"; var _ b.U`)

	T := a.Scope().Lookup("T").(*types.TypeName)
	F := T.Type().Underlying().(*types.Struct).Field(0)
	M, _, _ := types.LookupFieldOrMethod(T.Type(), false, a, "M")
	G := a.Scope().Lookup("G")
	H := b.Scope().Lookup("H")
	names := map[types.Object]string{T: "a.T", F: "a.T.F", M: "a.T.M", G: "a.G", H: "b.H"}

	// decode returns the fact set of pkg, given the encoded fact
	// sets of its imports.
	decode := func(pkg *types.Package, imports map[string][]byte) *gotestchecker.FactSet {
		t.Helper()
		set, err := gotestchecker.DecodeFacts(pkg, pkgs, factTypes, imports)
		if err != nil {
			t.Fatal(err)
		}
		return set
	}

	// encode encodes the fact set, and checks the numbers of facts
	// about the package itself (own) and its dependencies (deps).
	encode := func(set *gotestchecker.FactSet, wantOwn, wantDeps int) []byte {
		t.Helper()
		data, own, deps := set.Encode()
		if own != wantOwn || deps != wantDeps {
			t.Errorf("Encode: own=%d deps=%d, want %d, %d", own, deps, wantOwn, wantDeps)
		}
		return data
	}

	// want checks that the fact set contains exactly the facts
	// described by want, one per line, in any order.
	want := func(set *gotestchecker.FactSet, want string) {
		t.Helper()
		allTypes := map[reflect.Type]bool{
			reflect.TypeFor[*testFact]():  true,
			reflect.TypeFor[*ifaceFact](): true,
		}
		var got []string
		for _, f := range set.AllObjectFacts(allTypes) {
			got = append(got, fmt.Sprintf("%s: %v", names[f.Object], f.Fact))
		}
		for _, f := range set.AllPackageFacts(allTypes) {
			got = append(got, fmt.Sprintf("package %s: %v", f.Package.Path(), f.Fact))
		}
		slices.Sort(got)
		var wantLines []string
		for line := range strings.Lines(want) {
			if line := strings.TrimSpace(line); line != "" {
				wantLines = append(wantLines, line)
			}
		}
		slices.Sort(wantLines)
		if !slices.Equal(got, wantLines) {
			t.Errorf("got facts:\n%s\nwant:\n%s", strings.Join(got, "\n"), strings.Join(wantLines, "\n"))
		}
	}

	// Package a exports facts about its objects and itself.
	setA := decode(a, nil)
	setA.ExportObjectFact(T, &ifaceFact{V: ifaceValue{N: 1}})
	setA.ExportObjectFact(F, &testFact{2})
	setA.ExportObjectFact(M, &testFact{3})
	setA.ExportObjectFact(G, &testFact{4})
	setA.ExportPackageFact(&testFact{5})
	dataA := encode(setA, 5, 0)

	// Package b sees all of a's facts, and exports one of its own.
	setB := decode(b, map[string][]byte{"a": dataA})
	setB.ExportObjectFact(H, &testFact{6})
	dataB := encode(setB, 1, 3)
	// b re-exported a's facts without decoding them.
	// (This check must precede want(setB, ...), which decodes them.)
	for _, obj := range []types.Object{F, M} {
		if present, decoded := setB.Decoded(obj, new(testFact)); !present || decoded {
			t.Errorf("in b: fact for %v: present=%t, decoded=%t; want true, false", obj, present, decoded)
		}
	}
	want(setB, `
		a.G: testFact(4)
		a.T: ifaceFact({1})
		a.T.F: testFact(2)
		a.T.M: testFact(3)
		b.H: testFact(6)
		package a: testFact(5)`)

	// Package c sees a's facts about types and their members
	// (re-exported by b), and b's own, but not a's facts about
	// other package-level objects, nor its package facts.
	setC := decode(c, map[string][]byte{"b": dataB})
	want(setC, `
		a.T: ifaceFact({1})
		a.T.F: testFact(2)
		a.T.M: testFact(3)
		b.H: testFact(6)`)
}

type importerFunc func(path string) (*types.Package, error)

func (f importerFunc) Import(path string) (*types.Package, error) { return f(path) }

// TestFactEncoding checks, by a round trip from package a to an
// importer, the encoding of fact sets (see facts.go): that values of
// types supported by fob, and by gob (including values whose interface
// fields hold values of other types), are decoded correctly, each
// alone, in any order; that facts of two types about one object are
// distinct; that facts about a package unknown to the importer are
// discarded; and that decoding truncated or corrupt data does not panic.
func TestFactEncoding(t *testing.T) {
	gob.Register(ifaceValue{})
	factTypes := []analysis.Fact{new(testFact), new(ifaceFact)} // (fob, gob)

	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, "a.go", `package a; type T int; func (T) M() {}; func (T) N() {}; func (T) O() {}`, 0)
	if err != nil {
		t.Fatal(err)
	}
	a, err := new(types.Config).Check("a", fset, []*ast.File{f}, nil)
	if err != nil {
		t.Fatal(err)
	}
	T := a.Scope().Lookup("T").(*types.TypeName)
	method := func(name string) types.Object {
		obj, _, _ := types.LookupFieldOrMethod(T.Type(), false, a, name)
		return obj
	}
	M, N, O := method("M"), method("N"), method("O")

	// Package a exports facts of both types, some with equal values.
	setA, err := gotestchecker.DecodeFacts(a, nil, factTypes, nil)
	if err != nil {
		t.Fatal(err)
	}
	facts := []struct {
		obj  types.Object
		fact analysis.Fact
	}{
		{T, &ifaceFact{V: ifaceValue{N: 1}}},
		{M, &testFact{1}},
		{N, &testFact{1}},
		{O, &testFact{2}},
		{M, &ifaceFact{V: 3}},
		{N, &ifaceFact{V: ifaceValue{N: 2}}},
		{O, &ifaceFact{}},
	}
	for _, f := range facts {
		setA.ExportObjectFact(f.obj, f.fact)
	}
	setA.ExportPackageFact(&testFact{4})
	data, _, _ := setA.Encode()

	decode := func(imports map[string]*types.Package, data []byte) (*gotestchecker.FactSet, error) {
		return gotestchecker.DecodeFacts(types.NewPackage("b", "b"), imports, factTypes, map[string][]byte{"a": data})
	}

	// An importer of a decodes each fact alone, in reverse order.
	setB, err := decode(map[string]*types.Package{"a": a}, data)
	if err != nil {
		t.Fatal(err)
	}
	for _, f := range slices.Backward(facts) {
		got := reflect.New(reflect.TypeOf(f.fact).Elem()).Interface().(analysis.Fact)
		if !setB.ImportObjectFact(f.obj, got) {
			t.Errorf("no %T fact for %v", f.fact, f.obj)
		} else if !reflect.DeepEqual(got, f.fact) {
			t.Errorf("%T fact for %v: got %v, want %v", f.fact, f.obj, got, f.fact)
		}
	}
	if got := new(testFact); !setB.ImportPackageFact(a, got) || got.N != 4 {
		t.Errorf("package fact for a: got %v, want testFact(4)", got)
	}

	// An importer that does not know package a discards its facts.
	setB, err = decode(map[string]*types.Package{}, data)
	if err != nil {
		t.Fatal(err)
	}
	if got := new(testFact); setB.ImportObjectFact(M, got) {
		t.Errorf("importer unaware of a has fact for a.T.M: %v", got)
	}

	// Decoding truncated or corrupt data must not panic.
	imports := map[string]*types.Package{"a": a}
	for i := range data {
		decode(imports, data[:i])
		corrupt := bytes.Clone(data)
		corrupt[i] ^= 0xff
		decode(imports, corrupt)
	}
}

// BenchmarkFacts measures the encoding and decoding of the facts of a
// package with many methods, whose facts have few distinct values (like
// those of nilness).
func BenchmarkFacts(b *testing.B) {
	// Synthesize a large Go source file.
	const ntypes, nmethods = 200, 20
	var src strings.Builder
	src.WriteString("package a\n")
	for i := range ntypes {
		fmt.Fprintf(&src, "type T%d int\n", i)
		for j := range nmethods {
			fmt.Fprintf(&src, "func (T%d) M%d() {}\n", i, j)
		}
	}

	// Parse and type-check it.
	fset := token.NewFileSet()
	f, err := parser.ParseFile(fset, "a.go", src.String(), 0)
	if err != nil {
		b.Fatal(err)
	}
	a, err := new(types.Config).Check("a", fset, []*ast.File{f}, nil)
	if err != nil {
		b.Fatal(err)
	}
	factTypes := []analysis.Fact{new(testFact)}
	setA, err := gotestchecker.DecodeFacts(a, nil, factTypes, nil)
	if err != nil {
		b.Fatal(err)
	}
	for i := range ntypes {
		T := a.Scope().Lookup(fmt.Sprintf("T%d", i)).Type().(*types.Named)
		for j := range T.NumMethods() {
			setA.ExportObjectFact(T.Method(j), &testFact{(i + j) % 5})
		}
	}
	data, _, _ := setA.Encode()

	b.Run("encode", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			setA.Encode()
		}
	})

	b.Run("decode", func(b *testing.B) {
		var (
			pkg       = types.NewPackage("b", "b")
			imports   = map[string]*types.Package{"a": a}
			encodings = map[string][]byte{"a": data}
		)
		b.ReportAllocs()
		for b.Loop() {
			if _, err := gotestchecker.DecodeFacts(pkg, imports, factTypes, encodings); err != nil {
				b.Fatal(err)
			}
		}
	})
}
