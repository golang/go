// Copyright 2022 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package types_test

import (
	"sync"
	"testing"

	. "go/types"
)

func BenchmarkNamed(b *testing.B) {
	const src = `
package p

type T struct {
	P int
}

func (T) M(int) {}
func (T) N() (i int) { return }

type G[P any] struct {
	F P
}

func (G[P]) M(P) {}
func (G[P]) N() (p P) { return }

type Inst = G[int]
	`
	pkg := mustTypecheck(src, nil, nil)

	var (
		T        = pkg.Scope().Lookup("T").Type()
		G        = pkg.Scope().Lookup("G").Type()
		SrcInst  = pkg.Scope().Lookup("Inst").Type()
		UserInst = mustInstantiate(b, G, Typ[Int])
	)

	tests := []struct {
		name string
		typ  Type
	}{
		{"nongeneric", T},
		{"generic", G},
		{"src instance", SrcInst},
		{"user instance", UserInst},
	}

	b.Run("Underlying", func(b *testing.B) {
		for _, test := range tests {
			b.Run(test.name, func(b *testing.B) {
				// Access underlying once, to trigger any lazy calculation.
				_ = test.typ.Underlying()
				b.ResetTimer()
				for b.Loop() {
					_ = test.typ.Underlying()
				}
			})
		}
	})

	b.Run("NewMethodSet", func(b *testing.B) {
		for _, test := range tests {
			b.Run(test.name, func(b *testing.B) {
				// Access underlying once, to trigger any lazy calculation.
				_ = NewMethodSet(test.typ)
				b.ResetTimer()
				for b.Loop() {
					_ = NewMethodSet(test.typ)
				}
			})
		}
	})
}

func mustInstantiate(tb testing.TB, orig Type, targs ...Type) Type {
	inst, err := Instantiate(nil, orig, targs, true)
	if err != nil {
		tb.Fatal(err)
	}
	return inst
}

// Test that types do not expand infinitely, as in go.dev/issue/52715.
func TestFiniteTypeExpansion(t *testing.T) {
	t.Parallel()
	const src = `
package p

type Tree[T any] struct {
	*Node[T]
}

func (*Tree[R]) N(r R) R { return r }

type Node[T any] struct {
	*Tree[T]
}

func (Node[Q]) M(Q) {}

type Inst = *Tree[int]
`

	pkg := mustTypecheck(src, nil, nil)

	firstFieldType := func(n *Named) *Named {
		return n.Underlying().(*Struct).Field(0).Type().(*Pointer).Elem().(*Named)
	}

	Inst := Unalias(pkg.Scope().Lookup("Inst").Type()).(*Pointer).Elem().(*Named)
	Node := firstFieldType(Inst)
	Tree := firstFieldType(Node)
	if !Identical(Inst, Tree) {
		t.Fatalf("Not a cycle: got %v, want %v", Tree, Inst)
	}
	if Inst != Tree {
		t.Errorf("Duplicate instances in cycle: %s (%p) -> %s (%p) -> %s (%p)", Inst, Inst, Node, Node, Tree, Tree)
	}
}

// TestMethodOrdering is a simple test verifying that the indices of methods of
// a named type remain the same as long as the same source and AddMethod calls
// are presented to the type checker in the same order (go.dev/issue/61298).
func TestMethodOrdering(t *testing.T) {
	t.Parallel()
	const src = `
package p

type T struct{}

func (T) a() {}
func (T) c[X any](x X) {}
func (T) b() {}
`
	// should get the same method order each time
	var methods []string
	for i := 0; i < 5; i++ {
		// collect T methods as provided in src
		pkg := mustTypecheck(src, nil, nil)
		T := pkg.Scope().Lookup("T").Type().(*Named)

		// add a few more methods manually
		for _, name := range []string{"foo", "bar", "bal"} {
			m := NewFunc(nopos, pkg, name, nil /* don't care about signature */)
			T.AddMethod(m)
		}

		// check method order
		if i == 0 {
			// first round: collect methods in given order
			methods = make([]string, T.NumMethods())
			for j := range methods {
				methods[j] = T.Method(j).Name()
			}
		} else {
			// successive rounds: methods must appear in the same order
			if got := T.NumMethods(); got != len(methods) {
				t.Errorf("got %d methods, want %d", got, len(methods))
				continue
			}
			for j, m := range methods {
				if got := T.Method(j).Name(); got != m {
					t.Errorf("got method %s, want %s", got, m)
				}
			}
		}
	}
}

// TestMethodExpansionNoDeadlock verifies that Named.Method does not deadlock
// when expanding a generic method whose constraint inspects the receiver's
// underlying type (or another instantiated type's underlying type), and that
// concurrent Method calls return canonical *Func objects without racing.
func TestMethodExpansionNoDeadlock(t *testing.T) {
	t.Parallel()
	const src = `
package p

type G[P any] struct{ x P }
func (G[P]) M1[Q G[P]]() {}
func (G[P]) M2[Q interface{ comparable; G[P] }]() {}

type A[P any] struct{ x P }
type B[P any] struct{ x P }
func (A[P]) M[Q B[P]]() {}
func (B[P]) M[Q A[P]]() {}
type Pair[P any] struct {
	a *A[P]
	b *B[P]
}
`
	pkg := mustTypecheck(src, nil, nil)
	G := pkg.Scope().Lookup("G").Type().(*Named)

	// Calling Method directly after Instantiate (before Underlying is resolved)
	// must not self-deadlock on Named.mu when subst's interface completion
	// calls t.Underlying() -> t.resolveUnderlying().
	inst := mustInstantiate(t, G, Typ[Int]).(*Named)
	for i := range inst.NumMethods() {
		m := inst.Method(i)
		if _, err := Instantiate(nil, m.Type(), []Type{inst}, true); err != nil {
			t.Errorf("Instantiate(%s.%s, [%s]) failed: %v", inst, m.Name(), inst, err)
		}
	}

	// Concurrent Method and Underlying calls on a fresh instance must not race
	// on inst.ctxt or return distinct *Func objects for the same method index.
	instConc := mustInstantiate(t, G, Typ[Int]).(*Named)
	const workers = 4
	n := instConc.NumMethods()
	got := make([][]*Func, workers)
	start := make(chan struct{})
	var wg sync.WaitGroup
	wg.Go(func() {
		<-start
		_ = instConc.Underlying()
	})
	for w := range workers {
		got[w] = make([]*Func, n)
		wg.Go(func() {
			<-start
			for i := range n {
				// Vary order across workers so different methods expand concurrently.
				idx := (i + w) % n
				got[w][idx] = instConc.Method(idx)
			}
		})
	}
	close(start)
	wg.Wait()
	for i := range n {
		for w := 1; w < workers; w++ {
			if got[w][i] != got[0][i] {
				t.Errorf("Method(%d) returned distinct *Func pointers: %p vs %p", i, got[w][i], got[0][i])
			}
		}
	}

	// Mutually referencing instances sharing a Context must not AB/BA deadlock
	// when expanding their methods concurrently. Extracting a and b from
	// Pair[int] guarantees they share Pair[int]'s expansion Context while both
	// still have unresolved underlying types.
	pair := mustInstantiate(t, pkg.Scope().Lookup("Pair").Type(), Typ[Int]).(*Named)
	pairStruct := pair.Underlying().(*Struct)
	a := pairStruct.Field(0).Type().(*Pointer).Elem().(*Named)
	b := pairStruct.Field(1).Type().(*Pointer).Elem().(*Named)
	var mA, mB *Func
	start2 := make(chan struct{})
	var wg2 sync.WaitGroup
	wg2.Go(func() {
		<-start2
		mA = a.Method(0)
	})
	wg2.Go(func() {
		<-start2
		mB = b.Method(0)
	})
	close(start2)
	wg2.Wait()
	// Confirm each method's constraint actually resolved to the other instance.
	if gotB := mA.Type().(*Signature).TypeParams().At(0).Constraint().Underlying().(*Interface).EmbeddedType(0); gotB != b {
		t.Errorf("A.M constraint embedded %v (%p), want %v (%p)", gotB, gotB, b, b)
	}
	if gotA := mB.Type().(*Signature).TypeParams().At(0).Constraint().Underlying().(*Interface).EmbeddedType(0); gotA != a {
		t.Errorf("B.M constraint embedded %v (%p), want %v (%p)", gotA, gotA, a, a)
	}
}
