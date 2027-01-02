// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Verify that struct literal keys respect selector precedence:
// a method at a shallower depth shadows a promoted field at a
// deeper depth, and ambiguous selectors are rejected.

package p

type A struct{ f int }

type B struct{ A }

func (B) f() int { return 0 }

type BP struct{ A }

func (*BP) f() int { return 0 }

type AliasB = B

type G[T any] struct{ A }

func (G[T]) f() int { return 0 }

type C struct{ B }

type CP struct{ BP }

type D struct {
	B
	f int
}

type M struct{ x int }

func (M) m()   {}
func (*M) mp() {}

type A2 struct{ f int }

type Mf struct{}

func (Mf) f() {}

type If interface{ f() }

type Amb1 struct {
	A
	A2
}

type Amb2 struct {
	A
	Mf
}

type Amb3 struct {
	A
	If
}

type WrapA struct{ A }

type IWins struct {
	If
	WrapA
}

func _() {
	// Value-receiver method on B shadows promoted field A.f.
	_ = B{f /* ERROR "f is not a field" */ : 0}
	_ = &B{f /* ERROR "f is not a field" */ : 0}
	var _ B = {f /* ERROR "f is not a field" */ : 0}
	var _ *B = {f /* ERROR "f is not a field" */ : 0}
	_ = []*B{{f /* ERROR "f is not a field" */ : 0}}

	// Initializing via the embedded field A directly or unkeyed is valid.
	_ = B{A: A{f: 0}}
	_ = B{A{0}}

	// Pointer-receiver method on *BP also shadows promoted field A.f.
	_ = BP{f /* ERROR "f is not a field" */ : 0}
	_ = &BP{f /* ERROR "f is not a field" */ : 0}

	// Alias and generic named struct types.
	_ = AliasB{f /* ERROR "f is not a field" */ : 0}
	_ = G[int]{f /* ERROR "f is not a field" */ : 0}

	// Embedded struct with method shadows deeper field.
	_ = C{f /* ERROR "f is not a field" */ : 0}
	_ = CP{f /* ERROR "f is not a field" */ : 0}

	// Direct field on outer struct wins over embedded method.
	_ = D{f: 0}

	// Direct methods with no matching field.
	_ = M{m /* ERROR "m is not a field" */ : 0}
	_ = M{mp /* ERROR "mp is not a field" */ : 0}

	// Ambiguous selectors at the same depth.
	_ = Amb1{f /* ERROR "ambiguous selector f in struct literal of type Amb1" */ : 0}
	_ = Amb2{f /* ERROR "ambiguous selector f in struct literal of type Amb2" */ : 0}
	_ = Amb3{f /* ERROR "ambiguous selector f in struct literal of type Amb3" */ : 0}

	// Embedded interface method wins over deeper promoted field.
	_ = IWins{f /* ERROR "f is not a field" */ : 0}

	// Case-folded suggestions must not suggest a method or shadowed field.
	_ = B{F /* ERRORx `unknown field F in struct literal of type B$` */ : 0}
	_ = M{Mp /* ERRORx `unknown field Mp in struct literal of type M$` */ : 0}
}

func _[P interface {
	~struct{ A }
	f() int
}]() {
	_ = P{f /* ERROR "f is not a field" */ : 0}
	_ = P{A: A{f: 0}}
}

func _[P ~struct{ A }]() {
	_ = P{f: 0}
}
