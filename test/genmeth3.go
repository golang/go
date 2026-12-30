// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// A generic method hides a promoted method of the same name, both
// statically and at run time (go.dev/issue/84341).

package main

import (
	"fmt"
	"reflect"
)

type I interface{ M() }

type E struct{}

func (E) M() {}

// T declares a generic M, which hides the promoted E.M.
type T struct{ E }

func (T) M[P any]() {}

// PT declares a generic M with a pointer receiver.
type PT struct{ E }

func (*PT) M[P any]() {}

// U embeds T, so it must not promote E.M either.
type U struct{ T }

// GT is generic; GT[int] declares a generic M, hiding E.M.
type GT[P any] struct{ E }

func (GT[P]) M[Q any]() {}

// G has a generic M; V embeds G and E side by side, making M ambiguous.
type G struct{}

func (G) M[P any]() {}

type V struct {
	G
	E
}

// T2 declares a generic String, which hides the promoted E2.String.
type E2 struct{}

func (E2) String() string { return "E2" }

type T2 struct{ E2 }

func (T2) String[P any]() string { return "T2" }

func implementsI(x any) bool {
	_, ok := x.(I)
	return ok
}

func main() {
	for _, x := range []any{T{}, &T{}, PT{}, &PT{}, U{}, &U{}, GT[int]{}, &GT[int]{}, V{}, &V{}} {
		name := fmt.Sprintf("%T", x)
		if implementsI(x) {
			panic(name + " implements I")
		}
		if _, ok := reflect.TypeOf(x).MethodByName("M"); ok {
			panic("reflect: " + name + " has method M")
		}
	}

	// fmt must not find a String method hidden by a generic String.
	if _, ok := any(T2{}).(fmt.Stringer); ok {
		panic("T2 implements fmt.Stringer")
	}
	// The embedded E2 field is still formatted with its own String method.
	if got := fmt.Sprint(T2{}); got != "{E2}" {
		panic(fmt.Sprintf("fmt.Sprint(T2{}) = %q, want {E2}", got))
	}
}
