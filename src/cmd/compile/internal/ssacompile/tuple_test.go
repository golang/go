// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ssacompile

import (
	"testing"

	"cmd/compile/internal/ssa/ssaop"
	"cmd/compile/internal/types"
)

// The surviving selector must be as wide as its widest duplicate.
func TestTightenTupleSelectorsWidth(t *testing.T) {
	c := testConfig(t)
	i32, i64 := c.config.Types.Int32, c.config.Types.Int64
	for _, tt := range []struct {
		name string
		a, b *types.Type
	}{
		{"narrow first", i32, i64},
		{"wide first", i64, i32},
	} {
		t.Run(tt.name, func(t *testing.T) {
			fun := c.Fun("entry",
				Bloc("entry",
					Valu("mem", ssaop.OpInitMem, types.TypeMem, 0, nil),
					Valu("x", ssaop.OpArg, i64, 0, nil),
					Valu("mul", ssaop.OpMul64uhilo, types.NewTuple(i64, i64), 0, nil, "x", "x"),
					Valu("a", ssaop.OpSelect1, tt.a, 0, nil, "mul"),
					Valu("b", ssaop.OpSelect1, tt.b, 0, nil, "mul"),
					Exit("mem")))
			tightenTupleSelectors(fun.f)
			CheckFunc(fun.f)

			a, b := fun.values["a"], fun.values["b"]
			if b.Op != ssaop.OpCopy || b.Args[0] != a {
				t.Fatalf("b = %s, want copy of %s", b.LongString(), a)
			}
			if a.Type.Size() != 8 {
				t.Errorf("a = %s, want an 8-byte type", a.LongString())
			}
		})
	}
}
