// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package types2

import "testing"

func TestComptimeMetaUnknownTypeCache(t *testing.T) {
	cur := Type(Typ[Int])
	for range 4 {
		ptr := NewPointer(cur)
		st := NewStruct([]*Var{
			NewField(nopos, nil, "L", ptr, false),
			NewField(nopos, nil, "R", ptr, false),
		}, nil)
		cur = NewNamed(NewTypeName(nopos, nil, "Node", nil), st, nil)
	}
	cache := make(map[Type]bool)
	if logosHasUnknownTypeCached(cur, cache) {
		t.Fatal("expected concrete diamond struct DAG to remain concrete through the shared cache")
	}
	if unknown, ok := cache[cur]; !ok || unknown {
		t.Fatalf("cache[%T] = %v, %v, want false, true", cur, unknown, ok)
	}
}
