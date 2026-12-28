// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package reflectdata

import (
	"cmd/compile/internal/types"
	"cmd/internal/obj"
	"testing"
)

func TestSetTypeInfo(t *testing.T) {
	var sym obj.LSym
	first := new(types.Type)
	setTypeInfo(&sym, first)
	info := sym.TypeInfo()
	if info == nil || info.Type != first {
		t.Fatal("missing type information on the resolved symbol")
	}

	// Distinct type nodes can resolve to the same linker symbol.
	setTypeInfo(&sym, new(types.Type))
	if sym.TypeInfo() != info || info.Type != first {
		t.Fatal("second request replaced the original type information")
	}
}
