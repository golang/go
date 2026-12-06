// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package traceviewer

import (
	"internal/trace"
	"testing"
)

func TestBuildProfileFunctions(t *testing.T) {
	stack := []trace.StackFrame{
		{PC: 1, File: "a", Func: "bc"},
		{PC: 2, File: "ab", Func: "c"},
	}
	p := BuildProfile([]ProfileRecord{{Stack: stack}})
	for i, loc := range p.Sample[0].Location {
		fn := loc.Line[0].Function
		if fn.Filename != stack[i].File || fn.Name != stack[i].Func {
			t.Errorf("frame %d: got %s in %s, want %s in %s", i, fn.Name, fn.Filename, stack[i].Func, stack[i].File)
		}
	}
}
