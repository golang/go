// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package loader

func (l *Loader) StdPackages() map[string]bool {
	std := make(map[string]bool)
	for _, r := range l.objs {
		if r != nil && r != l.extReader && r.Std() {
			std[r.unit.Lib.Pkg] = true
		}
	}
	return std
}

// LogosIsContentAddressable reports whether symbol i belongs to an object
// file's Hashed64 or Hashed content-addressable symbol table (covering short
// literal-pool symbols such as $f32.*, $f64.*, $i32.*, $i64.*, $i128.* as well
// as longer content-hashed gclocals·/gcargs· bitmaps).
func (l *Loader) LogosIsContentAddressable(i Sym) bool {
	if i == 0 || l.IsExternal(i) {
		return false
	}
	r, li := l.toLocal(i)
	start := uint32(r.ndef)
	end := start + uint32(r.nhashed64def+r.nhasheddef)
	return start <= li && li < end
}
