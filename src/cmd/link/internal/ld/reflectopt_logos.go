// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ld

import (
	"cmd/link/internal/loader"
	"flag"
	"strings"
)

var flagLogosReflectOpt = flag.Bool("logos.reflectopt", false, "prune unreachable reflection method signatures, child UsedInIface cascades, and unused typelinks")

type logosPendingTypeEdge struct {
	parent loader.Sym
	child  loader.Sym
}

func logosReflectOptEnabled(ctxt *Link) bool {
	if ctxt == nil || !*flagLogosReflectOpt {
		return false
	}
	if (ctxt.Loaded && ctxt.DynlinkingGo()) || ctxt.canUsePlugins || ctxt.linkShared {
		return false
	}
	switch ctxt.BuildMode {
	case BuildModePlugin, BuildModeShared:
		return false
	}
	return true
}

func (d *deadcodePass) logosInitReflectOpt() {
	d.logosReflectOpt = logosReflectOptEnabled(d.ctxt)
}

func (d *deadcodePass) logosObserveSym(symIdx loader.Sym) {
	if !d.logosReflectOpt {
		return
	}
	if d.reflectSeen {
		d.logosEnableChildIface()
		d.logosEnableMethodSigs()
		return
	}
	if d.reflectAnySeen && d.reflectMethodSigSeen {
		return
	}
	name := d.ldr.SymName(symIdx)
	if name == "" {
		return
	}
	if !d.reflectAnySeen && logosIsAnyReflectSym(name) {
		d.logosEnableChildIface()
	}
	if !d.reflectMethodSigSeen && logosIsMethodSigInspectorSym(name) {
		d.logosEnableMethodSigs()
	}
}

func logosIsAnyReflectSym(name string) bool {
	return strings.HasPrefix(name, "reflect.") || strings.HasPrefix(name, "internal/reflectlite.")
}

func logosIsMethodSigInspectorSym(name string) bool {
	if !strings.HasPrefix(name, "reflect.") {
		return false
	}
	switch name {
	case "reflect.(*rtype).Method",
		"reflect.(*rtype).MethodByName",
		"reflect.(*rtype).Methods",
		"reflect.Value.Method",
		"reflect.Value.MethodByName",
		"reflect.Value.Methods",
		"reflect.(*Value).Method",
		"reflect.(*Value).MethodByName",
		"reflect.(*Value).Methods",
		"reflect.methodReceiver",
		"reflect.Value.typeSlow",
		"reflect.StructOf":
		return true
	}
	return strings.HasPrefix(name, "reflect.(*rtype).Method.") ||
		strings.HasPrefix(name, "reflect.(*rtype).Methods.") ||
		strings.HasPrefix(name, "reflect.Value.Methods.")
}

func (d *deadcodePass) logosEnableChildIface() {
	if d.reflectAnySeen {
		return
	}
	d.reflectAnySeen = true
	pending := d.pendingChildIface
	d.pendingChildIface = nil
	for _, edge := range pending {
		if !d.ldr.AttrUsedInIface(edge.child) {
			d.ldr.SetAttrUsedInIface(edge.child, true)
			if d.ldr.AttrReachable(edge.child) {
				d.ldr.SetAttrReachable(edge.child, false)
			}
			d.mark(edge.child, edge.parent)
		}
	}
}

func (d *deadcodePass) logosEnableMethodSigs() {
	if d.reflectMethodSigSeen {
		return
	}
	d.reflectMethodSigSeen = true
	pending := d.pendingMethodSigs
	d.pendingMethodSigs = nil
	for _, edge := range pending {
		if !d.ldr.AttrUsedInIface(edge.child) {
			d.ldr.SetAttrUsedInIface(edge.child, true)
			if d.ldr.AttrReachable(edge.child) {
				d.ldr.SetAttrReachable(edge.child, false)
				d.mark(edge.child, edge.parent)
			}
		}
	}
}

func (d *deadcodePass) logosNoteMethodSig(parent, mtyp loader.Sym) {
	if mtyp == 0 {
		return
	}
	if !d.logosReflectOpt || d.reflectMethodSigSeen {
		if !d.ldr.AttrUsedInIface(mtyp) {
			d.ldr.SetAttrUsedInIface(mtyp, true)
			if d.ldr.AttrReachable(mtyp) {
				d.ldr.SetAttrReachable(mtyp, false)
				d.mark(mtyp, parent)
			}
		}
		return
	}
	d.pendingMethodSigs = append(d.pendingMethodSigs, logosPendingTypeEdge{parent: parent, child: mtyp})
}

func (d *deadcodePass) logosShouldMarkChildIface(parent, child loader.Sym) bool {
	if !d.logosReflectOpt || d.reflectAnySeen {
		return true
	}
	d.pendingChildIface = append(d.pendingChildIface, logosPendingTypeEdge{parent: parent, child: child})
	return false
}

// logosKeepTypelinks reports whether STYPE descriptors must keep their
// string-sorted typelinks section. Dynamic composite type construction
// (PointerTo, SliceOf, MapOf, ChanOf, FuncOf, ArrayOf, StructOf) and external
// reflect.typelinks linkname users pull in runtime.reflect_compiledTypelinks
// or runtime.reflect_typelinks; when neither is reachable in a static single-
// module binary, typelinks are unused.
func logosKeepTypelinks(ctxt *Link) bool {
	if !logosReflectOptEnabled(ctxt) {
		return true
	}
	ldr := ctxt.loader
	for _, symName := range []string{
		"runtime.reflect_compiledTypelinks",
		"runtime.reflect_typelinks",
		"reflect.compiledTypelinks",
		"reflect.typelinks",
		"reflect.typesByString",
	} {
		for _, ver := range []int{0, abiInternalVer} {
			if s := ldr.Lookup(symName, ver); s != 0 && ldr.AttrReachable(s) {
				return true
			}
		}
	}
	return false
}
