// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ld

import (
	"cmd/link/internal/loader"
	"flag"
	"internal/abi"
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
	if !d.reflectAnySeen {
		if logosIsFullChildIfaceSym(name) {
			d.logosEnableChildIface()
		} else if !d.reflectPtrElemIfaceSeen && logosIsPtrElemChildIfaceSym(name) {
			d.logosEnablePtrElemChildIface()
		}
	}
	if !d.reflectMethodSigSeen && logosIsMethodSigInspectorSym(name) {
		d.logosEnableMethodSigs()
	}
}

func logosIsAnyReflectSym(name string) bool {
	return strings.HasPrefix(name, "reflect.") || strings.HasPrefix(name, "internal/reflectlite.")
}

// logosIsPtrElemChildIfaceSym reports whether symName is an internal/reflectlite
// helper capable of boxing or converting a pointer-dereferenced reflectlite.Value
// into an interface (used by errors.As). internal/reflectlite has no struct-field,
// slice/array-element, map, channel, or func-signature Value extractors, so only
// abi.Pointer parent descriptors can yield child interface values through it.
func logosIsPtrElemChildIfaceSym(name string) bool {
	if !strings.HasPrefix(name, "internal/reflectlite.") {
		return false
	}
	switch name {
	case "internal/reflectlite.valueInterface",
		"internal/reflectlite.packEface",
		"internal/reflectlite.ifaceE2I",
		"internal/reflectlite.Value.assignTo",
		"internal/reflectlite.(*Value).assignTo":
		return true
	}
	return false
}

// logosIsFullChildIfaceSym reports whether symName is a package reflect function
// or method capable of boxing an extracted child reflect.Value into an interface
// or invoking/inspecting methods on a child type descriptor.
func logosIsFullChildIfaceSym(name string) bool {
	if !strings.HasPrefix(name, "reflect.") {
		return false
	}
	switch name {
	case "reflect.valueInterface",
		"reflect.packEface",
		"reflect.packEfaceData",
		"reflect.packIfaceValueIntoEmptyIface",
		"reflect.ifaceE2I",
		"reflect.cvtT2I",
		"reflect.cvtI2I",
		"reflect.Value.Interface",
		"reflect.(*Value).Interface",
		"reflect.Value.assignTo",
		"reflect.(*Value).assignTo",
		"reflect.makeMethodValue",
		"reflect.callMethod",
		"reflect.methodReceiver",
		"reflect.(*rtype).Method",
		"reflect.(*rtype).MethodByName",
		"reflect.(*rtype).Methods",
		"reflect.(*interfaceType).Method",
		"reflect.(*interfaceType).MethodByName",
		"reflect.Value.Method",
		"reflect.Value.MethodByName",
		"reflect.Value.Methods",
		"reflect.(*Value).Method",
		"reflect.(*Value).MethodByName",
		"reflect.(*Value).Methods",
		"reflect.TypeAssert",
		"reflect.StructOf":
		return true
	}
	return strings.HasPrefix(name, "reflect.TypeAssert[") ||
		strings.HasPrefix(name, "reflect.(*rtype).Method.") ||
		strings.HasPrefix(name, "reflect.(*rtype).Methods.") ||
		strings.HasPrefix(name, "reflect.Value.Methods.")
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

func (d *deadcodePass) logosIsPtrTypeSym(symIdx loader.Sym) bool {
	if symIdx == 0 || !d.ldr.IsGoType(symIdx) || d.ctxt == nil || d.ctxt.Arch == nil {
		return false
	}
	data := d.ldr.Data(symIdx)
	if len(data) == 0 {
		return false
	}
	return decodetypeKind(d.ctxt.Arch, data) == abi.Pointer
}

func (d *deadcodePass) logosMarkChildEdge(edge logosPendingTypeEdge) {
	if !d.ldr.AttrUsedInIface(edge.child) {
		d.ldr.SetAttrUsedInIface(edge.child, true)
		if d.ldr.AttrReachable(edge.child) {
			d.ldr.SetAttrReachable(edge.child, false)
		}
		d.mark(edge.child, edge.parent)
	}
}

func (d *deadcodePass) logosEnablePtrElemChildIface() {
	if d.reflectAnySeen || d.reflectPtrElemIfaceSeen {
		return
	}
	d.reflectPtrElemIfaceSeen = true
	pending := d.pendingChildIface
	d.pendingChildIface = nil
	var keep []logosPendingTypeEdge
	for _, edge := range pending {
		if d.logosIsPtrTypeSym(edge.parent) {
			d.logosMarkChildEdge(edge)
		} else {
			keep = append(keep, edge)
		}
	}
	d.pendingChildIface = keep
}

func (d *deadcodePass) logosEnableChildIface() {
	if d.reflectAnySeen {
		return
	}
	d.reflectAnySeen = true
	d.reflectPtrElemIfaceSeen = true
	pending := d.pendingChildIface
	d.pendingChildIface = nil
	for _, edge := range pending {
		d.logosMarkChildEdge(edge)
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
	if d.reflectPtrElemIfaceSeen && d.logosIsPtrTypeSym(parent) {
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
