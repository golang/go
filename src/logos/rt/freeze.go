// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package rt

import (
	"maps"
	"reflect"
	"sync"
	"unsafe"
)

// Freeze returns a deep copy of the value pointed to by p (SPEC T-201,
// M5-S6): the copy shares no mutable heap object with the source, so a
// later write to the source, or to any child object it points to, does
// not change the frozen view. .lgo code sees the result as const *T;
// Go importers see the plain *T declared here.
//
// The copy rebuilds pointer, map, slice, array, struct, and interface
// structure. Cycles and shared subobjects keep their shape through the
// visited state of one Freezer: a self-referential value terminates, a
// back edge resolves to the copy under construction, and two views of
// one child still view one copy. Nils stay nil. Identical slice headers
// share their copy. Views with different lengths or capacities copy
// separately. The copy includes elements up to capacity. Freeze panics
// on a reachable non-nil function, channel, or unsafe pointer because it
// cannot isolate that value's referenced state. Nil leaves remain nil. A
// nil p returns nil.
//
// Freeze performs one fresh allocation per reachable heap object plus
// its bookkeeping; it performs no synchronization, so mutating the
// source during a Freeze is a data race. Each call owns its visited
// state, so concurrent Freeze calls over one source are safe.
//
// The loGo/s lowering replaces every .lgo call whose T it can model with
// FreezeRoot and a copier generated for T. A Go caller, which no
// lowering sees, copies through FreezeDynamic.
func Freeze[T any](p *T) *T {
	if p == nil {
		return nil
	}
	switch sp := any(p).(type) {
	case *[]byte:
		out := cloneSliceFullCap(*sp)
		return (*T)(unsafe.Pointer(&out))
	case *[]int:
		out := cloneSliceFullCap(*sp)
		return (*T)(unsafe.Pointer(&out))
	case *[]string:
		out := cloneSliceFullCap(*sp)
		return (*T)(unsafe.Pointer(&out))
	case *[]uint64:
		out := cloneSliceFullCap(*sp)
		return (*T)(unsafe.Pointer(&out))
	case *[]float64:
		out := cloneSliceFullCap(*sp)
		return (*T)(unsafe.Pointer(&out))
	case *map[int]int:
		out := maps.Clone(*sp)
		return (*T)(unsafe.Pointer(&out))
	case *map[string]string:
		out := maps.Clone(*sp)
		return (*T)(unsafe.Pointer(&out))
	case *map[string]int:
		out := maps.Clone(*sp)
		return (*T)(unsafe.Pointer(&out))
	case *map[int]string:
		out := maps.Clone(*sp)
		return (*T)(unsafe.Pointer(&out))
	case *map[string]bool:
		out := maps.Clone(*sp)
		return (*T)(unsafe.Pointer(&out))
	case *map[int64]int64:
		out := maps.Clone(*sp)
		return (*T)(unsafe.Pointer(&out))
	case *map[uint64]uint64:
		out := maps.Clone(*sp)
		return (*T)(unsafe.Pointer(&out))
	}
	info := lookupFreezeTypeInfo(reflect.TypeFor[T]())
	if info.pure {
		np := new(T)
		*np = *p
		return np
	}
	return freezeRootWithInfo(p, info)
}

func cloneSliceFullCap[E any](s []E) []E {
	if s == nil {
		return nil
	}
	full := s[:cap(s)]
	ns := make([]E, len(full))
	copy(ns, full)
	return ns[:len(s)]
}

func freezeRootWithInfo[T any](p *T, info *freezeTypeInfo) *T {
	var fr Freezer
	np := new(T)
	fr.remember(freezeKey{typ: (**T)(nil), ptr: unsafe.Pointer(p)}, np)
	fr.copyWithInfo(reflect.ValueOf(np).Elem(), reflect.ValueOf(p).Elem(), info)
	return np
}

type freezeFieldInfo struct {
	index int
	info  *freezeTypeInfo
}

type freezeTypeInfo struct {
	typ          reflect.Type
	kind         reflect.Kind
	ptrToken     any
	pure         bool
	elemSizeZero bool
	pureElem     bool
	pureMap      bool
	elemInfo     *freezeTypeInfo
	keyInfo      *freezeTypeInfo
	refFields    []freezeFieldInfo
}

var freezeTypeCache sync.Map // map[reflect.Type]*freezeTypeInfo

func lookupFreezeTypeInfo(t reflect.Type) *freezeTypeInfo {
	if v, ok := freezeTypeCache.Load(t); ok {
		return v.(*freezeTypeInfo)
	}
	return buildFreezeTypeGraph(t)
}

func buildFreezeTypeGraph(root reflect.Type) *freezeTypeInfo {
	building := make(map[reflect.Type]*freezeTypeInfo, 8)
	rootInfo := buildFreezeTypeInfo(root, building)
	for t, info := range building {
		freezeTypeCache.LoadOrStore(t, info)
	}
	return rootInfo
}

func buildFreezeTypeInfo(t reflect.Type, building map[reflect.Type]*freezeTypeInfo) *freezeTypeInfo {
	if v, ok := freezeTypeCache.Load(t); ok {
		return v.(*freezeTypeInfo)
	}
	if info, ok := building[t]; ok {
		return info
	}
	kind := t.Kind()
	info := &freezeTypeInfo{
		typ:      t,
		kind:     kind,
		ptrToken: reflect.Zero(reflect.PointerTo(t)).Interface(),
	}
	building[t] = info

	switch {
	case (kind >= reflect.Bool && kind <= reflect.Complex128) || kind == reflect.String:
		info.pure = true
	case kind == reflect.Pointer:
		info.elemInfo = buildFreezeTypeInfo(t.Elem(), building)
	case kind == reflect.Slice:
		elem := t.Elem()
		info.elemSizeZero = elem.Size() == 0
		info.elemInfo = buildFreezeTypeInfo(elem, building)
		info.pureElem = info.elemInfo.pure
	case kind == reflect.Array:
		if t.Len() == 0 {
			info.pure = true
		} else {
			info.elemInfo = buildFreezeTypeInfo(t.Elem(), building)
			info.pure = info.elemInfo.pure
		}
	case kind == reflect.Map:
		info.keyInfo = buildFreezeTypeInfo(t.Key(), building)
		info.elemInfo = buildFreezeTypeInfo(t.Elem(), building)
		info.pureMap = info.keyInfo.pure && info.elemInfo.pure
	case kind == reflect.Struct:
		n := t.NumField()
		var refs []freezeFieldInfo
		for i := range n {
			fi := buildFreezeTypeInfo(t.Field(i).Type, building)
			if !fi.pure {
				refs = append(refs, freezeFieldInfo{index: i, info: fi})
			}
		}
		info.refFields = refs
		info.pure = len(refs) == 0
	}
	return info
}

// Freezer holds the visited state of one Freeze call: each source
// pointer, slice header, and map already reached maps to its copy, so
// cycles terminate and shared children stay shared. Generated copiers
// and FreezeDynamic share one Freezer per call. The zero Freezer is
// ready to use.
//
// A copier func(fr, dst, src) receives in *dst the zero value or a
// shallow copy of *src and writes every reference it replaces. A nil
// copier copies by assignment, which suits a type that holds no
// pointer, slice, map, interface, func, chan, or unsafe.Pointer.
type Freezer struct {
	visited map[freezeKey]any
}

type freezeKey struct {
	typ  any
	ptr  unsafe.Pointer
	n, c int
}

func (fr *Freezer) remember(key freezeKey, v any) {
	if fr.visited == nil {
		fr.visited = make(map[freezeKey]any, 4)
	}
	fr.visited[key] = v
}

// FreezeRoot returns a deep copy of *p made by copyElem, the copier of
// T, with the contract of Freeze. A nil p returns nil.
func FreezeRoot[T any](p *T, copyElem func(*Freezer, *T, *T)) *T {
	if p == nil {
		return nil
	}
	if copyElem == nil {
		np := new(T)
		*np = *p
		return np
	}
	return FreezePointer(&Freezer{}, p, copyElem)
}

// FreezePointer returns the copy of the object p points to: the copy fr
// already made for p, or a fresh object that copyElem fills after fr
// records it. A nil p stays nil.
func FreezePointer[P ~*E, E any](fr *Freezer, p P, copyElem func(*Freezer, *E, *E)) P {
	if p == nil {
		return nil
	}
	key := freezeKey{typ: (*P)(nil), ptr: unsafe.Pointer(p)}
	if prev, ok := fr.visited[key]; ok {
		return prev.(P)
	}
	np := P(new(E))
	fr.remember(key, np)
	if copyElem == nil {
		*np = *p
	} else {
		copyElem(fr, np, p)
	}
	return np
}

// FreezeSlice returns the copy of the slice header s: the copy fr
// already made for a header with the same type, data pointer, length,
// and capacity, or a fresh backing array of cap(s) elements that
// copyElem fills after fr records it. A nil s stays nil.
func FreezeSlice[S ~[]E, E any](fr *Freezer, s S, copyElem func(*Freezer, *E, *E)) S {
	if s == nil {
		return nil
	}
	key := freezeKey{typ: (*S)(nil), ptr: unsafe.Pointer(unsafe.SliceData(s)), n: len(s), c: cap(s)}
	if prev, ok := fr.visited[key]; ok {
		return prev.(S)
	}
	full := s[:cap(s)]
	ns := make(S, len(full))
	view := ns[:len(s)]
	fr.remember(key, view)
	var zero E
	if unsafe.Sizeof(zero) == 0 {
		return view
	}
	if copyElem == nil {
		copy(ns, full)
		return view
	}
	for i := range full {
		copyElem(fr, &ns[i], &full[i])
	}
	return view
}

// FreezeMap returns the copy of the map m: the copy fr already made for
// m, or a fresh map whose entries copyKey and copyValue fill after fr
// records it. A nil m stays nil.
func FreezeMap[M ~map[K]V, K comparable, V any](fr *Freezer, m M, copyKey func(*Freezer, *K, *K), copyValue func(*Freezer, *V, *V)) M {
	if m == nil {
		return nil
	}
	key := freezeKey{typ: (*M)(nil), ptr: *(*unsafe.Pointer)(unsafe.Pointer(&m))}
	if prev, ok := fr.visited[key]; ok {
		return prev.(M)
	}
	if copyKey == nil && copyValue == nil {
		nm := maps.Clone(m)
		fr.remember(key, nm)
		return nm
	}
	nm := make(M, len(m))
	fr.remember(key, nm)
	for k, v := range m {
		nk, nv := k, v
		if copyKey != nil {
			copyKey(fr, &nk, &k)
		}
		if copyValue != nil {
			copyValue(fr, &nv, &v)
		}
		nm[nk] = nv
	}
	return nm
}

// FreezeReject panics with the Freeze rejection of a reachable non-nil
// leaf of kind "func", "chan", or "unsafe.Pointer".
func FreezeReject(kind string) {
	panic("logos/rt: Freeze cannot isolate " + kind)
}

// FreezeDynamic deep-copies *src into *dst through reflect and shares
// fr's visited state with generated copiers. Generated copiers call it
// only for a value whose structure is known at run time alone: the
// payload of an open interface, a closed-union value whose dynamic type
// is not a member, a type parameter, and a value whose type or field
// generated code cannot name (an unexported type of another package, or
// a struct of another package with an unexported or blank reference
// field, which it reads and writes through unsafe). Freeze uses it for
// every Go caller.
func FreezeDynamic[T any](fr *Freezer, dst, src *T) {
	info := lookupFreezeTypeInfo(reflect.TypeFor[T]())
	if info.pure {
		*dst = *src
		return
	}
	fr.copyWithInfo(reflect.ValueOf(dst).Elem(), reflect.ValueOf(src).Elem(), info)
}

func (fr *Freezer) copyWithInfo(dst, src reflect.Value, info *freezeTypeInfo) {
	if info.pure {
		settable(dst).Set(readable(src))
		return
	}
	switch info.kind {
	case reflect.Pointer:
		fr.copyPointer(dst, src, info)
	case reflect.Interface:
		fr.copyInterface(dst, src)
	case reflect.Struct:
		fr.copyFields(dst, src, info)
	case reflect.Array:
		fr.copyElems(dst, src, info.elemInfo)
	case reflect.Slice:
		fr.copySlice(dst, src, info)
	case reflect.Map:
		fr.copyMap(dst, src, info)
	case reflect.Func, reflect.Chan, reflect.UnsafePointer:
		copyLeaf(dst, src)
	default:
		settable(dst).Set(readable(src))
	}
}

func (fr *Freezer) copyFields(dst, src reflect.Value, info *freezeTypeInfo) {
	if len(info.refFields) < info.typ.NumField() {
		settable(dst).Set(readable(src))
	}
	for i := range info.refFields {
		f := &info.refFields[i]
		fr.copyWithInfo(settable(dst.Field(f.index)), readable(src.Field(f.index)), f.info)
	}
}

func (fr *Freezer) copyElems(dst, src reflect.Value, elemInfo *freezeTypeInfo) {
	for i := range src.Len() {
		fr.copyWithInfo(settable(dst.Index(i)), readable(src.Index(i)), elemInfo)
	}
}

func copyLeaf(dst, src reflect.Value) {
	if !src.IsNil() {
		FreezeReject(src.Kind().String())
	}
	dst.SetZero()
}

func (fr *Freezer) copyPointer(dst, src reflect.Value, info *freezeTypeInfo) {
	src = readable(src)
	if src.IsNil() {
		dst.SetZero()
		return
	}
	key := freezeKey{typ: info.ptrToken, ptr: src.UnsafePointer()}
	if prev, ok := fr.visited[key]; ok {
		dst.Set(reflect.ValueOf(prev))
		return
	}
	np := reflect.New(info.elemInfo.typ)
	converted := np
	if np.Type() != info.typ {
		converted = np.Convert(info.typ)
	}
	fr.remember(key, converted.Interface())
	if info.elemInfo.pure {
		np.Elem().Set(src.Elem())
	} else {
		fr.copyWithInfo(np.Elem(), src.Elem(), info.elemInfo)
	}
	dst.Set(converted)
}

func (fr *Freezer) copyInterface(dst, src reflect.Value) {
	src = readable(src)
	if src.IsNil() {
		dst.SetZero()
		return
	}
	dyn := src.Elem()
	dynInfo := lookupFreezeTypeInfo(dyn.Type())
	if dynInfo.pure {
		dst.Set(dyn)
		return
	}
	dst.Set(fr.copyStaged(dynInfo, dyn))
}

func (fr *Freezer) copyStaged(info *freezeTypeInfo, v reflect.Value) reflect.Value {
	if info.pure {
		return v
	}
	staged := reflect.New(info.typ).Elem()
	staged.Set(v)
	nv := reflect.New(info.typ).Elem()
	fr.copyWithInfo(nv, staged, info)
	return nv
}

func (fr *Freezer) copySlice(dst, src reflect.Value, info *freezeTypeInfo) {
	src = readable(src)
	if src.IsNil() {
		dst.SetZero()
		return
	}
	n, c := src.Len(), src.Cap()
	key := freezeKey{typ: info.ptrToken, ptr: src.UnsafePointer(), n: n, c: c}
	if prev, ok := fr.visited[key]; ok {
		dst.Set(reflect.ValueOf(prev))
		return
	}
	ns := reflect.MakeSlice(info.typ, c, c)
	view := ns.Slice3(0, n, c)
	fr.remember(key, view.Interface())
	if !info.elemSizeZero && c > 0 {
		full := src.Slice(0, c)
		if info.pureElem {
			reflect.Copy(ns, full)
		} else {
			fr.copyElems(ns, full, info.elemInfo)
		}
	}
	dst.Set(view)
}

func cloneCommonPureMapValue(v any) (any, bool) {
	switch m := v.(type) {
	case map[int]int:
		return maps.Clone(m), true
	case map[string]string:
		return maps.Clone(m), true
	case map[string]int:
		return maps.Clone(m), true
	case map[int]string:
		return maps.Clone(m), true
	case map[string]bool:
		return maps.Clone(m), true
	case map[int64]int64:
		return maps.Clone(m), true
	case map[uint64]uint64:
		return maps.Clone(m), true
	}
	return nil, false
}

func (fr *Freezer) copyMap(dst, src reflect.Value, info *freezeTypeInfo) {
	src = readable(src)
	if src.IsNil() {
		dst.SetZero()
		return
	}
	key := freezeKey{typ: info.ptrToken, ptr: src.UnsafePointer()}
	if prev, ok := fr.visited[key]; ok {
		dst.Set(reflect.ValueOf(prev))
		return
	}
	if info.pureMap {
		if cloned, ok := cloneCommonPureMapValue(src.Interface()); ok {
			fr.remember(key, cloned)
			dst.Set(reflect.ValueOf(cloned))
			return
		}
	}
	n := src.Len()
	nm := reflect.MakeMapWithSize(info.typ, n)
	fr.remember(key, nm.Interface())
	if n == 0 {
		dst.Set(nm)
		return
	}
	iter := src.MapRange()
	if info.pureMap {
		nk, nv := reflect.New(info.keyInfo.typ).Elem(), reflect.New(info.elemInfo.typ).Elem()
		for iter.Next() {
			nk.SetIterKey(iter)
			nv.SetIterValue(iter)
			nm.SetMapIndex(nk, nv)
		}
	} else {
		for iter.Next() {
			nk := fr.copyStaged(info.keyInfo, iter.Key())
			nm.SetMapIndex(nk, fr.copyStaged(info.elemInfo, iter.Value()))
		}
	}
	dst.Set(nm)
}

func readable(src reflect.Value) reflect.Value {
	if src.CanInterface() {
		return src
	}
	return reflect.NewAt(src.Type(), unsafe.Pointer(src.UnsafeAddr())).Elem()
}

func settable(dst reflect.Value) reflect.Value {
	if dst.CanSet() {
		return dst
	}
	return reflect.NewAt(dst.Type(), unsafe.Pointer(dst.UnsafeAddr())).Elem()
}
