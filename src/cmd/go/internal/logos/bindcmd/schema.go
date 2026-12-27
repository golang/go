// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package bindcmd

import (
	"fmt"
	"go/types"
	"slices"
	"strings"
	"unicode"
	"unicode/utf8"
)

type typeKind int

const (
	kindBool typeKind = iota + 1
	kindInt8
	kindInt16
	kindInt32
	kindInt64
	kindInt
	kindUint8
	kindUint16
	kindUint32
	kindUint64
	kindUint
	kindFloat32
	kindFloat64
	kindString
	kindBytes
	kindSlice
	kindArray
	kindMap
	kindOption
	kindNonNilPtr
	kindStruct
	kindUnion
	kindHandle
)

type bindType struct {
	Kind       typeKind
	Key        string
	GoRef      types.Type
	Name       string
	ArrayLen   int
	Elem       *bindType
	MapKey     *bindType
	Struct     *structDef
	Union      *unionDef
	Handle     *handleDef
	WrappedOpt bool // true for logos/rt.Option[T]; false for pointer-backed *T / *T?
	Nullable   bool // true for nullable handle pointers (*H in Go or *H? in LoGOs)
}

type structField struct {
	Name   string
	GoName string
	Type   *bindType
	Boxed  bool // true when inline value layout would form a direct recursive cycle
}

type structDef struct {
	Name   string
	Named  *types.Named
	Fields []*structField
}

type unionVariant struct {
	Name  string
	Index int
	Type  *bindType
	Boxed bool
}

type unionDef struct {
	Name     string
	Named    *types.Named
	Variants []*unionVariant
}

type handleDef struct {
	Name    string
	TypeID  int
	Named   *types.Named
	Methods []*bindFunc
}

type bindParam struct {
	Name string
	Type *bindType
}

type streamDef struct {
	Elem      *bindType
	WithError bool
}

type bindFunc struct {
	Name        string
	OpID        int
	FastSym     string
	Recv        *handleDef
	ValueRecv   bool
	WithContext bool
	WithError   bool
	Params      []*bindParam
	Results     []*bindType
	Stream      *streamDef
}

type nativeSchema struct {
	PkgName              string
	ImportPath           string
	CPrefix              string
	TypePrefix           string
	Library              string
	HasCustomPrefix      bool
	IsLogos              bool
	Structs              []*structDef
	Unions               []*unionDef
	Handles              []*handleDef
	Funcs                []*bindFunc
	AllOps               []*bindFunc
	HasContext           bool
	HasStreams           bool
	PkgImports           map[string]string
	typeByKey            map[string]*bindType
	resolvingNamed       map[string]int
	resolvingCollections map[string]*bindType
	resolvingValueTypes  int
	structMap            map[string]*structDef
	unionMap             map[string]*unionDef
	handleMap            map[string]*handleDef
	factsByPath          map[string]*logosPkgFacts
	importer             types.Importer
}

func extractNativeSchema(pkg *types.Package, importer types.Importer, factsByPath map[string]*logosPkgFacts, customPrefix string) (*nativeSchema, error) {
	if factsByPath == nil {
		factsByPath = map[string]*logosPkgFacts{}
	}
	pkgFacts := factsByPath[pkg.Path()]
	cPrefix := sanitizeCIdent(customPrefix)
	typePrefix := pascalIdent(customPrefix)
	library := "logos" + sanitizeCIdent(strings.ToLower(pkg.Name()))
	if customPrefix == "" {
		cPrefix = "logos_" + sanitizeCIdent(strings.ToLower(pkg.Name()))
		typePrefix = pascalIdent(pkg.Name())
	}
	s := &nativeSchema{
		PkgName:              pkg.Name(),
		ImportPath:           pkg.Path(),
		CPrefix:              cPrefix,
		TypePrefix:           typePrefix,
		Library:              library,
		HasCustomPrefix:      customPrefix != "",
		IsLogos:              pkgFacts != nil && pkgFacts.isLogos,
		PkgImports:           map[string]string{pkg.Path(): "target"},
		typeByKey:            map[string]*bindType{},
		resolvingNamed:       map[string]int{},
		resolvingCollections: map[string]*bindType{},
		structMap:            map[string]*structDef{},
		unionMap:             map[string]*unionDef{},
		handleMap:            map[string]*handleDef{},
		factsByPath:          factsByPath,
		importer:             importer,
	}

	// Pass 1: classify exported non-generic types in target package into
	// handles vs value structs and closed unions.
	scope := pkg.Scope()
	for _, name := range scope.Names() {
		tn, ok := scope.Lookup(name).(*types.TypeName)
		if !ok || !tn.Exported() || tn.IsAlias() {
			continue
		}
		named, ok := tn.Type().(*types.Named)
		if !ok || named.TypeParams().Len() != 0 {
			continue
		}
		if st, ok := named.Underlying().(*types.Struct); ok && isStatefulStruct(named, st) {
			hd := &handleDef{
				Name:   name,
				TypeID: len(s.Handles) + 1,
				Named:  named,
			}
			s.handleMap[name] = hd
			s.Handles = append(s.Handles, hd)
		}
	}

	// Pass 2: extract methods on handles.
	for _, hd := range s.Handles {
		for m := range hd.Named.Methods() {
			if !m.Exported() || isAutoSerializerMethod(m.Name()) {
				continue
			}
			sig := m.Signature()
			_, ptrRecv := types.Unalias(sig.Recv().Type()).(*types.Pointer)
			objName := hd.Name + "." + m.Name()
			if ptrRecv {
				objName = "(*" + hd.Name + ")." + m.Name()
			}
			bf, err := s.extractFunc(m.Name(), sig, pkgFacts, objName)
			if err != nil {
				return nil, fmt.Errorf("%s.%s: %w", hd.Name, m.Name(), err)
			}
			bf.Recv = hd
			bf.ValueRecv = !ptrRecv
			s.assignOp(bf)
			hd.Methods = append(hd.Methods, bf)
		}
		slices.SortFunc(hd.Methods, func(a, b *bindFunc) int {
			return strings.Compare(a.Name, b.Name)
		})
	}
	// Re-number operations in deterministic order after sorting handle methods.
	s.AllOps = s.AllOps[:0]
	for _, hd := range s.Handles {
		for _, m := range hd.Methods {
			s.assignOp(m)
		}
	}

	// Pass 3: extract top-level exported functions.
	for _, name := range scope.Names() {
		fn, ok := scope.Lookup(name).(*types.Func)
		if !ok || !fn.Exported() {
			continue
		}
		bf, err := s.extractFunc(fn.Name(), fn.Signature(), pkgFacts, fn.Name())
		if err != nil {
			return nil, fmt.Errorf("%s: %w", fn.Name(), err)
		}
		s.assignOp(bf)
		s.Funcs = append(s.Funcs, bf)
	}

	if len(s.AllOps) == 0 {
		return nil, fmt.Errorf("package %s exports no bindable functions or handle methods", pkg.Path())
	}

	// Pass 4: canonicalize collection identities completed through recursive
	// back-references, mark direct recursive struct/union edges for boxed layout
	// in C/C++/Rust, and order Structs & Unions deterministically.
	s.refreshCollectionKeys()
	s.markRecursiveEdges()
	s.orderDefinitions()
	return s, nil
}

func (s *nativeSchema) cppLibrary() string {
	return s.prefixedLibrary()
}

func (s *nativeSchema) rustLibrary() string {
	return s.prefixedLibrary()
}

func (s *nativeSchema) prefixedLibrary() string {
	if !s.HasCustomPrefix {
		return s.Library
	}
	// sanitizeCIdent cannot produce "-", so this custom form cannot collide
	// with the default package-derived library namespace.
	return s.CPrefix + "-" + s.Library
}

func (s *nativeSchema) assignOp(bf *bindFunc) {
	bf.OpID = len(s.AllOps)
	if bf.WithContext {
		s.HasContext = true
	}
	if bf.Stream != nil {
		s.HasStreams = true
	}
	if canUseFastABI(bf) {
		if bf.Recv != nil {
			bf.FastSym = fmt.Sprintf("%s_fast_m_%s_%s", s.CPrefix, sanitizeCIdent(bf.Recv.Name), sanitizeCIdent(bf.Name))
		} else {
			bf.FastSym = fmt.Sprintf("%s_fast_f_%s", s.CPrefix, sanitizeCIdent(bf.Name))
		}
	} else {
		bf.FastSym = ""
	}
	s.AllOps = append(s.AllOps, bf)
}

func canUseFastABI(bf *bindFunc) bool {
	if bf.WithContext || bf.Stream != nil || len(bf.Results) > 1 {
		return false
	}
	for _, p := range bf.Params {
		if !isFastABIType(p.Type) {
			return false
		}
	}
	if len(bf.Results) == 1 && !isFastABIType(bf.Results[0]) {
		return false
	}
	return true
}

func isFastABIType(t *bindType) bool {
	switch t.Kind {
	case kindBool, kindInt8, kindInt16, kindInt32, kindInt64, kindInt,
		kindUint8, kindUint16, kindUint32, kindUint64, kindUint,
		kindFloat32, kindFloat64, kindHandle:
		return true
	}
	return false
}

func isStatefulStruct(named *types.Named, st *types.Struct) bool {
	for f := range st.Fields() {
		if !f.Exported() {
			return true
		}
	}
	for m := range named.Methods() {
		if m.Exported() && !isAutoSerializerMethod(m.Name()) {
			return true
		}
	}
	return false
}

func isAutoSerializerMethod(name string) bool {
	switch name {
	case "MarshalJSON", "UnmarshalJSON", "MarshalBinary", "UnmarshalBinary", "AppendBinary":
		return true
	}
	return false
}

func (s *nativeSchema) extractFunc(name string, sig *types.Signature, facts *logosPkgFacts, objName string) (*bindFunc, error) {
	if sig.TypeParams().Len() != 0 || sig.RecvTypeParams().Len() != 0 || sig.Variadic() {
		return nil, fmt.Errorf("generic and variadic functions cannot be bound")
	}
	bf := &bindFunc{Name: name}
	rawParams := slices.Collect(sig.Params().Variables())
	offset := 0
	if len(rawParams) > 0 && isNamed(rawParams[0].Type(), "context", "Context") {
		bf.WithContext = true
		offset = 1
	}
	for i := offset; i < len(rawParams); i++ {
		p := rawParams[i]
		if isNamed(p.Type(), "context", "Context") {
			return nil, fmt.Errorf("parameter %d: context.Context must be the first parameter", i)
		}
		path := fmt.Sprintf("P%d", i)
		bt, err := s.resolveType(p.Type(), facts, objName, path)
		if err != nil {
			return nil, fmt.Errorf("parameter %d: %w", i, err)
		}
		pname := p.Name()
		if pname == "" || pname == "_" {
			pname = fmt.Sprintf("arg%d", i-offset)
		}
		bf.Params = append(bf.Params, &bindParam{Name: pname, Type: bt})
	}

	rawResults := slices.Collect(sig.Results().Variables())
	resCount := len(rawResults)
	if resCount > 0 && isError(rawResults[resCount-1].Type()) {
		bf.WithError = true
		resCount--
	}
	if resCount == 1 {
		rType := rawResults[0].Type()
		seq, err := sequenceOf(rType)
		if err != nil {
			return nil, err
		}
		if seq != nil {
			if bf.WithError {
				return nil, fmt.Errorf("a function returning a sequence cannot also return an error")
			}
			elemType, err := s.resolveType(seq.elem, facts, objName, "R0.P0.P0")
			if err != nil {
				return nil, fmt.Errorf("sequence element: %w", err)
			}
			bf.Stream = &streamDef{
				Elem:      elemType,
				WithError: strings.Contains(seq.variables, "err"),
			}
			return bf, nil
		}
	}
	for i := range resCount {
		rType := rawResults[i].Type()
		if isError(rType) {
			return nil, fmt.Errorf("error result must be last")
		}
		bt, err := s.resolveType(rType, facts, objName, fmt.Sprintf("R%d", i))
		if err != nil {
			return nil, fmt.Errorf("result %d: %w", i, err)
		}
		bf.Results = append(bf.Results, bt)
	}
	return bf, nil
}

func joinFactPath(base, step string) string {
	if base == "" {
		return step
	}
	return base + "." + step
}

func resolvedCollectionKey(bt *bindType) (string, bool) {
	if bt == nil || bt.GoRef == nil {
		return "", false
	}
	typeString := types.TypeString(bt.GoRef, nil)
	switch bt.Kind {
	case kindSlice:
		if bt.Elem == nil {
			return "", false
		}
		return "slice:" + typeString + ":" + bt.Elem.Key, true
	case kindArray:
		if bt.Elem == nil {
			return "", false
		}
		return fmt.Sprintf("array:%d:%s:%s", bt.ArrayLen, typeString, bt.Elem.Key), true
	case kindMap:
		if bt.MapKey == nil || bt.Elem == nil {
			return "", false
		}
		return "map:" + typeString + ":" + bt.MapKey.Key + ":" + bt.Elem.Key, true
	}
	return "", false
}

// refreshCollectionKeys removes recursion placeholders embedded in completed
// collection keys and re-indexes the interning map after a back-reference
// target finishes resolving.
func (s *nativeSchema) refreshCollectionKeys() {
	all := map[*bindType]bool{}
	for _, bt := range s.typeByKey {
		all[bt] = true
	}
	active := map[*bindType]bool{}
	for _, bt := range s.resolvingCollections {
		all[bt] = true
		active[bt] = true
	}
	for range len(all) + 1 {
		changed := false
		for bt := range all {
			key, ok := resolvedCollectionKey(bt)
			if ok && key != bt.Key {
				bt.Key = key
				changed = true
			}
		}
		if !changed {
			break
		}
	}
	rebuilt := map[string]*bindType{}
	for bt := range all {
		if active[bt] || strings.HasPrefix(bt.Key, "resolving:") {
			continue
		}
		if _, exists := rebuilt[bt.Key]; !exists {
			rebuilt[bt.Key] = bt
		}
	}
	s.typeByKey = rebuilt
}

func (s *nativeSchema) resolveType(raw types.Type, facts *logosPkgFacts, factObj, factPath string) (*bindType, error) {
	t := types.Unalias(raw)

	// 1. Wrapped logos/rt.Option[T]
	if elem, ok := optionElem(t); ok {
		if _, nested := optionElem(elem); nested {
			return nil, fmt.Errorf("nested option %s cannot be bound", t)
		}
		subPath := joinFactPath(factPath, "E")
		inner, err := s.resolveType(elem, facts, factObj, subPath)
		if err != nil {
			return nil, err
		}
		if inner.Kind == kindOption || inner.Kind == kindHandle {
			return nil, fmt.Errorf("option of %s cannot be bound", elem)
		}
		key := "wopt:" + types.TypeString(t, nil)
		if prev, ok := s.typeByKey[key]; ok {
			return prev, nil
		}
		bt := &bindType{
			Kind:       kindOption,
			Key:        key,
			GoRef:      t,
			Elem:       inner,
			WrappedOpt: true,
		}
		s.typeByKey[key] = bt
		return bt, nil
	}

	// 2. Pointer types (*Handle, *T? bare option in LoGOs, *T nullable in Go, or non-nil *T in LoGOs)
	if ptr, ok := t.(*types.Pointer); ok {
		elemUnaliased := types.Unalias(ptr.Elem())
		if named, ok := elemUnaliased.(*types.Named); ok && named.Obj().Pkg() != nil && named.Obj().Pkg().Path() == s.ImportPath {
			if hd, isHandle := s.handleMap[named.Obj().Name()]; isHandle {
				nullable := !s.IsLogos || facts.hasOpt(factObj, factPath)
				key := fmt.Sprintf("handle:%s:null=%t", hd.Name, nullable)
				if prev, ok := s.typeByKey[key]; ok {
					return prev, nil
				}
				bt := &bindType{
					Kind:     kindHandle,
					Key:      key,
					GoRef:    t,
					Name:     hd.Name,
					Handle:   hd,
					Nullable: nullable,
				}
				s.typeByKey[key] = bt
				return bt, nil
			}
		}

		isOptPtr := !(facts != nil && facts.isLogos) || facts.hasOpt(factObj, factPath)
		subStep := "D"
		if facts != nil && facts.isLogos && isOptPtr {
			subStep = "E.D"
		}
		inner, err := s.resolveType(ptr.Elem(), facts, factObj, joinFactPath(factPath, subStep))
		if err != nil {
			return nil, err
		}
		if inner.Kind == kindOption || inner.Kind == kindNonNilPtr || inner.Kind == kindHandle {
			return nil, fmt.Errorf("pointer %s cannot be bound", t)
		}
		if isOptPtr {
			key := "popt:" + types.TypeString(t, nil)
			if prev, ok := s.typeByKey[key]; ok {
				return prev, nil
			}
			bt := &bindType{
				Kind:       kindOption,
				Key:        key,
				GoRef:      t,
				Elem:       inner,
				WrappedOpt: false,
			}
			s.typeByKey[key] = bt
			return bt, nil
		}
		key := "nnptr:" + types.TypeString(t, nil)
		if prev, ok := s.typeByKey[key]; ok {
			return prev, nil
		}
		bt := &bindType{
			Kind:  kindNonNilPtr,
			Key:   key,
			GoRef: t,
			Elem:  inner,
		}
		s.typeByKey[key] = bt
		return bt, nil
	}

	named, isDeclared := t.(*types.Named)
	if isDeclared {
		if !bindable(named) {
			return nil, fmt.Errorf("type %s cannot be bound: it must be an exported, non-generic type", t)
		}
		if named.Obj().Pkg().Path() == s.ImportPath {
			if _, isHandle := s.handleMap[named.Obj().Name()]; isHandle {
				return nil, fmt.Errorf("stateful handle type %s must be passed by pointer (*%s)", named.Obj().Name(), named.Obj().Name())
			}
		}
	}

	isNamedCollection := false
	namedPlaceholderKey := ""
	if isDeclared {
		switch t.Underlying().(type) {
		case *types.Slice:
			isNamedCollection = true
			namedPlaceholderKey = "resolving:namedslice:" + types.TypeString(t, nil)
		case *types.Array:
			isNamedCollection = true
			namedPlaceholderKey = "resolving:namedarray:" + types.TypeString(t, nil)
		case *types.Map:
			isNamedCollection = true
			namedPlaceholderKey = "resolving:namedmap:" + types.TypeString(t, nil)
		}
	}
	if isNamedCollection {
		if s.resolvingCollections == nil {
			s.resolvingCollections = map[string]*bindType{}
		}
		activeKey := "named:" + types.TypeString(t, nil)
		if depth, active := s.resolvingNamed[activeKey]; active {
			if s.resolvingValueTypes == depth {
				return nil, fmt.Errorf("recursive collection type %s cannot be bound", t)
			}
			if prev, ok := s.resolvingCollections[namedPlaceholderKey]; ok {
				return prev, nil
			}
			return nil, fmt.Errorf("recursive collection type %s cannot be bound", t)
		}
		s.resolvingNamed[activeKey] = s.resolvingValueTypes
		defer delete(s.resolvingNamed, activeKey)
	}

	switch u := t.Underlying().(type) {
	case *types.Basic:
		return s.resolveBasic(t, u)
	case *types.Slice:
		if isByte(u.Elem()) {
			key := "bytes:" + types.TypeString(t, nil)
			if prev, ok := s.typeByKey[key]; ok {
				return prev, nil
			}
			bt := &bindType{Kind: kindBytes, Key: key, GoRef: t}
			s.typeByKey[key] = bt
			return bt, nil
		}
		var pending *bindType
		if isNamedCollection {
			pending = &bindType{Kind: kindSlice, Key: namedPlaceholderKey, GoRef: t}
			s.resolvingCollections[namedPlaceholderKey] = pending
		}
		elem, err := s.resolveType(u.Elem(), facts, factObj, joinFactPath(factPath, "E"))
		if err != nil {
			if isNamedCollection {
				delete(s.resolvingCollections, namedPlaceholderKey)
			}
			return nil, err
		}
		if containsHandle(elem) {
			if isNamedCollection {
				delete(s.resolvingCollections, namedPlaceholderKey)
			}
			return nil, fmt.Errorf("slice of stateful handles %s cannot be bound", t)
		}
		key := "slice:" + types.TypeString(t, nil) + ":" + elem.Key
		if pending != nil {
			pending.Key = key
			pending.Elem = elem
			s.refreshCollectionKeys()
			key = pending.Key
			delete(s.resolvingCollections, namedPlaceholderKey)
			if prev, ok := s.typeByKey[key]; ok {
				return prev, nil
			}
			s.typeByKey[key] = pending
			return pending, nil
		}
		if prev, ok := s.typeByKey[key]; ok {
			return prev, nil
		}
		bt := &bindType{Kind: kindSlice, Key: key, GoRef: t, Elem: elem}
		s.typeByKey[key] = bt
		return bt, nil

	case *types.Array:
		if u.Len() <= 0 {
			return nil, fmt.Errorf("array %s with non-positive length cannot be bound", t)
		}
		var pending *bindType
		if isNamedCollection {
			pending = &bindType{Kind: kindArray, Key: namedPlaceholderKey, GoRef: t, ArrayLen: int(u.Len())}
			s.resolvingCollections[namedPlaceholderKey] = pending
		}
		elem, err := s.resolveType(u.Elem(), facts, factObj, joinFactPath(factPath, "E"))
		if err != nil {
			if isNamedCollection {
				delete(s.resolvingCollections, namedPlaceholderKey)
			}
			return nil, err
		}
		if containsHandle(elem) {
			if isNamedCollection {
				delete(s.resolvingCollections, namedPlaceholderKey)
			}
			return nil, fmt.Errorf("array of stateful handles %s cannot be bound", t)
		}
		key := fmt.Sprintf("array:%d:%s:%s", u.Len(), types.TypeString(t, nil), elem.Key)
		if pending != nil {
			pending.Key = key
			pending.Elem = elem
			s.refreshCollectionKeys()
			key = pending.Key
			delete(s.resolvingCollections, namedPlaceholderKey)
			if prev, ok := s.typeByKey[key]; ok {
				return prev, nil
			}
			s.typeByKey[key] = pending
			return pending, nil
		}
		if prev, ok := s.typeByKey[key]; ok {
			return prev, nil
		}
		bt := &bindType{Kind: kindArray, Key: key, GoRef: t, ArrayLen: int(u.Len()), Elem: elem}
		s.typeByKey[key] = bt
		return bt, nil

	case *types.Map:
		if _, ok := u.Key().Underlying().(*types.Basic); !ok {
			return nil, fmt.Errorf("map key %s cannot be bound", u.Key())
		}
		var pending *bindType
		if isNamedCollection {
			pending = &bindType{Kind: kindMap, Key: namedPlaceholderKey, GoRef: t}
			s.resolvingCollections[namedPlaceholderKey] = pending
		}
		mk, err := s.resolveType(u.Key(), facts, factObj, joinFactPath(factPath, "K"))
		if err != nil {
			if isNamedCollection {
				delete(s.resolvingCollections, namedPlaceholderKey)
			}
			return nil, err
		}
		if mk.Kind == kindFloat32 || mk.Kind == kindFloat64 {
			if isNamedCollection {
				delete(s.resolvingCollections, namedPlaceholderKey)
			}
			return nil, fmt.Errorf("floating-point map key %s cannot be bound", u.Key())
		}
		mv, err := s.resolveType(u.Elem(), facts, factObj, joinFactPath(factPath, "E"))
		if err != nil {
			if isNamedCollection {
				delete(s.resolvingCollections, namedPlaceholderKey)
			}
			return nil, err
		}
		if containsHandle(mv) {
			if isNamedCollection {
				delete(s.resolvingCollections, namedPlaceholderKey)
			}
			return nil, fmt.Errorf("map value containing stateful handle %s cannot be bound", t)
		}
		key := "map:" + types.TypeString(t, nil) + ":" + mk.Key + ":" + mv.Key
		if pending != nil {
			pending.Key = key
			pending.MapKey = mk
			pending.Elem = mv
			s.refreshCollectionKeys()
			key = pending.Key
			delete(s.resolvingCollections, namedPlaceholderKey)
			if prev, ok := s.typeByKey[key]; ok {
				return prev, nil
			}
			s.typeByKey[key] = pending
			return pending, nil
		}
		if prev, ok := s.typeByKey[key]; ok {
			return prev, nil
		}
		bt := &bindType{Kind: kindMap, Key: key, GoRef: t, MapKey: mk, Elem: mv}
		s.typeByKey[key] = bt
		return bt, nil

	case *types.Struct:
		if !isDeclared {
			return nil, fmt.Errorf("anonymous struct %s cannot be bound", t)
		}
		return s.resolveStruct(named, u)

	case *types.Interface:
		if isDeclared {
			return s.resolveUnion(named)
		}
	}
	return nil, fmt.Errorf("type %s cannot be bound", t)
}

func (s *nativeSchema) resolveBasic(t types.Type, u *types.Basic) (*bindType, error) {
	var kind typeKind
	switch u.Kind() {
	case types.Bool:
		kind = kindBool
	case types.Int8:
		kind = kindInt8
	case types.Int16:
		kind = kindInt16
	case types.Int32:
		kind = kindInt32
	case types.Int64:
		kind = kindInt64
	case types.Int:
		kind = kindInt
	case types.Uint8:
		kind = kindUint8
	case types.Uint16:
		kind = kindUint16
	case types.Uint32:
		kind = kindUint32
	case types.Uint64:
		kind = kindUint64
	case types.Uint:
		kind = kindUint
	case types.Float32:
		kind = kindFloat32
	case types.Float64:
		kind = kindFloat64
	case types.String:
		kind = kindString
	default:
		return nil, fmt.Errorf("type %s cannot be bound", t)
	}
	key := "basic:" + types.TypeString(t, nil)
	if prev, ok := s.typeByKey[key]; ok {
		return prev, nil
	}
	bt := &bindType{Kind: kind, Key: key, GoRef: t}
	s.typeByKey[key] = bt
	return bt, nil
}

func (s *nativeSchema) resolveStruct(named *types.Named, u *types.Struct) (*bindType, error) {
	name := named.Obj().Name()
	key := "struct:" + types.TypeString(named, nil)
	if prev, ok := s.typeByKey[key]; ok {
		return prev, nil
	}
	if prevDef, exists := s.structMap[name]; exists && !types.Identical(prevDef.Named, named) {
		return nil, fmt.Errorf("two bound types are named %s", name)
	}
	if _, clash := s.unionMap[name]; clash {
		return nil, fmt.Errorf("two bound types are named %s", name)
	}
	if _, clash := s.handleMap[name]; clash {
		return nil, fmt.Errorf("two bound types are named %s", name)
	}

	sd := &structDef{Name: name, Named: named}
	bt := &bindType{Kind: kindStruct, Key: key, GoRef: named, Name: name, Struct: sd}
	// Insert before walking fields so recursive structs (via slice/pointer/option/union) terminate cleanly.
	s.structMap[name] = sd
	s.typeByKey[key] = bt
	s.resolvingValueTypes++
	defer func() { s.resolvingValueTypes-- }()

	ownerPkg := named.Obj().Pkg()
	ownerFacts := s.factsByPath[ownerPkg.Path()]
	for f := range u.Fields() {
		if !f.Exported() || f.Embedded() {
			delete(s.structMap, name)
			delete(s.typeByKey, key)
			return nil, fmt.Errorf("struct %s: field %s must be exported and not embedded", name, f.Name())
		}
		ft, err := s.resolveType(f.Type(), ownerFacts, name, "F"+f.Name())
		if err != nil {
			delete(s.structMap, name)
			delete(s.typeByKey, key)
			return nil, fmt.Errorf("struct %s.%s: %w", name, f.Name(), err)
		}
		if containsHandle(ft) {
			delete(s.structMap, name)
			delete(s.typeByKey, key)
			return nil, fmt.Errorf("struct %s.%s: value structs cannot hold stateful handles", name, f.Name())
		}
		sd.Fields = append(sd.Fields, &structField{
			Name:   f.Name(),
			GoName: f.Name(),
			Type:   ft,
		})
	}
	s.Structs = append(s.Structs, sd)
	return bt, nil
}

func (s *nativeSchema) resolveUnion(named *types.Named) (*bindType, error) {
	name := named.Obj().Name()
	key := "union:" + types.TypeString(named, nil)
	if prev, ok := s.typeByKey[key]; ok {
		return prev, nil
	}
	ownerPkg := named.Obj().Pkg()
	ownerFacts := s.factsByPath[ownerPkg.Path()]
	if ownerFacts == nil || !ownerFacts.isLogos {
		return nil, fmt.Errorf("interface %s cannot be bound (only LoGOs closed unions are supported)", named)
	}
	members := ownerFacts.unions[name]
	if len(members) == 0 {
		return nil, fmt.Errorf("interface %s cannot be bound: not a closed union", named)
	}
	if prevDef, exists := s.unionMap[name]; exists && !types.Identical(prevDef.Named, named) {
		return nil, fmt.Errorf("two bound types are named %s", name)
	}
	if _, clash := s.structMap[name]; clash {
		return nil, fmt.Errorf("two bound types are named %s", name)
	}
	if _, clash := s.handleMap[name]; clash {
		return nil, fmt.Errorf("two bound types are named %s", name)
	}

	ud := &unionDef{Name: name, Named: named}
	bt := &bindType{Kind: kindUnion, Key: key, GoRef: named, Name: name, Union: ud}
	s.unionMap[name] = ud
	s.typeByKey[key] = bt
	s.resolvingValueTypes++
	defer func() { s.resolvingValueTypes-- }()

	usedNames := map[string]int{}
	for idx, memberSpec := range members {
		mt, err := s.lookupUnionMemberType(ownerPkg, memberSpec)
		if err != nil {
			delete(s.unionMap, name)
			delete(s.typeByKey, key)
			return nil, fmt.Errorf("union %s member %s: %w", name, memberSpec, err)
		}
		if mt.Kind == kindOption || mt.Kind == kindUnion || containsHandle(mt) {
			delete(s.unionMap, name)
			delete(s.typeByKey, key)
			return nil, fmt.Errorf("union %s member %s must be a concrete value type", name, memberSpec)
		}
		vname := variantDisplayName(mt)
		usedNames[vname]++
		if usedNames[vname] > 1 {
			vname = fmt.Sprintf("%s%d", vname, usedNames[vname])
		}
		ud.Variants = append(ud.Variants, &unionVariant{
			Name:  vname,
			Index: idx,
			Type:  mt,
		})
	}
	s.Unions = append(s.Unions, ud)
	return bt, nil
}

func (s *nativeSchema) lookupUnionMemberType(ownerPkg *types.Package, spec string) (*bindType, error) {
	isPtr := false
	if strings.HasPrefix(spec, "*") {
		isPtr = true
		spec = strings.TrimPrefix(spec, "*")
	}
	if bObj := types.Universe.Lookup(spec); bObj != nil {
		t := bObj.Type()
		if isPtr {
			t = types.NewPointer(t)
		}
		return s.resolveType(t, s.factsByPath[ownerPkg.Path()], "", "")
	}
	dot := strings.LastIndexByte(spec, '.')
	if dot <= 0 {
		return nil, fmt.Errorf("unrecognized union member %q", spec)
	}
	pkgPath, typeName := spec[:dot], spec[dot+1:]
	var targetPkg *types.Package
	if pkgPath == ownerPkg.Path() {
		targetPkg = ownerPkg
	} else if s.importer != nil {
		var err error
		targetPkg, err = s.importer.Import(pkgPath)
		if err != nil {
			return nil, err
		}
	}
	if targetPkg == nil {
		return nil, fmt.Errorf("package %s not loaded", pkgPath)
	}
	obj := targetPkg.Scope().Lookup(typeName)
	if obj == nil {
		return nil, fmt.Errorf("type %s.%s not found", pkgPath, typeName)
	}
	t := obj.Type()
	if isPtr {
		t = types.NewPointer(t)
	}
	// In LoGOs, union member *T is a non-nil pointer unless declared optional (which closed unions forbid).
	return s.resolveType(t, s.factsByPath[targetPkg.Path()], "", "")
}

func variantDisplayName(t *bindType) string {
	if t.Kind == kindNonNilPtr {
		return "Ptr" + variantDisplayName(t.Elem)
	}
	if named, ok := t.GoRef.(*types.Named); ok && named.Obj().Pkg() != nil {
		return named.Obj().Name()
	}
	switch t.Kind {
	case kindStruct:
		return t.Name
	case kindBool:
		return "Bool"
	case kindInt8:
		return "Int8"
	case kindInt16:
		return "Int16"
	case kindInt32:
		return "Int32"
	case kindInt64:
		return "Int64"
	case kindInt:
		return "Int"
	case kindUint8:
		return "Uint8"
	case kindUint16:
		return "Uint16"
	case kindUint32:
		return "Uint32"
	case kindUint64:
		return "Uint64"
	case kindUint:
		return "Uint"
	case kindFloat32:
		return "Float32"
	case kindFloat64:
		return "Float64"
	case kindString:
		return "String"
	case kindBytes:
		return "Bytes"
	default:
		if named, ok := t.GoRef.(*types.Named); ok {
			return named.Obj().Name()
		}
		return "Value"
	}
}

func containsHandle(t *bindType) bool {
	if t == nil {
		return false
	}
	if t.Kind == kindHandle {
		return true
	}
	return containsHandle(t.Elem) || containsHandle(t.MapKey)
}

func (s *nativeSchema) markRecursiveEdges() {
	for _, sd := range s.Structs {
		for _, f := range sd.Fields {
			if inlineReachesStruct(f.Type, sd.Name, map[string]bool{}) {
				f.Boxed = true
			}
		}
	}
	for _, ud := range s.Unions {
		for _, v := range ud.Variants {
			if inlineReachesUnion(v.Type, ud.Name, map[string]bool{}) {
				v.Boxed = true
			}
		}
	}
}

func inlineReachesStruct(t *bindType, target string, visited map[string]bool) bool {
	if t == nil {
		return false
	}
	switch t.Kind {
	case kindOption, kindNonNilPtr, kindArray:
		return inlineReachesStruct(t.Elem, target, visited)
	case kindStruct:
		if t.Struct.Name == target {
			return true
		}
		key := "S:" + t.Struct.Name
		if visited[key] {
			return false
		}
		visited[key] = true
		for _, f := range t.Struct.Fields {
			if !f.Boxed && inlineReachesStruct(f.Type, target, visited) {
				return true
			}
		}
	case kindUnion:
		key := "U:" + t.Union.Name
		if visited[key] {
			return false
		}
		visited[key] = true
		for _, v := range t.Union.Variants {
			if !v.Boxed && inlineReachesStruct(v.Type, target, visited) {
				return true
			}
		}
	}
	return false
}

func inlineReachesUnion(t *bindType, target string, visited map[string]bool) bool {
	if t == nil {
		return false
	}
	switch t.Kind {
	case kindOption, kindNonNilPtr, kindArray:
		return inlineReachesUnion(t.Elem, target, visited)
	case kindUnion:
		if t.Union.Name == target {
			return true
		}
		key := "U:" + t.Union.Name
		if visited[key] {
			return false
		}
		visited[key] = true
		for _, v := range t.Union.Variants {
			if !v.Boxed && inlineReachesUnion(v.Type, target, visited) {
				return true
			}
		}
	case kindStruct:
		key := "S:" + t.Struct.Name
		if visited[key] {
			return false
		}
		visited[key] = true
		for _, f := range t.Struct.Fields {
			if !f.Boxed && inlineReachesUnion(f.Type, target, visited) {
				return true
			}
		}
	}
	return false
}

func (s *nativeSchema) orderDefinitions() {
	slices.SortFunc(s.Structs, func(a, b *structDef) int {
		return strings.Compare(a.Name, b.Name)
	})
	slices.SortFunc(s.Unions, func(a, b *unionDef) int {
		return strings.Compare(a.Name, b.Name)
	})
	slices.SortFunc(s.Handles, func(a, b *handleDef) int {
		return strings.Compare(a.Name, b.Name)
	})
}

func (s *nativeSchema) qualifier(p *types.Package) string {
	if alias, ok := s.PkgImports[p.Path()]; ok {
		return alias
	}
	alias := fmt.Sprintf("p%d", len(s.PkgImports))
	s.PkgImports[p.Path()] = alias
	return alias
}

func (s *nativeSchema) goTypeString(t *bindType) string {
	return types.TypeString(t.GoRef, s.qualifier)
}

func sanitizeCIdent(s string) string {
	var b strings.Builder
	for _, r := range s {
		switch {
		case (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (b.Len() > 0 && r >= '0' && r <= '9') || r == '_':
			b.WriteRune(r)
		case r >= '0' && r <= '9':
			b.WriteByte('_')
			b.WriteRune(r)
		default:
			if b.Len() > 0 && !strings.HasSuffix(b.String(), "_") {
				b.WriteByte('_')
			}
		}
	}
	out := strings.Trim(b.String(), "_")
	if out == "" {
		return "pkg"
	}
	return out
}

func pascalIdent(s string) string {
	clean := sanitizeCIdent(s)
	var b strings.Builder
	for part := range strings.SplitSeq(clean, "_") {
		if part == "" {
			continue
		}
		r, n := utf8.DecodeRuneInString(part)
		b.WriteRune(unicode.ToUpper(r))
		b.WriteString(part[n:])
	}
	if b.Len() == 0 {
		return "Pkg"
	}
	return b.String()
}

func snakeIdent(s string) string {
	if s == "" {
		return "v"
	}
	runes := []rune(s)
	var b strings.Builder
	for i, r := range runes {
		if r == '_' || (!unicode.IsLetter(r) && !unicode.IsDigit(r)) {
			if b.Len() > 0 && !strings.HasSuffix(b.String(), "_") {
				b.WriteByte('_')
			}
			continue
		}
		if unicode.IsUpper(r) {
			if i > 0 {
				prev := runes[i-1]
				nextLower := i+1 < len(runes) && unicode.IsLower(runes[i+1])
				if unicode.IsLower(prev) || unicode.IsDigit(prev) || (unicode.IsUpper(prev) && nextLower) {
					if !strings.HasSuffix(b.String(), "_") {
						b.WriteByte('_')
					}
				}
			}
			b.WriteRune(unicode.ToLower(r))
		} else {
			b.WriteRune(r)
		}
	}
	out := strings.Trim(b.String(), "_")
	if out == "" {
		return "v"
	}
	if out[0] >= '0' && out[0] <= '9' {
		return "_" + out
	}
	return out
}
