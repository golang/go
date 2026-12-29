// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package json

import (
	"cmp"
	"reflect"
	"slices"
	"strings"
	"sync"
	"unicode"
)

type isZeroer interface {
	IsZero() bool
}

var isZeroerType = reflect.TypeFor[isZeroer]()

type walkMethodMode uint8

const (
	walkMethodNone walkMethodMode = iota
	walkMethodValue
	walkMethodAddr
)

type walkTypeInfo struct {
	kind          reflect.Kind
	isNumber      bool
	isPtrToNumber bool
	isByteSlice   bool
	mapKeyOK      bool
	nonAddrMethod walkMethodMode
	addrMethod    walkMethodMode
	fields        []walkField
}

func (info *walkTypeInfo) methodMode(canAddr bool) walkMethodMode {
	if canAddr {
		return info.addrMethod
	}
	return info.nonAddrMethod
}

var walkTypeCache sync.Map // map[reflect.Type]*walkTypeInfo

func lookupWalkTypeInfo(t reflect.Type) *walkTypeInfo {
	if v, ok := walkTypeCache.Load(t); ok {
		return v.(*walkTypeInfo)
	}
	return buildWalkTypeGraph(t)
}

func buildWalkTypeGraph(root reflect.Type) *walkTypeInfo {
	building := make(map[reflect.Type]*walkTypeInfo, 8)
	rootInfo := buildWalkTypeInfo(root, building)
	for t, info := range building {
		walkTypeCache.LoadOrStore(t, info)
	}
	return rootInfo
}

func buildWalkTypeInfo(t reflect.Type, building map[reflect.Type]*walkTypeInfo) *walkTypeInfo {
	if v, ok := walkTypeCache.Load(t); ok {
		return v.(*walkTypeInfo)
	}
	if info, ok := building[t]; ok {
		return info
	}
	kind := t.Kind()
	nonAddr, addr := computeWalkMethodModes(t)
	info := &walkTypeInfo{
		kind:          kind,
		isNumber:      t == numberType,
		isPtrToNumber: kind == reflect.Pointer && t.Elem() == numberType,
		isByteSlice:   kind == reflect.Slice && t.Elem().Kind() == reflect.Uint8 && !sliceElemHasJSONMethod(t.Elem()),
		mapKeyOK:      kind == reflect.Map && walkMapKeySupported(t.Key()),
		nonAddrMethod: nonAddr,
		addrMethod:    addr,
	}
	building[t] = info
	if kind == reflect.Struct {
		fields := finishWalkFields(allWalkFields(t))
		for i := range fields {
			if len(fields[i].index) == 1 {
				fields[i].singleIdx = fields[i].index[0]
			} else {
				fields[i].singleIdx = -1
			}
			fields[i].info = buildWalkTypeInfo(fields[i].typ, building)
		}
		info.fields = fields
	}
	return info
}

type walkField struct {
	name       string
	typ        reflect.Type
	info       *walkTypeInfo
	tag        bool
	index      []int
	singleIdx  int
	omitEmpty  bool
	omitZero   bool
	stdIsZero  bool
	addrIsZero bool
	quoted     bool
	firstHTML  string
	commaHTML  string
	isZero     func(reflect.Value) bool
}

type walkType struct {
	typ   reflect.Type
	index []int
}

type walkScan struct {
	fields []walkField
	next   []walkType
	count  map[reflect.Type]int
	nextC  map[reflect.Type]int
}

func (sc *walkScan) scanType(f walkType) {
	for i := range f.typ.NumField() {
		sf := f.typ.Field(i)
		ft := derefUnnamed(sf.Type)
		if !sf.IsExported() && (!sf.Anonymous || ft.Kind() != reflect.Struct) {
			continue
		}
		sc.considerField(f, sf, i, ft)
	}
}

func derefUnnamed(t reflect.Type) reflect.Type {
	if t.Name() == "" && t.Kind() == reflect.Pointer {
		return t.Elem()
	}
	return t
}

func (sc *walkScan) considerField(f walkType, sf reflect.StructField, i int, ft reflect.Type) {
	tag := sf.Tag.Get("json")
	if tag == "-" {
		return
	}
	name, opts, _ := strings.Cut(tag, ",")
	if !isValidWalkTag(name) {
		name = ""
	}
	index := append(slices.Clone(f.index), i)
	if name == "" && sf.Anonymous && ft.Kind() == reflect.Struct {
		sc.nextC[ft]++
		if sc.nextC[ft] == 1 {
			sc.next = append(sc.next, walkType{typ: ft, index: index})
		}
		return
	}
	field := walkField{
		name:      cmp.Or(name, sf.Name),
		typ:       sf.Type,
		tag:       name != "",
		index:     index,
		singleIdx: -1,
	}
	escaped := string(AppendEscaped(nil, field.name))
	field.firstHTML = `{"` + escaped + `":`
	field.commaHTML = `,"` + escaped + `":`
	for opt := range strings.SplitSeq(opts, ",") {
		switch opt {
		case "omitempty":
			field.omitEmpty = true
		case "omitzero":
			field.omitZero = true
		case "string":
			field.quoted = isQuotedWalkKind(ft.Kind())
		}
	}
	if field.omitZero {
		field.isZero, field.addrIsZero, field.stdIsZero = walkIsZero(sf.Type)
	}
	sc.fields = append(sc.fields, field)
	if sc.count[f.typ] > 1 {
		sc.fields = append(sc.fields, field)
	}
}

func isQuotedWalkKind(k reflect.Kind) bool {
	switch k {
	case reflect.Bool,
		reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64,
		reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Uintptr,
		reflect.Float32, reflect.Float64,
		reflect.String:
		return true
	}
	return false
}

func walkIsZero(ft reflect.Type) (isZero func(reflect.Value) bool, addrIsZero, stdIsZero bool) {
	switch {
	case !ft.Implements(isZeroerType) && !reflect.PointerTo(ft).Implements(isZeroerType):
		return nil, false, true
	case ft.Kind() == reflect.Interface && ft.Implements(isZeroerType):
		return func(v reflect.Value) bool {
			return v.IsNil() || (v.Elem().Kind() == reflect.Pointer && v.Elem().IsNil()) || v.Interface().(isZeroer).IsZero()
		}, false, false
	case ft.Kind() == reflect.Pointer && ft.Implements(isZeroerType):
		return func(v reflect.Value) bool {
			return v.IsNil() || v.Interface().(isZeroer).IsZero()
		}, false, false
	case ft.Implements(isZeroerType):
		return func(v reflect.Value) bool {
			return v.Interface().(isZeroer).IsZero()
		}, false, false
	}
	return func(v reflect.Value) bool {
		if !v.CanAddr() {
			v2 := reflect.New(v.Type()).Elem()
			v2.Set(v)
			v = v2
		}
		return v.Addr().Interface().(isZeroer).IsZero()
	}, true, false
}

func allWalkFields(t reflect.Type) []walkField {
	next := []walkType{{typ: t}}
	var count map[reflect.Type]int
	visited := map[reflect.Type]bool{}
	var done []walkField
	for len(next) > 0 {
		sc := &walkScan{count: count, nextC: map[reflect.Type]int{}}
		for _, f := range next {
			if !visited[f.typ] {
				visited[f.typ] = true
				sc.scanType(f)
			}
		}
		done = append(done, sc.fields...)
		next, count = sc.next, sc.nextC
	}
	return done
}

func compareWalkFields(a, b walkField) int {
	if c := strings.Compare(a.name, b.name); c != 0 {
		return c
	}
	if c := cmp.Compare(len(a.index), len(b.index)); c != 0 {
		return c
	}
	if a.tag != b.tag {
		if a.tag {
			return -1
		}
		return +1
	}
	return slices.Compare(a.index, b.index)
}

func finishWalkFields(fields []walkField) []walkField {
	slices.SortFunc(fields, compareWalkFields)
	var out []walkField
	for i := 0; i < len(fields); {
		n := 1
		for i+n < len(fields) && fields[i+n].name == fields[i].name {
			n++
		}
		if n == 1 || len(fields[i].index) != len(fields[i+1].index) || fields[i].tag != fields[i+1].tag {
			out = append(out, fields[i])
		}
		i += n
	}
	slices.SortFunc(out, func(a, b walkField) int { return slices.Compare(a.index, b.index) })
	return out
}

func isValidWalkTag(s string) bool {
	for _, c := range s {
		if !strings.ContainsRune("!#$%&()*+-./:;<=>?@[]^_{|}~ ", c) && !unicode.IsLetter(c) && !unicode.IsDigit(c) {
			return false
		}
	}
	return s != ""
}

func (s *Walk) appendStruct(buf []byte, rv reflect.Value, info *walkTypeInfo) ([]byte, error) {
	if err := s.EnterFrame(int64(len(buf))); err != nil {
		return buf, err
	}
	defer s.LeaveFrame()
	first := true
	fields := info.fields
	for i := range fields {
		f := &fields[i]
		var fv reflect.Value
		if f.singleIdx >= 0 {
			fv = rv.Field(f.singleIdx)
		} else {
			var ok bool
			fv, ok = fieldByWalkIndex(rv, f.index)
			if !ok {
				continue
			}
		}
		if f.omitEmpty || f.omitZero {
			copied := false
			if JSONV2 && f.omitZero && f.addrIsZero && !fv.CanAddr() {
				snapshot := reflect.New(fv.Type()).Elem()
				snapshot.Set(fv)
				fv = snapshot
				copied = true
			}
			if f.omitted(fv) {
				continue
			}
			if copied {
				fv = reflect.ValueOf(fv.Interface())
			}
		}
		if first {
			buf = append(buf, f.firstHTML...)
			first = false
		} else {
			buf = append(buf, f.commaHTML...)
		}
		var err error
		if buf, err = s.appendFieldValue(buf, f, fv); err != nil {
			return buf, err
		}
	}
	if first {
		return append(buf, '{', '}'), nil
	}
	return append(buf, '}'), nil
}

func (f *walkField) omitted(fv reflect.Value) bool {
	if f.omitEmpty && isEmptyWalkValue(fv) {
		return true
	}
	if !f.omitZero {
		return false
	}
	if f.stdIsZero {
		return fv.IsZero()
	}
	return f.isZero(fv)
}

func (s *Walk) appendFieldValue(buf []byte, f *walkField, fv reflect.Value) ([]byte, error) {
	if f.quoted {
		return s.appendStringOptionValue(buf, fv, f.info)
	}
	return s.appendValueWithInfo(buf, fv, f.info)
}

func fieldByWalkIndex(rv reflect.Value, index []int) (reflect.Value, bool) {
	for _, i := range index {
		if rv.Kind() == reflect.Pointer {
			if rv.IsNil() {
				return rv, false
			}
			rv = rv.Elem()
		}
		rv = rv.Field(i)
	}
	return rv, true
}

func isEmptyWalkValue(v reflect.Value) bool {
	switch v.Kind() {
	case reflect.Array, reflect.Map, reflect.Slice, reflect.String:
		return v.Len() == 0
	case reflect.Bool,
		reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64,
		reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Uintptr,
		reflect.Float32, reflect.Float64,
		reflect.Interface, reflect.Pointer:
		return v.IsZero()
	}
	return false
}
