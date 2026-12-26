// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package facts

import (
	"go/token"
	"iter"
	"strconv"
	"strings"

	"cmd/compile/internal/types2"
)

// AliasDefaultPath tags default facts owned directly by an exported struct alias.
const AliasDefaultPath = "A"

func writeDefaults(pkg *types2.Package, info *types2.Info, f *Facts) {
	if pkg == nil || pkg.Scope() == nil || info == nil || len(info.LogosFieldDefaults) == 0 && len(pkg.Imports()) == 0 {
		return
	}
	plan := FactoryNamePlan(info, pkg)
	// A generated factory has no checked declaration for writeOpts to
	// visit. Restore its result with the same option paths as its field.
	for _, opt := range f.Opts {
		head, _, _ := strings.Cut(opt.Path, ".")
		field, ok := strings.CutPrefix(head, "F")
		if !ok {
			continue
		}
		if name := plan[opt.Object+"."+field]; name != "" {
			f.Opts = appendUnique(f.Opts, PathFact{Object: name, Path: "R0" + opt.Path[len(head):]})
		}
	}
	var seen map[DefaultFact]struct{}
	add := func(d DefaultFact) {
		if seen == nil {
			seen = make(map[DefaultFact]struct{}, len(plan))
			for _, prior := range f.Defaults {
				seen[prior] = struct{}{}
			}
		}
		if _, ok := seen[d]; !ok {
			seen[d] = struct{}{}
			f.Defaults = append(f.Defaults, d)
		}
	}
	for _, name := range pkg.Scope().Names() {
		obj, ok := pkg.Scope().Lookup(name).(*types2.TypeName)
		if !ok || obj == nil || !obj.Exported() {
			continue
		}
		if alias, ok := obj.Type().(*types2.Alias); ok && alias.Obj().Pkg() == pkg {
			orig := alias.Origin()
			unaliased := types2.Unalias(orig)
			if _, isNamed := unaliased.(*types2.Named); !isNamed {
				owner := alias.Obj().Name()
				if AliasBase(orig) != orig {
					for element := range AliasDefaults(info, orig) {
						factories := make(map[string]string)
						for field := range element.Fields {
							factory := ElementDefaultName(owner, element.Path, field)
							factories[field] = factory
							add(DefaultFact{Type: owner + "." + element.Path, Field: field, Text: owner + "/" + factory})
						}
						if len(factories) != 0 {
							writeElementOpts(f, owner, element.Path, element.Type, factories)
						}
					}
				} else if st, isStruct := unaliased.(*types2.Struct); isStruct {
					factories := make(map[string]string)
					for _, d := range info.LogosFieldDefaults[st] {
						if d.Owner == "" && d.Field != "_" {
							factory := ElementDefaultName(owner, AliasDefaultPath, d.Field)
							factories[d.Field] = factory
							add(DefaultFact{Type: owner + "." + AliasDefaultPath, Field: d.Field, Text: owner + "/" + factory})
						}
					}
					if len(factories) != 0 {
						writeElementOpts(f, owner, AliasDefaultPath, st, factories)
					}
				} else {
					for path, elem := range DefaultElements(unaliased) {
						factories := make(map[string]string)
						for _, d := range info.LogosFieldDefaults[elem] {
							if d.Owner == "" && d.Field != "_" {
								factory := ElementDefaultName(owner, path, d.Field)
								factories[d.Field] = factory
								add(DefaultFact{Type: owner + "." + path, Field: d.Field, Text: owner + "/" + factory})
							}
						}
						if len(factories) != 0 {
							writeElementOpts(f, owner, path, elem, factories)
						}
					}
				}
				continue
			}
		}
		named, ok := types2.Unalias(obj.Type()).(*types2.Named)
		if !ok || named.Obj().Pkg() != pkg {
			continue
		}
		st, ok := named.Origin().Underlying().(*types2.Struct)
		if !ok {
			owner := named.Obj().Name()
			for element := range CollectionDefaults(info, named.Origin()) {
				factories := make(map[string]string)
				for field := range element.Fields {
					factory := ElementDefaultName(owner, element.Path, field)
					factories[field] = factory
					add(DefaultFact{Type: owner + "." + element.Path, Field: field, Text: owner + "/" + factory})
				}
				writeElementOpts(f, owner, element.Path, element.Type, factories)
			}
			continue
		}
		if named.TypeArgs().Len() != 0 {
			continue
		}
		for _, d := range info.LogosFieldDefaults[st] {
			if t := plan[d.Owner+"."+d.Field]; t != "" {
				add(DefaultFact{Type: named.Obj().Name(), Field: d.Field, Text: d.Owner + "/" + t})
			}
		}
	}
}

func aliasOwnsElementShapes(alias *types2.Alias) bool {
	if alias == nil {
		return false
	}
	unaliased := types2.Unalias(alias.Origin())
	if _, isNamed := unaliased.(*types2.Named); isNamed {
		return false
	}
	if _, isStruct := unaliased.(*types2.Struct); isStruct {
		return true
	}
	for range DefaultElements(unaliased) {
		return true
	}
	return false
}

func AliasBase(alias *types2.Alias) *types2.Alias {
	if alias == nil {
		return nil
	}
	pkg := alias.Obj().Pkg()
	for step := 0; alias.Obj().Pkg() == pkg && step < 256; step++ {
		parent, ok := alias.Rhs().(*types2.Alias)
		if !ok || !aliasOwnsElementShapes(parent) {
			break
		}
		alias = parent
	}
	return alias
}

type AliasElement struct {
	Owner    *types2.Alias
	Path     string
	Type     *types2.Struct
	checked  []types2.LogosFieldDefault
	imported []DefaultFact
	object   string
}

func (e AliasElement) Fields(yield func(string, *DefaultFact) bool) {
	for _, d := range e.checked {
		if d.Owner == "" && d.Field != "_" && !yield(d.Field, nil) {
			return
		}
	}
	for i := range e.imported {
		d := &e.imported[i]
		if d.Type == e.object && d.Field != "_" && !yield(d.Field, d) {
			return
		}
	}
}

func (e AliasElement) HasDefaults() bool {
	for range e.Fields {
		return true
	}
	return false
}

// AliasDefaults resolves the defaulted struct or container elements inherited
// by a derived struct/container alias, stopping at the first foreign alias or
// same-package base alias that declares the struct shape.
func AliasDefaults(info *types2.Info, alias *types2.Alias) iter.Seq[AliasElement] {
	return func(yield func(AliasElement) bool) {
		if alias == nil {
			return
		}
		unaliased := types2.Unalias(alias)
		if _, isNamed := unaliased.(*types2.Named); isNamed {
			return
		}
		switch unaliased.(type) {
		case *types2.Struct, *types2.Array, *types2.Slice, *types2.Map, *types2.Pointer:
		default:
			return
		}
		owner := AliasBase(alias)
		if owner == alias {
			return
		}
		if pkg := owner.Obj().Pkg(); pkg != alias.Obj().Pkg() {
			var imported []DefaultFact
			if f, _ := Lookup(pkg.Path()); f != nil {
				imported = f.Defaults
			}
			if st, isStruct := types2.Unalias(owner).(*types2.Struct); isStruct {
				el := AliasElement{Owner: owner, Path: AliasDefaultPath, Type: st, imported: imported, object: owner.Obj().Name() + "." + AliasDefaultPath}
				if el.HasDefaults() {
					yield(el)
				}
				return
			}
			for path, elem := range DefaultElements(types2.Unalias(owner)) {
				el := AliasElement{Owner: owner, Path: path, Type: elem, imported: imported, object: owner.Obj().Name() + "." + path}
				if el.HasDefaults() && !yield(el) {
					return
				}
			}
			return
		}
		origUnaliased := types2.Unalias(owner.Origin())
		if origSt, isStruct := origUnaliased.(*types2.Struct); isStruct {
			defaults := info.LogosFieldDefaults[origSt]
			if len(defaults) == 0 {
				return
			}
			concrete, ok := types2.Unalias(owner).(*types2.Struct)
			if !ok {
				return
			}
			el := AliasElement{Owner: owner, Path: AliasDefaultPath, Type: concrete, checked: defaults}
			if el.HasDefaults() {
				yield(el)
			}
			return
		}
		concreteByPath := make(map[string]*types2.Struct)
		for path, st := range DefaultElements(types2.Unalias(owner)) {
			concreteByPath[path] = st
		}
		for path, origElem := range DefaultElements(origUnaliased) {
			defaults := info.LogosFieldDefaults[origElem]
			concrete := concreteByPath[path]
			if len(defaults) == 0 || concrete == nil {
				continue
			}
			el := AliasElement{Owner: owner, Path: path, Type: concrete, checked: defaults}
			if el.HasDefaults() && !yield(el) {
				return
			}
		}
	}
}

func CollectionBase(named *types2.Named) *types2.Named {
	pkg := named.Obj().Pkg()
	for named.Obj().Pkg() == pkg {
		parent, ok := types2.Unalias(types2.LogosCtNamedRHS(named)).(*types2.Named)
		if !ok {
			break
		}
		named = parent
	}
	return named
}

type CollectionElement struct {
	Owner    *types2.Named
	Path     string
	Type     *types2.Struct
	checked  []types2.LogosFieldDefault
	imported []DefaultFact
	object   string
}

// Fields pairs each field with its original fact when the factory must be
// checked against an imported package. Local defaults have no archive row.
func (e CollectionElement) Fields(yield func(string, *DefaultFact) bool) {
	for _, d := range e.checked {
		if d.Owner == "" && d.Field != "_" && !yield(d.Field, nil) {
			return
		}
	}
	for i := range e.imported {
		d := &e.imported[i]
		if d.Type == e.object && d.Field != "_" && !yield(d.Field, d) {
			return
		}
	}
}

func (e CollectionElement) HasDefaults() bool {
	for range e.Fields {
		return true
	}
	return false
}

// CollectionDefaults stops at the first foreign declaration. Its exported
// factories already bind any earlier package's private type arguments.
func CollectionDefaults(info *types2.Info, named *types2.Named) iter.Seq[CollectionElement] {
	return func(yield func(CollectionElement) bool) {
		switch named.Underlying().(type) {
		case *types2.Array, *types2.Slice, *types2.Map, *types2.Pointer:
		default:
			return
		}
		owner := CollectionBase(named)
		if pkg := owner.Obj().Pkg(); pkg != named.Obj().Pkg() {
			var imported []DefaultFact
			if f, _ := Lookup(pkg.Path()); f != nil {
				imported = f.Defaults
			}
			for path, elem := range DefaultElements(owner.Underlying()) {
				if !yield(CollectionElement{Owner: owner, Path: path, Type: elem, imported: imported, object: owner.Obj().Name() + "." + path}) {
					return
				}
			}
			return
		}
		for path, elem := range DefaultElements(types2.LogosCtNamedRHS(owner.Origin())) {
			defaults := info.LogosFieldDefaults[elem]
			if len(defaults) == 0 {
				continue
			}
			concrete := types2.LogosCtSubstituteNamed(elem, owner, info.LogosContext).(*types2.Struct)
			if !yield(CollectionElement{Owner: owner, Path: path, Type: concrete, checked: defaults}) {
				return
			}
		}
	}
}

// writeElementOpts records the options that the collection declaration
// spells in an element, on the collection and on the factories, alias, and
// helper generated for that element. An option inside a field of defined
// type stays on that type's declaration.
func writeElementOpts(f *Facts, owner, path string, elem *types2.Struct, factories map[string]string) {
	var alias string
	for field := range factories {
		if !token.IsExported(field) {
			alias = ElementDefaultName(owner, path, "")
			break
		}
	}
	emit := func(object, at string) {
		f.Opts = appendUnique(f.Opts, PathFact{Object: object, Path: at})
	}
	prefix := ""
	if path != AliasDefaultPath {
		prefix = strings.Join(strings.Split(path, ""), ".") + "."
	}
	seen := make(map[*types2.Named]bool)
	for i := range elem.NumFields() {
		field := elem.Field(i)
		if field.Name() == "_" {
			continue
		}
		head := "F" + field.Name()
		factory := factories[field.Name()]
		walkOwnedOpts(field.Type(), []string{head}, func(steps []string) {
			at := joinPath(steps)
			emit(owner, prefix+at)
			if factory != "" {
				emit(factory, "R0"+at[len(head):])
			}
			if alias != "" {
				emit(alias, at)
				emit(alias+"_", "P0.D."+at)
				emit(alias+"_", "R0.D."+at)
			}
		}, seen)
	}
}

func DefaultElements(typ types2.Type) iter.Seq2[string, *types2.Struct] {
	return func(yield func(string, *types2.Struct) bool) {
		walkDefaultElements(typ, "", yield)
	}
}

func walkDefaultElements(typ types2.Type, path string, yield func(string, *types2.Struct) bool) bool {
	switch t := types2.Unalias(typ).(type) {
	case *types2.Array:
		return walkDefaultElements(t.Elem(), path+"E", yield)
	case *types2.Slice:
		return walkDefaultElements(t.Elem(), path+"E", yield)
	case *types2.Map:
		return walkDefaultElements(t.Key(), path+"K", yield) && walkDefaultElements(t.Elem(), path+"E", yield)
	case *types2.Pointer:
		return walkDefaultElements(t.Elem(), path+"D", yield)
	case *types2.Struct:
		return path == "" || yield(path, t)
	}
	return true
}

// ElementDefaultName uses the reserved namespace. The length separates
// the container and field even when either name contains underscores.
func ElementDefaultName(owner, path, field string) string {
	return "Logos_Default_" + path + "_" + strconv.Itoa(len(owner)) + "_" + owner + "_" + field
}
