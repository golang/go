// Copyright 2024 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// This file implements typechecking of literals.

package types2

import (
	"cmd/compile/internal/syntax"
	"go/constant"
	. "internal/types/errors"
	"strings"
)

// langCompat reports an error if the representation of a numeric
// literal is not compatible with the current language version.
func (check *Checker) langCompat(lit *syntax.BasicLit) {
	s := lit.Value
	if len(s) <= 2 || check.allowVersion(go1_13) {
		return
	}
	// len(s) > 2
	if strings.Contains(s, "_") {
		check.versionErrorf(lit, go1_13, "underscore in numeric literal")
		return
	}
	if s[0] != '0' {
		return
	}
	radix := s[1]
	if radix == 'b' || radix == 'B' {
		check.versionErrorf(lit, go1_13, "binary literal")
		return
	}
	if radix == 'o' || radix == 'O' {
		check.versionErrorf(lit, go1_13, "0o/0O-style octal literal")
		return
	}
	if lit.Kind != syntax.IntLit && (radix == 'x' || radix == 'X') {
		check.versionErrorf(lit, go1_13, "hexadecimal floating-point literal")
	}
}

func (check *Checker) basicLit(x *operand, e *syntax.BasicLit) {
	switch e.Kind {
	case syntax.IntLit, syntax.FloatLit, syntax.ImagLit:
		check.langCompat(e)
		// The max. mantissa precision for untyped numeric values
		// is 512 bits, or 4048 bits for each of the two integer
		// parts of a fraction for floating-point numbers that are
		// represented accurately in the go/constant package.
		// Constant literals that are longer than this many bits
		// are not meaningful; and excessively long constants may
		// consume a lot of space and time for a useless conversion.
		// Cap constant length with a generous upper limit that also
		// allows for separators between all digits.
		const limit = 10000
		if len(e.Value) > limit {
			check.errorf(e, InvalidConstVal, "excessively long constant: %s... (%d chars)", e.Value[:10], len(e.Value))
			x.invalidate()
			return
		}
	}
	x.setConst(e.Kind, e.Value)
	if !x.isValid() {
		// The parser already establishes syntactic correctness.
		// If we reach here it's because of number under-/overflow.
		// TODO(gri) setConst (and in turn the go/constant package)
		// should return an error describing the issue.
		check.errorf(e, InvalidConstVal, "malformed constant: %s", e.Value)
		x.invalidate()
		return
	}
	// Ensure that integer values don't overflow (go.dev/issue/54280).
	x.expr = e // make sure that check.overflow below has an error position
	check.overflow(x, opPos(x.expr))
}

func (check *Checker) funcLit(x *operand, e *syntax.FuncLit) {
	if sig, ok := check.typ(e.Type).(*Signature); ok {
		// Set the Scope's extent to the complete "func (...) {...}"
		// so that Scope.Innermost works correctly.
		sig.scope.pos = e.Pos()
		sig.scope.end = endPos(e)
		if !check.conf.IgnoreFuncBodies && e.Body != nil {
			// Anonymous functions are considered part of the
			// init expression/func declaration which contains
			// them: use existing package-level declaration info.
			decl := check.decl // capture for use in closure below
			iota := check.iota // capture for use in closure below (go.dev/issue/22345)
			// Don't type-check right away because the function may
			// be part of a type definition to which the function
			// body refers. Instead, type-check as soon as possible,
			// but before the enclosing scope contents changes (go.dev/issue/22992).
			check.later(func() {
				check.funcBody(decl, "<function literal>", sig, e.Body, iota)
			}).describef(e, "func literal")
		}
		x.mode_ = value
		x.typ_ = sig
	} else {
		check.errorf(e, InvalidSyntaxTree, "invalid function literal %v", e)
		x.invalidate()
	}
}

func (check *Checker) compositeLit(T *target, x *operand, e *syntax.CompositeLit) {
	var typ, base Type
	var isElem bool // true if composite literal is an untyped element of an enclosing composite literal

	switch {
	case e.Type != nil:
		// composite literal type present - use it
		// [...]T array types may only appear with composite literals.
		// Check for them here so we don't have to handle ... in general.
		if atyp, _ := e.Type.(*syntax.ArrayType); atyp != nil && isdddArray(atyp) {
			// We have an "open" [...]T array type.
			// Create a new ArrayType with unknown length (-1)
			// and finish setting it up after analyzing the literal.
			typ = &Array{len: -1, elem: check.varType(atyp.Elem)}
		} else {
			typ = check.typ(e.Type)
		}
		base = typ

	case T != nil:
		// no composite literal type present - use assignment context
		assert(T.typ != nil)
		// report a version error only if we have an inferred type that is not a hint
		_ = T.hint || check.verifyVersionf(e, go1_28, "missing type in composite literal")
		typ = T.typ
		base = typ
		// *T implies &T{}
		u := CommonUnderlying(base)
		if b, ok := deref(u); ok {
			base = b
		}
		isElem = T.hint

	default:
		// no composite literal type present
		// TODO(gri) provide better error messages depending on context
		check.error(e, UntypedLit, "missing type in composite literal")
		// continue with invalid type so that elements are "used" (go.dev/issue/69092)
		typ = Typ[Invalid]
		base = typ
	}

	// We cannot create a literal of an incomplete type; make sure it's complete.
	if !check.isComplete(base) {
		x.invalidate()
		return
	}

	switch utyp := CommonUnderlying(base).(type) {
	case *Struct:
		if len(e.ElemList) == 0 {
			break
		}
		// Convention for error messages on invalid struct literals:
		// we mention the struct type only if it clarifies the error
		// (e.g., a duplicate field error doesn't need the struct type).
		if _, ok := e.ElemList[0].(*syntax.KeyValueExpr); ok {
			// all elements must have keys
			visited := make(trie[*Var])
			for _, e := range e.ElemList {
				kv, _ := e.(*syntax.KeyValueExpr)
				if kv == nil {
					check.error(e, MixedStructLit, "mixture of field:value and value elements in struct literal")
					check.use(e)
					continue
				}
				key, _ := kv.Key.(*syntax.Name)
				// do all possible checks early (before exiting due to errors)
				// so we don't drop information on the floor
				if key == nil {
					check.genericExpr(nil, x, kv.Value)
					check.errorf(kv, InvalidLitField, "invalid field name %s in struct literal", kv.Key)
					continue
				}
				// Look up key in base rather than utyp so that methods attached to base
				// are found and shadow promoted fields at deeper levels. If base is a type
				// parameter, lookupFieldOrMethod only considers constraint methods; fall
				// back to utyp to find struct fields. Use addressable = true so pointer-
				// receiver methods are found as well. See go.dev/issue/82751.
				obj, index, indirect := lookupFieldOrMethod(base, true, check.pkg, key.Value, false)
				if obj == nil && isTypeParam(base) {
					obj, index, indirect = lookupFieldOrMethod(utyp, true, check.pkg, key.Value, false)
				}
				if obj == nil {
					check.genericExpr(nil, x, kv.Value)
					if index != nil {
						check.errorf(kv.Key, AmbiguousSelector, "ambiguous selector %s in struct literal of type %s", key.Value, base)
						continue
					}
					alt, _, _ := lookupFieldOrMethod(utyp, true, check.pkg, key.Value, true)
					if _, ok := alt.(*Var); !ok {
						alt = nil
					} else if o, _, _ := lookupFieldOrMethod(base, true, alt.Pkg(), alt.Name(), false); o != nil && o != alt {
						alt = nil
					}
					msg := check.lookupError(base, key.Value, alt, true)
					check.error(kv.Key, MissingLitField, msg)
					continue
				}
				fld, _ := obj.(*Var)
				if fld == nil {
					check.genericExpr(nil, x, kv.Value)
					check.errorf(kv.Key, MissingLitField, "%s is not a field", kv.Key)
					continue
				}
				// we can now check the value using the field target type
				etyp := fld.typ
				check.genericExpr(newTarget(etyp, "struct field"), x, kv.Value)
				if len(index) > 1 && !check.verifyVersionf(kv.Key, go1_27, "use of promoted field %s in struct literal of type %s", fieldPath(utyp, index), base) {
					continue
				}
				if indirect {
					check.errorf(kv.Key, InvalidLitField, "invalid implicit pointer indirection to reach %s", kv.Key)
					continue
				}
				check.recordUse(key, fld)
				check.assignment(x, etyp, "struct literal")
				if alt, n := visited.insert(index, fld); n != 0 {
					if fld == alt {
						check.errorf(kv, DuplicateLitField, "duplicate field name %s in struct literal", fld.name)
					} else if n < len(index) {
						check.errorf(kv, DuplicateLitField, "cannot specify promoted field %s and enclosing embedded field %s", fld.name, alt.name)
					} else { // n > len(index)
						check.errorf(kv, DuplicateLitField, "cannot specify embedded field %s and enclosed promoted field %s", fld.name, alt.name)
					}
				}
			}
		} else {
			// no element must have a key
			fields := utyp.fields
			for i, e := range e.ElemList {
				if kv, _ := e.(*syntax.KeyValueExpr); kv != nil {
					check.error(kv, MixedStructLit, "mixture of field:value and value elements in struct literal")
					check.use(kv.Value)
					continue
				}
				if i >= len(fields) {
					check.genericExpr(nil, x, e)
					check.errorf(x, InvalidStructLit, "too many values in struct literal of type %s", base)
					break // cannot continue
				}
				// i < len(fields)
				fld := fields[i]
				etyp := fld.typ
				check.genericExpr(newTarget(etyp, "struct field"), x, e)
				if !fld.Exported() && fld.pkg != check.pkg {
					check.errorf(x, UnexportedLitField, "implicit assignment to unexported field %s in struct literal of type %s", fld.name, base)
					continue
				}
				check.assignment(x, etyp, "struct literal")
			}
			if len(e.ElemList) < len(fields) {
				var hint string
				for _, fld := range fields {
					if !fld.Exported() && fld.pkg != check.pkg {
						hint = " (type has unexported fields - use key:value pairs)"
						break
					}
				}
				check.errorf(inNode(e, e.Rbrace), InvalidStructLit, "too few values in struct literal of type %s%s", base, hint)
				// ok to continue
			}
		}

	case *Array:
		n := check.indexedElts(e.ElemList, utyp.elem, utyp.len)
		// If we have an array of unknown length (usually [...]T arrays, but also
		// arrays [n]T where n is invalid) set the length now that we know it and
		// record the type for the array (usually done by check.typ which is not
		// called for [...]T). We handle [...]T arrays and arrays with invalid
		// length the same here because it makes sense to "guess" the length for
		// the latter if we have a composite literal; e.g. for [n]int{1, 2, 3}
		// where n is invalid for some reason, it seems fair to assume it should
		// be 3 (see also Checked.arrayLength and go.dev/issue/27346).
		if utyp.len < 0 {
			utyp.len = n
			// e.Type is missing if we have a composite literal element
			// that is itself a composite literal with omitted type. In
			// that case there is nothing to record (there is no type in
			// the source at that point).
			if e.Type != nil {
				check.recordTypeAndValue(e.Type, typexpr, utyp, nil)
			}
		}

	case *Slice:
		check.indexedElts(e.ElemList, utyp.elem, -1)

	case *Map:
		// If the map key type is an interface (but not a type parameter),
		// the type of a constant key must be considered when checking for
		// duplicates.
		keyIsInterface := isNonTypeParamInterface(utyp.key)
		visited := make(map[any][]Type, len(e.ElemList))
		for _, e := range e.ElemList {
			kv, _ := e.(*syntax.KeyValueExpr)
			if kv == nil {
				check.error(e, MissingLitKey, "missing key in map literal")
				check.use(e)
				continue
			}
			check.genericExpr(newHint(utyp.key, "map key"), x, kv.Key)
			check.assignment(x, utyp.key, "map literal")
			if !x.isValid() {
				continue
			}
			if x.mode() == constant_ {
				duplicate := false
				xkey := keyVal(x.val)
				if keyIsInterface {
					for _, vtyp := range visited[xkey] {
						if Identical(vtyp, x.typ()) {
							duplicate = true
							break
						}
					}
					visited[xkey] = append(visited[xkey], x.typ())
				} else {
					_, duplicate = visited[xkey]
					visited[xkey] = nil
				}
				if duplicate {
					check.errorf(x, DuplicateLitKey, "duplicate key %s in map literal", x.val)
					continue
				}
			}
			check.genericExpr(newHint(utyp.elem, "map value"), x, kv.Value)
			check.assignment(x, utyp.elem, "map literal")
		}

	default:
		// when "using" all elements unpack KeyValueExpr
		// explicitly because check.use doesn't accept them
		for _, e := range e.ElemList {
			if kv, _ := e.(*syntax.KeyValueExpr); kv != nil {
				// Ideally, we should also "use" kv.Key but we can't know
				// if it's an externally defined struct key or not. Going
				// forward anyway can lead to other errors. Give up instead.
				e = kv.Value
			}
			check.use(e)
		}
		// if utyp is invalid, an error was reported before
		if isValid(utyp) {
			var qualifier string
			if isElem {
				qualifier = " element"
			}
			var cause string
			if utyp == nil {
				cause = " (no common underlying type)"
			}
			check.errorf(e, InvalidLit, "invalid composite literal%s type %s%s", qualifier, typ, cause)
			x.invalidate()
			return
		}
	}

	x.mode_ = value
	x.typ_ = typ
}

// indexedElts checks the elements (elts) of an array or slice composite literal
// against the literal's element type (typ), and the element indices against
// the literal length if known (length >= 0). It returns the length of the
// literal (maximum index value + 1).
func (check *Checker) indexedElts(elts []syntax.Expr, typ Type, length int64) int64 {
	visited := make(map[int64]bool, len(elts))
	var index, max int64 // implicit index of next element and its max value; valid if >= 0
	for _, e := range elts {
		// determine and check index
		eval := e
		i := index // index of current element; valid if >= 0
		if kv, _ := e.(*syntax.KeyValueExpr); kv != nil {
			var t Type
			if t, i = check.index(kv.Key, length); isValid(t) && i < 0 {
				check.errorf(e, InvalidLitIndex, "index %s must be integer constant", kv.Key)
			}
			eval = kv.Value
		} else if length >= 0 && i >= length {
			check.errorf(e, OversizeArrayLit, "index %d is out of bounds (>= %d)", i, length)
			i = -1
		}

		// check for duplicate entries and advance index
		if index >= 0 {
			// if we have a valid explicit index, update index
			if i >= 0 {
				index = i
				if visited[index] {
					check.errorf(e, DuplicateLitKey, "duplicate index %d in array or slice literal", index)
				}
				visited[index] = true
			}
			index++
			if index < 0 {
				// index overflow
				// TODO(gri) define a dedicated error code
				check.error(e, TypeTooLarge, "array or slice too large")
			} else if index > max {
				max = index
			}
		}

		// check element against composite literal element type
		var x operand
		check.genericExpr(newHint(typ, "array or slice element"), &x, eval)
		check.assignment(&x, typ, "array or slice literal")
	}
	return max
}

// keyVal maps a complex, float, integer, string or boolean constant value
// to the corresponding complex128, float64, int64, uint64, string, or bool
// Go value if possible; otherwise it returns x.
// A complex constant that can be represented as a float (such as 1.2 + 0i)
// is returned as a floating point value; if a floating point value can be
// represented as an integer (such as 1.0) it is returned as an integer value.
// This ensures that constants of different kind but equal value (such as
// 1.0 + 0i, 1.0, 1) result in the same value.
func keyVal(x constant.Value) any {
	switch x.Kind() {
	case constant.Complex:
		f := constant.ToFloat(x)
		if f.Kind() != constant.Float {
			r, _ := constant.Float64Val(constant.Real(x))
			i, _ := constant.Float64Val(constant.Imag(x))
			return complex(r, i)
		}
		x = f
		fallthrough
	case constant.Float:
		i := constant.ToInt(x)
		if i.Kind() != constant.Int {
			v, _ := constant.Float64Val(x)
			return v
		}
		x = i
		fallthrough
	case constant.Int:
		if v, ok := constant.Int64Val(x); ok {
			return v
		}
		if v, ok := constant.Uint64Val(x); ok {
			return v
		}
	case constant.String:
		return constant.StringVal(x)
	case constant.Bool:
		return constant.BoolVal(x)
	}
	return x
}
