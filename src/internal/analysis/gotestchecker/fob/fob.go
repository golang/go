// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Package fob defines a compact and deterministic binary encoding of
// values of "plain old data" types: booleans, numbers, and strings,
// and slices, pointers, maps, arrays and structs recursively composed
// from them. It is used to encode analysis facts.
//
// It uses ideas from golang.org/x/tools/gopls/internal/util/frob, but
// the encodings are unrelated. Its design goals include:
//
//   - Restricted: as with gob, types that recursively contain
//     functions, channels, and unsafe.Pointers are not supported,
//     and should not be used in fact types.
//     Types with custom GobEncode or Marshal{Binary,Text}
//     methods are also not supported; the caller is expected to fall
//     back upon gob in these cases.
//     Despite these restrictions, fob supports around 95% of
//     analysis.Fact types.
//
//   - Unstable: since the analysis framework already ensures that
//     producers and consumers of facts use the same source version,
//     the protocol needn't be stable, which makes implementation and
//     maintenance simpler.
//
//   - Deterministic: within an incremental build system,
//     reproducibility permits build pruning. Maps are emitted in
//     sorted (encoded) key order. Interfaces, which gob emits using
//     nondeterministic type IDs, are not supported.
//
//   - Compact and fast: the encoding is around 25% smaller than gob
//     for typical facts.
//
// Also:
//
//   - Unexported struct fields are ignored. Structs with only
//     unexported fields are not supported.
//
//   - Maps whose keys are (or contain) floats, or pointers, are not
//     supported, as their encodings might not uniquely identify their
//     values (see [checkMapKey]).
//
//   - Values are serialized as trees, not graphs, so shared subgraphs
//     are encoded repeatedly. Encoding a cyclic value results in a
//     panic.
//
//   - The encoding describes no types, so the encoder and decoder
//     must agree on types.
//
//   - The decoder's input is assumed to have been produced by an
//     encoder at the same source version. We assume the enclosing
//     system (e.g. go test) ensures data integrity of the channel
//     between encoder and decoder.
//
//   - The decoder is not designed to be hardened against
//     adversarial inputs, and is outside the scope of
//     https://go.dev/security/policy.
//
//   - All zero-length slices and maps (whether nil or not) are
//     decoded to nil.
package fob

// The encoding of a value is:
//
//   - for a boolean, int8, or uint8: one byte;
//   - for another integer: its varint (signed) or uvarint (unsigned);
//   - for a floating-point number: the uvarint of its byte-reversed
//     bits, so that common values with few significant bits are short;
//     and for a complex number, that of its real and imaginary parts;
//   - for a string: the uvarint of its length, then its bytes;
//   - for a slice: the uvarint of its length, then its elements;
//   - for an array: its elements;
//   - for a pointer: 0 if nil, or 1 followed by its element;
//   - for a map: the uvarint of its length, then its entries (key, then
//     value), in order of key encoding;
//   - for a struct with no exported fields: nothing; with one, that
//     field; and with two or more, a bitmap of the fields whose
//     encodings are not those of zero values (bit i%8 of byte i/8 for
//     the ith exported field), then the encodings of those fields.
//
// The value of a zero-size type is encoded as nothing.

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"math/bits"
	"reflect"
	"slices"
)

// A Codec encodes and decodes values of a specific type.
type Codec struct {
	t       reflect.Type
	kind    reflect.Kind // memoized t.Kind()
	elem    *Codec       // array, slice, or pointer element; map value
	key     *Codec       // map key
	fields  []field      // struct: exported fields, in order
	zeroLen int          // length of encoding of zero value of t (see [zeroLen])
}

// A field is an exported field of a struct.
type field struct {
	index int
	codec *Codec
}

// New returns a Codec for values of type t,
// or an error if t is not supported.
func New(t reflect.Type) (*Codec, error) {
	codecs := make(map[reflect.Type]*Codec)
	c, err := codecFor(codecs, t)
	if err != nil {
		return nil, err
	}
	for _, c := range codecs {
		c.zeroLen = zeroLen(c)
	}
	return c, nil
}

func codecFor(codecs map[reflect.Type]*Codec, t reflect.Type) (*Codec, error) {
	c, ok := codecs[t]
	if !ok {
		if t.Kind() != reflect.Interface {
			if m := hasCustomEncoding(t); m != nil {
				return nil, fmt.Errorf("type %v has custom encoding method %s", t, m.Method(0).Name)
			}
		}

		c = &Codec{t: t, kind: t.Kind()}

		codecs[t] = c // insert early, since types may be cyclic

		switch c.kind {
		case reflect.Bool,
			reflect.Int,
			reflect.Int8,
			reflect.Int16,
			reflect.Int32,
			reflect.Int64,
			reflect.Uint,
			reflect.Uint8,
			reflect.Uint16,
			reflect.Uint32,
			reflect.Uint64,
			reflect.Uintptr,
			reflect.Float32,
			reflect.Float64,
			reflect.Complex64,
			reflect.Complex128,
			reflect.String:
			// ok

		case reflect.Array, reflect.Slice, reflect.Pointer:
			elem, err := codecFor(codecs, t.Elem())
			if err != nil {
				return nil, err
			}
			c.elem = elem

		case reflect.Map:
			if err := checkMapKey(t.Key()); err != nil {
				return nil, fmt.Errorf("map key type %v: %v", t.Key(), err)
			}
			key, err := codecFor(codecs, t.Key())
			if err != nil {
				return nil, err
			}
			elem, err := codecFor(codecs, t.Elem())
			if err != nil {
				return nil, err
			}
			c.key, c.elem = key, elem

		case reflect.Struct:
			unexported := false
			for i := range t.NumField() {
				f := t.Field(i)
				if !f.IsExported() {
					unexported = true
					continue // ignore unexported field
				}
				fc, err := codecFor(codecs, f.Type)
				if err != nil {
					return nil, fmt.Errorf("field %s.%s: %v", t, f.Name, err)
				}
				c.fields = append(c.fields, field{i, fc})
			}
			if unexported && c.fields == nil {
				return nil, fmt.Errorf("struct type %v has no exported fields", t)
			}

		default:
			// chan, func, interface, unsafe.Pointer
			return nil, fmt.Errorf("unsupported type %v", t)
		}
	}
	return c, nil
}

// zeroLen returns the length of the encoding of the zero value of
// type c.t, which consists only of zero bytes.
func zeroLen(c *Codec) int {
	switch c.kind {
	case reflect.Array:
		return c.t.Len() * zeroLen(c.elem)
	case reflect.Complex64, reflect.Complex128:
		return 2
	case reflect.Struct:
		if c.t.Size() == 0 {
			return 0 // (recursively) empty type
		}
		n := len(c.fields)
		if n == 1 {
			return zeroLen(c.fields[0].codec) // singleton
		}
		return bitmapLen(n) // bitmap only; no fields
	default:
		return 1
	}
}

// isZero reports whether data is the encoding of the zero value of c.t.
func (c *Codec) isZero(data []byte) bool {
	if len(data) != c.zeroLen {
		return false
	}
	for _, b := range data {
		if b != 0 {
			return false
		}
	}
	return true
}

// bitmapLen returns the number of bytes in the bitmap of the non-zero
// fields of a struct with n exported fields.
func bitmapLen(n int) int { return (n + 7) / 8 }

// hasCustomEncoding returns the first custom encoding interface (see
// customEncodingInterfaces) implemented by non-interface type t or *t,
// or nil if none is.
func hasCustomEncoding(t reflect.Type) reflect.Type {
	ptr := reflect.PointerTo(t)
	for _, iface := range customEncodingInterfaces {
		if t.Implements(iface) || ptr.Implements(iface) {
			return iface
		}
	}
	return nil
}

// customEncodingInterfaces are the custom encoding
// interfaces the encoding/gob codec tests for.
var customEncodingInterfaces = [...]reflect.Type{
	// We write out the interface types to avoid dependencies.
	reflect.TypeFor[interface{ GobEncode() ([]byte, error) }](),
	reflect.TypeFor[interface{ GobDecode([]byte) error }](),
	reflect.TypeFor[interface{ MarshalBinary() ([]byte, error) }](),
	reflect.TypeFor[interface{ UnmarshalBinary([]byte) error }](),
	reflect.TypeFor[interface{ MarshalText() ([]byte, error) }](),
	reflect.TypeFor[interface{ UnmarshalText([]byte) error }](),
}

// checkMapKey reports an error if map key type t has values whose
// encodings do not uniquely identify them, so that sorting map entries
// by key encoding would not be deterministic:
//
//   - floating-point numbers, as NaN != NaN, and +0 == -0;
//   - pointers, whose identity is not encoded; and
//   - structs with unexported fields, which are not encoded.
//
// (Other unsupported types are rejected by [codecFor].)
func checkMapKey(t reflect.Type) error {
	switch t.Kind() {
	case reflect.Float32, reflect.Float64, reflect.Complex64, reflect.Complex128:
		return fmt.Errorf("contains floating-point type %v", t)
	case reflect.Pointer:
		return fmt.Errorf("contains pointer type %v", t)
	case reflect.Array:
		return checkMapKey(t.Elem())
	case reflect.Struct:
		for f := range t.Fields() {
			if !f.IsExported() {
				return fmt.Errorf("struct type %v has unexported field %s", t, f.Name)
			}
			if err := checkMapKey(f.Type); err != nil {
				return err
			}
		}
	}
	return nil
}

const maxDepth = 32 // max recursion depth before [Codec.Append] panics

// Encode returns the encoding of value.
// It is equivalent to giving [Codec.Append] an empty slice.
func (c *Codec) Encode(value any) []byte {
	return c.Append(nil, value)
}

// Append appends to out the encoding of value,
// whose type must be that of the Codec.
//
// It panics if the value is too deeply nested or cyclic.
func (c *Codec) Append(out []byte, value any) []byte {
	v := reflect.ValueOf(value)
	if v.Type() != c.t {
		panic(fmt.Sprintf("got %v, want %v", v.Type(), c.t))
	}
	return c.append(out, v, 0)
}

// append appends the encoding of value v, whose type must be c.t.
// depth is the number of enclosing pointers, slices, and maps.
func (c *Codec) append(out []byte, v reflect.Value, depth int) []byte {
	if c.zeroLen == 0 {
		// All values of this type encode as nothing.
		// (Return early to avoid iterating over, say, a [1<<40]struct{}.)
		return out
	}

	switch c.kind {
	case reflect.Pointer, reflect.Slice, reflect.Map:
		if depth++; depth > maxDepth {
			panic(fmt.Sprintf("value of type %v is nested too deeply (cyclic?)", c.t))
		}
	}

	switch c.kind {
	case reflect.Bool:
		return append(out, byte(btoi(v.Bool())))

	case reflect.Int8:
		return append(out, byte(v.Int()))

	case reflect.Uint8:
		return append(out, byte(v.Uint()))

	case reflect.Int, reflect.Int16, reflect.Int32, reflect.Int64:
		return binary.AppendVarint(out, v.Int())

	case reflect.Uint, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Uintptr:
		return binary.AppendUvarint(out, v.Uint())

	case reflect.Float32, reflect.Float64:
		return appendFloat(out, v.Float())

	case reflect.Complex64, reflect.Complex128:
		z := v.Complex()
		return appendFloat(appendFloat(out, real(z)), imag(z))

	case reflect.String:
		s := v.String()
		out = binary.AppendUvarint(out, uint64(len(s)))
		return append(out, s...)

	case reflect.Array:
		for i := range v.Len() {
			out = c.elem.append(out, v.Index(i), depth)
		}
		return out

	case reflect.Slice:
		// (We don't preserve nilness.)
		n := v.Len()
		out = binary.AppendUvarint(out, uint64(n))
		if c.elem.kind == reflect.Uint8 { // []byte fast path
			out = append(out, v.Bytes()...)

		} else if c.elem.zeroLen > 0 { // skip (potentially large) slices of nothings
			for i := range n {
				out = c.elem.append(out, v.Index(i), depth)
			}
		}
		return out

	case reflect.Pointer:
		if v.IsNil() {
			return append(out, 0)
		}
		return c.elem.append(append(out, 1), v.Elem(), depth)

	case reflect.Map:
		// Encode the keys, then emit the entries in order of key encoding.
		// We don't preserve nilness.
		//
		// TODO(adonovan): opt: for the common case of string keys,
		// sort the strings directly, avoiding the key buffer.
		n := v.Len()
		out = binary.AppendUvarint(out, uint64(n))
		if n == 0 {
			return out
		}
		type entry struct {
			start, end int // extent of key encoding in keys
			value      reflect.Value
		}
		var (
			keys    []byte
			entries = make([]entry, 0, n)
		)
		for iter := v.MapRange(); iter.Next(); {
			start := len(keys)
			keys = c.key.append(keys, iter.Key(), depth)
			// (It's tempting to compute keys[start:] once here,
			// but it would pin the old arrays released by append.)
			entries = append(entries, entry{start, len(keys), iter.Value()})
		}
		if len(entries) != n {
			// Better to be defensive than emit a malformed record.
			panic("concurrent map modification")
		}
		slices.SortFunc(entries, func(x, y entry) int {
			return bytes.Compare(keys[x.start:x.end], keys[y.start:y.end])
		})
		for _, e := range entries {
			out = append(out, keys[e.start:e.end]...)
			out = c.elem.append(out, e.value, depth)
		}
		return out

	case reflect.Struct:
		// Inv: len(c.fields) > 0, thanks to check at top.

		// singleton optimization
		if len(c.fields) == 1 {
			f := c.fields[0]
			return f.codec.append(out, v.Field(f.index), depth)
		}

		// Emit a bitmap of fields whose encoding is not
		// the zero encoding, followed by those encodings.
		// (Comparing encodings, not values, makes the encoding
		// canonical: e.g. an empty slice is omitted, like a nil one.)
		bitmap := len(out)
		for range bitmapLen(len(c.fields)) {
			out = append(out, 0)
		}
		for i, f := range c.fields {
			start := len(out)
			out = f.codec.append(out, v.Field(f.index), depth)
			if f.codec.isZero(out[start:]) {
				out = out[:start] // rewind zero encoding
				continue
			}
			out[bitmap+i/8] |= 1 << (i % 8) // mark
		}
		return out

	default:
		panic(c.t) // unreachable
	}
}

// appendFloat appends the encoding of a float, which, as in gob, is
// the uvarint encoding of its byte-reversed bits, so that common
// values with few significant bits (e.g. 1.0, 17.5) are short.
func appendFloat(out []byte, f float64) []byte {
	return binary.AppendUvarint(out, bits.ReverseBytes64(math.Float64bits(f)))
}

// Decode decodes data, which must be a valid encoding of the codec's
// type (T), and stores it in the variable of type T pointed to by the
// *T value in ptr.
func (c *Codec) Decode(data []byte, ptr any) {
	addr := reflect.ValueOf(ptr).Elem()
	if addr.Type() != c.t {
		panic(fmt.Sprintf("got %v, want %v", addr.Type(), c.t))
	}
	c.decode(&reader{data}, addr)
}

// decode reads a value from in and stores it in addr, which must be a
// settable zero value of type c.t.
func (c *Codec) decode(in *reader, addr reflect.Value) {
	if c.zeroLen == 0 {
		return // all values of this type encode as nothing (see append)
	}

	switch c.kind {
	case reflect.Bool:
		addr.SetBool(in.byte() != 0)

	case reflect.Int8:
		addr.SetInt(int64(int8(in.byte())))

	case reflect.Uint8:
		addr.SetUint(uint64(in.byte()))

	case reflect.Int, reflect.Int16, reflect.Int32, reflect.Int64:
		addr.SetInt(in.varint())

	case reflect.Uint, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Uintptr:
		addr.SetUint(in.uvarint())

	case reflect.Float32, reflect.Float64:
		addr.SetFloat(in.float())

	case reflect.Complex64, reflect.Complex128:
		re := in.float()
		im := in.float()
		addr.SetComplex(complex(re, im))

	case reflect.String:
		n := int(in.uvarint())
		addr.SetString(string(in.bytes(n)))

	case reflect.Array:
		for i := range addr.Len() {
			c.elem.decode(in, addr.Index(i))
		}

	case reflect.Slice:
		n := int(in.uvarint())
		if n == 0 {
			// all zero-length slices decode as nil
		} else if c.elem.kind == reflect.Uint8 {
			addr.SetBytes(bytes.Clone(in.bytes(n))) // []byte fast path
		} else {
			s := reflect.MakeSlice(c.t, n, n)
			if c.elem.zeroLen > 0 {
				for i := range n {
					c.elem.decode(in, s.Index(i))
				}
			}
			addr.Set(s)
		}

	case reflect.Pointer:
		if in.byte() != 0 {
			ptr := reflect.New(c.elem.t)
			c.elem.decode(in, ptr.Elem())
			addr.Set(ptr)
		}

	case reflect.Map:
		n := int(in.uvarint())
		if n == 0 {
			return // all zero-length maps decode as nil
		}
		m := reflect.MakeMapWithSize(c.t, n)
		k := reflect.New(c.key.t).Elem()
		v := reflect.New(c.elem.t).Elem()
		for range n {
			k.SetZero()
			v.SetZero()
			c.key.decode(in, k)
			c.elem.decode(in, v)
			m.SetMapIndex(k, v)
		}
		addr.Set(m)

	case reflect.Struct:
		n := len(c.fields) // Inv: n > 0
		if n == 1 {
			// singleton optimization
			f := c.fields[0]
			f.codec.decode(in, addr.Field(f.index))
		} else {
			bitmap := in.bytes(bitmapLen(n))
			for i, f := range c.fields {
				if bitmap[i/8]&(1<<(i%8)) != 0 {
					f.codec.decode(in, addr.Field(f.index))
				}
			}
		}

	default:
		panic(c.t)
	}
}

// A reader reads from an encoding.
type reader struct{ data []byte }

func (r *reader) byte() byte {
	b := r.data[0]
	r.data = r.data[1:]
	return b
}

func (r *reader) uvarint() uint64 {
	x, n := binary.Uvarint(r.data)
	r.data = r.data[n:]
	return x
}

func (r *reader) varint() int64 {
	x, n := binary.Varint(r.data)
	r.data = r.data[n:]
	return x
}

func (r *reader) float() float64 {
	return math.Float64frombits(bits.ReverseBytes64(r.uvarint()))
}

func (r *reader) bytes(n int) []byte {
	b := r.data[:n]
	r.data = r.data[n:]
	return b
}

func btoi(b bool) int {
	if b {
		return 1
	} else {
		return 0
	}
}
