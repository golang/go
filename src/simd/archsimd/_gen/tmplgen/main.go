// Copyright 2025 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

// this generates type-instantiated boilerplate code for
// slice operations and tests

import (
	"flag"
	"fmt"
	"io"
	"os"
	"simd/archsimd/_gen/gentools"
	"simd/archsimd/_gen/sgutil"
	"simd/archsimd/_gen/specdoc"
	"simd/archsimd/_gen/specgen"
	"strings"
	"text/template"
)

type resultTypeFunc func(t string, w, c int) (ot string, ow int, oc int)

// shapes describes a combination of vector widths and various element types
type shapes struct {
	vecs   []int // Vector bit width for this shape.
	ints   []int // Int element bit width(s) for this shape
	uints  []int // Unsigned int element bit width(s) for this shape
	floats []int // Float element bit width(s) for this shape
	output resultTypeFunc
}

// shapeAndTemplate is a template and the set of shapes on which it will be expanded
type shapeAndTemplate struct {
	s *shapes
	t *template.Template
}

func Map[T, U any](f func(T) U, in []T) []U {
	x := make([]U, len(in))
	for i, v := range in {
		x[i] = f(v)
	}
	return x
}

// shapeFilter specifies how helper templates are filtered based on their size.
// It applies to both input and output vector shapes.
type shapeFilter int

const (
	filterAll       shapeFilter = iota
	filterSmallOnly             // both input and output vectors are <= 128 bits
	filterLarge                 // either input or output vector is > 128 bits
)

// target returns sat with output element type outType and element width
// width, and the same total vector width as the input.
func (sat shapeAndTemplate) target(outType string, width int) shapeAndTemplate {
	newSat := sat
	newShape := *sat.s
	newShape.output = func(t string, w, c int) (ot string, ow int, oc int) {
		return outType, width, w * c / width
	}
	newSat.s = &newShape
	return newSat
}

// arm64Target is like target but caps output at 128 bits (ARM64 NEON has no wider vectors).
func (sat shapeAndTemplate) arm64Target(outType string, width int) shapeAndTemplate {
	newSat := sat
	newShape := *sat.s
	newShape.output = func(t string, w, c int) (ot string, ow int, oc int) {
		oc = c
		if width*c > 128 {
			oc = 128 / width
		} else if width*c < 128 {
			oc = 128 / width
		}
		return outType, width, oc
	}
	newSat.s = &newShape
	return newSat
}

func (sat shapeAndTemplate) targetFixed(outType string, width, count int) shapeAndTemplate {
	newSat := sat
	newShape := *sat.s
	newShape.output = func(t string, w, c int) (ot string, ow int, oc int) {
		return outType, width, count
	}
	newSat.s = &newShape
	return newSat
}

func (s *shapes) forAllShapes(f func(seq int, t, upperT string, w, c int, out io.Writer), out io.Writer) {
	vecs := s.vecs
	ints := s.ints
	uints := s.uints
	floats := s.floats
	seq := 0
	for _, v := range vecs {
		for _, w := range ints {
			c := v / w
			f(seq, "int", "Int", w, c, out)
			seq++
		}
		for _, w := range uints {
			c := v / w
			f(seq, "uint", "Uint", w, c, out)
			seq++
		}
		for _, w := range floats {
			c := v / w
			f(seq, "float", "Float", w, c, out)
			seq++
		}
	}
}

var allShapes = &shapes{
	vecs:   []int{128, 256, 512},
	ints:   []int{8, 16, 32, 64},
	uints:  []int{8, 16, 32, 64},
	floats: []int{32, 64},
}

var intShapes = &shapes{
	vecs: []int{128, 256, 512},
	ints: []int{8, 16, 32, 64},
}

var uintShapes = &shapes{
	vecs:  []int{128, 256, 512},
	uints: []int{8, 16, 32, 64},
}

var floatShapes = &shapes{
	vecs:   []int{128, 256, 512},
	floats: []int{32, 64},
}

var integerShapes = &shapes{
	vecs:  []int{128, 256, 512},
	ints:  []int{8, 16, 32, 64},
	uints: []int{8, 16, 32, 64},
}

var avx512Shapes = &shapes{
	vecs:   []int{512},
	ints:   []int{8, 16, 32, 64},
	uints:  []int{8, 16, 32, 64},
	floats: []int{32, 64},
}

var avx2Shapes = &shapes{
	vecs:   []int{128, 256},
	ints:   []int{8, 16, 32, 64},
	uints:  []int{8, 16, 32, 64},
	floats: []int{32, 64},
}

var avx2IntegerShapes = &shapes{
	vecs:  []int{128, 256},
	ints:  []int{8, 16, 32, 64},
	uints: []int{8, 16, 32, 64},
}

var avx2MaskedLoadShapes = &shapes{
	vecs:   []int{128, 256},
	ints:   []int{32, 64},
	uints:  []int{32, 64},
	floats: []int{32, 64},
}

// arm64Shapes defines the SIMD shapes for ARM64 NEON (128-bit only)
var arm64Shapes = &shapes{
	vecs:   []int{128},
	ints:   []int{8, 16, 32, 64},
	uints:  []int{8, 16, 32, 64},
	floats: []int{32, 64},
}

// arm64IntegerShapes defines ARM64 NEON integer shapes (128-bit only, no float)
var arm64IntegerShapes = &shapes{
	vecs:  []int{128},
	ints:  []int{8, 16, 32, 64},
	uints: []int{8, 16, 32, 64},
}

// wasmShapes defines the SIMD shapes for wasm SIMD128 (128-bit only)
var wasmShapes = &shapes{
	vecs:   []int{128},
	ints:   []int{8, 16, 32, 64},
	uints:  []int{8, 16, 32, 64},
	floats: []int{32, 64},
}

var arm64IntShapes = &shapes{
	vecs: []int{128},
	ints: []int{8, 16, 32, 64},
}

// arm64ReduceIntegerShapes defines ARM64 NEON integer shapes that support horizontal reduce (no 64-bit).
var arm64ReduceIntegerShapes = &shapes{
	vecs:  []int{128},
	ints:  []int{8, 16, 32},
	uints: []int{8, 16, 32},
}

// arm64ReduceMinMaxShapes covers types with VSMAXV/VUMAXV/VFMAXV reduce (no 64-bit types).
var arm64ReduceMinMaxShapes = &shapes{
	vecs:   []int{128},
	ints:   []int{8, 16, 32},
	uints:  []int{8, 16, 32},
	floats: []int{32},
}

// arm64ReduceSum64Shapes supports 64-bit ReduceSum via ConcatAddPairs.
var arm64ReduceSum64Shapes = &shapes{
	vecs:   []int{128},
	ints:   []int{64},
	uints:  []int{64},
	floats: []int{64},
}

// arm64ReduceMinMax64Shapes supports 64-bit ReduceMax/Min (only FMAXP/FMINP support 2D).
var arm64ReduceMinMax64Shapes = &shapes{
	vecs:   []int{128},
	floats: []int{64},
}

// arm64UintToIntShapes maps unsigned shapes to signed output type for mixed-type shift helpers.
// The output function maps uint→int so templates can use OVType/OEtype for the second operand type.
var arm64UintToIntShapes = &shapes{
	vecs:  []int{128},
	uints: []int{8, 16, 32, 64},
	output: func(t string, w, c int) (string, int, int) {
		return "int", w, c // uint → int, same width and count
	},
}

var avx2SmallLoadPunShapes = &shapes{
	// ints are done by hand, these are type-punned to int.
	// 128-bit puns are now cross-platform and in a hand-written file.
	vecs:  []int{256},
	uints: []int{8, 16},
}

var unaryFlaky = &shapes{ // for tests that support flaky equality
	vecs:   []int{128, 256, 512},
	floats: []int{32, 64},
}

var ternaryFlaky = &shapes{ // for tests that support flaky equality
	vecs:   []int{128, 256, 512},
	floats: []int{32, 64},
}

var avx2SignedComparisons = &shapes{
	vecs: []int{128, 256},
	ints: []int{8, 16, 32, 64},
}

var avx2UnsignedComparisons = &shapes{
	vecs:  []int{128, 256},
	uints: []int{8, 16, 32, 64},
}

// The shift-all shapes are for rotate emulation
var amdUintShiftAllShapes = &shapes{
	vecs:  []int{128, 256, 512},
	uints: []int{16, 32, 64}, // has 32 and 64 rotate on AVX512 that is too hard to use, and no 8-bit shiftall
}

var neonUintShiftAllShapes = &shapes{
	vecs:  []int{128},
	uints: []int{8, 16, 32, 64},
}

type templateData struct {
	VType  string // the type of the vector, e.g. Float32x4
	AOrAn  string // for documentation, the article "a" or "an"
	EWidth int    // the bit width of the element type, e.g. 32
	Vwidth int    // the width of the vector type, e.g. 128
	Count  int    // the number of elements, e.g. 4
	WxC    string // the width-by-type string, e.g., "32x4"
	BxC    string // as if bytes, in the proper count, e.g., "8x16" (W==8)
	Base   string // the title-case Base Type of the vector, e.g., "Float"
	Etype  string // the element type, e.g. "float32"
	OxFF   string // a mask for the lowest 'count' bits

	OVType string // type of output vector
	OEtype string // output element type
	OEType string // output element type, title-case
	OCount int    // output element count
}

func (t templateData) As128BitVec() string {
	return fmt.Sprintf("%s%dx%d", t.Base, t.EWidth, 128/t.EWidth)
}

func oneTemplate(t *template.Template, baseType string, width, count int, out io.Writer, rtf resultTypeFunc, filter shapeFilter) {
	b := width * count
	if b < 128 || b > 512 {
		return
	}

	ot, ow, oc := baseType, width, count
	if rtf != nil {
		ot, ow, oc = rtf(ot, ow, oc)
		if ow*oc > 512 || ow*oc < 128 || ow < 8 || ow > 64 {
			return
		}
		// TODO someday we will support conversions to 16-bit floats
		if ot == "float" && ow < 32 {
			return
		}
		if ot == baseType && ow == width && oc == count && strings.Contains(t.Name(), "convert_helpers") {
			return
		}
	}

	ob := ow * oc
	isSmall := (b <= 128) && (ob <= 128)
	switch filter {
	case filterSmallOnly:
		if !isSmall {
			return
		}
	case filterLarge:
		if isSmall {
			return
		}
	}

	ovType := fmt.Sprintf("%s%dx%d", strings.ToUpper(ot[:1])+ot[1:], ow, oc)
	oeType := fmt.Sprintf("%s%d", ot, ow)
	oEType := fmt.Sprintf("%s%d", strings.ToUpper(ot[:1])+ot[1:], ow)

	wxc := fmt.Sprintf("%dx%d", width, count)
	BaseType := strings.ToUpper(baseType[:1]) + baseType[1:]
	vType := fmt.Sprintf("%s%s", BaseType, wxc)
	eType := fmt.Sprintf("%s%d", baseType, width)

	bxc := fmt.Sprintf("%dx%d", 8, count*(width/8))
	aOrAn := "a"
	if strings.Contains("aeiou", baseType[:1]) {
		aOrAn = "an"
	}
	oxFF := fmt.Sprintf("0x%x", uint64((1<<count)-1))
	err := t.Execute(out, templateData{
		VType:  vType,
		AOrAn:  aOrAn,
		EWidth: width,
		Vwidth: b,
		Count:  count,
		WxC:    wxc,
		BxC:    bxc,
		Base:   BaseType,
		Etype:  eType,
		OxFF:   oxFF,
		OVType: ovType,
		OEtype: oeType,
		OCount: oc,
		OEType: oEType,
	})
	if err != nil {
		panic(fmt.Errorf("template execute failed, %v", err))
	}
}

// forTemplates expands the template sat.t for each shape
// in sat.s, writing to out.
func (sat shapeAndTemplate) forTemplates(out io.Writer, filter shapeFilter) {
	t, s := sat.t, sat.s
	vecs := s.vecs
	ints := s.ints
	uints := s.uints
	floats := s.floats
	for _, v := range vecs {
		for _, w := range ints {
			c := v / w
			oneTemplate(t, "int", w, c, out, sat.s.output, filter)
		}
		for _, w := range uints {
			c := v / w
			oneTemplate(t, "uint", w, c, out, sat.s.output, filter)
		}
		for _, w := range floats {
			c := v / w
			oneTemplate(t, "float", w, c, out, sat.s.output, filter)
		}
	}
}

func prologue(s, ba string, out io.Writer) {
	fmt.Fprintf(out,
		`// Code generated by '%s'; DO NOT EDIT.

//go:build goexperiment.simdstable

package archsimd

`, s)
}

// wasmPrologue constrains files shared by the two WebAssembly architectures.
func wasmPrologue(s, ba string, out io.Writer) {
	fmt.Fprintf(out, `// Code generated by '%s'; DO NOT EDIT.

//go:build goexperiment.simdstable && %s

package archsimd

`, s, ba)
}

// svePrologue is like prologue, but for files of SVE operations, which have no
// GOARCH file name suffix.
func svePrologue(s string, out io.Writer) {
	fmt.Fprintf(out,
		`// Code generated by '%s'; DO NOT EDIT.

//go:build goexperiment.simd && arm64

package archsimd

`, s)
}

// simdfmtPrologue is like prologue, but also imports simd/internal/simdfmt,
// for files that contain String methods.
func simdfmtPrologue(s, ba string, out io.Writer) {
	fmt.Fprintf(out,
		`// Code generated by '%s'; DO NOT EDIT.

//go:build goexperiment.simdstable

package archsimd

import "simd/internal/simdfmt"

`, s)
}

func ssaPrologue(s string, out io.Writer) {
	fmt.Fprintf(out,
		`// Code generated by '%s'; DO NOT EDIT.

package ssacompile

import (
	"cmd/compile/internal/ssa/ssaop"
	"cmd/compile/internal/ssa"
)

`, s)
}

func unsafePrologue(s, ba string, out io.Writer) {
	fmt.Fprintf(out,
		`// Code generated by '%s'; DO NOT EDIT.

//go:build goexperiment.simdstable

package archsimd

import "unsafe"

`, s)
}

func testPrologue(t, s, ba string, out io.Writer) {
	fmt.Fprintf(out,
		`// Code generated by '%s'; DO NOT EDIT.

//go:build goexperiment.simdstable && %s

// This file contains functions testing %s.
// Each function in this file is specialized for a
// particular simd type <BaseType><Width>x<Count>.

package simd_test

import (
	"simd/archsimd"
	"testing"
)

`, s, ba, t)
}

// equalTestPrologue is the prologue of the generated tests of == and !=.
func equalTestPrologue(s, ba string, out io.Writer) {
	fmt.Fprintf(out,
		`// Code generated by '%s'; DO NOT EDIT.

//go:build goexperiment.simdstable && %s

// This file contains tests of == and != on simd vectors and masks.

package simd_test

import (
	"simd/archsimd"
	"simd/internal/test_helpers"
	"testing"
)

`, s, ba)
}

// equalTestTemplate tests == and != on each vector type and, once per element
// size, on its mask type. The comparisons are written for the concrete types so
// that they test the compiler's direct lowering of ==.
var equalTestTemplate = templateOf("equal_tests", `
func TestEqual{{.VType}}(t *testing.T) {
{{- if gt .Vwidth 128}}
	if !archsimd.X86.{{.CPUfeature}}() {
		t.Skip("Test requires X86.{{.CPUfeature}}, not available on this hardware")
	}
{{- end}}
	test_helpers.CheckVectorEqual(t, archsimd.Load{{.VType}},
		func(x, y archsimd.{{.VType}}) bool { return x == y },
		func(x, y archsimd.{{.VType}}) bool { return x != y },
		{{.Etype}}s)
}
{{if eq .Base "Int"}}
func TestEqualMask{{.WxC}}(t *testing.T) {
{{- if gt .Vwidth 128}}
	if !archsimd.X86.{{.CPUfeature}}() {
		t.Skip("Test requires X86.{{.CPUfeature}}, not available on this hardware")
	}
{{- end}}
	test_helpers.CheckMaskEqual(t, archsimd.Load{{.VType}},
		func(x, y archsimd.Mask{{.WxC}}) bool { return x == y },
		func(x, y archsimd.Mask{{.WxC}}) bool { return x != y })
}
{{end}}
`)

// simdEqualTestPrologue is the prologue of the generated tests of == and != on
// the types of package simd.
func simdEqualTestPrologue(s string, out io.Writer) {
	fmt.Fprintf(out,
		`// Code generated by '%s'; DO NOT EDIT.

//go:build goexperiment.simdstable

// This file contains tests of == and != on simd vectors and masks.

package simd_test

import (
	"simd"
	"simd/internal/test_helpers"
	"testing"
)

`, s)
}

// simdEqualTestTemplate is like equalTestTemplate, for the types of package
// simd.
var simdEqualTestTemplate = template.Must(template.New("simd equal tests").Parse(`
func TestEqual{{.VType}}(t *testing.T) {
	test_helpers.CheckVectorEqual(t, simd.Load{{.VType}},
		func(x, y simd.{{.VType}}) bool { return x == y },
		func(x, y simd.{{.VType}}) bool { return x != y },
		test_helpers.{{.VType}}())
}
{{if eq .Base "Int"}}
func TestEqualMask{{.EWidth}}s(t *testing.T) {
	test_helpers.CheckMaskEqual(t, simd.Load{{.VType}},
		func(x, y simd.Mask{{.EWidth}}s) bool { return x == y },
		func(x, y simd.Mask{{.EWidth}}s) bool { return x != y })
}
{{end}}
`))

func curryTestPrologue(t string) func(s, ba string, out io.Writer) {
	return func(s, ba string, out io.Writer) {
		testPrologue(t, s, ba, out)
	}
}

func templateOf(name, temp string) shapeAndTemplate {
	return shapeAndTemplate{s: allShapes,
		t: template.Must(template.New(name).Parse(temp))}
}

func shapedTemplateOf(s *shapes, name, temp string) shapeAndTemplate {
	return shapeAndTemplate{s: s,
		t: template.Must(template.New(name).Parse(temp))}
}

const sliceTemplateText = `
// Load{{.VType}} loads {{.AOrAn}} {{.VType}} from a slice of elements.
// If s does not have at least {{.Count}} elements, it panics.
func Load{{.VType}}(s []{{.Etype}}) {{.VType}} {
	return Load{{.VType}}Array((*[{{.Count}}]{{.Etype}})(s))
}

// Store stores the elements of x into a slice.
// If s does not have at least {{.Count}} elements, it panics.
func (x {{.VType}}) Store(s []{{.Etype}}) {
	x.StoreArray((*[{{.Count}}]{{.Etype}})(s))
}
`

var sliceTemplate = templateOf("slice", sliceTemplateText)
var sliceTemplateArm64 = shapedTemplateOf(arm64Shapes, "arm64_slice", sliceTemplateText)

const unaryTestTemplate = `
// test{{.VType}}Unary tests the simd unary method f against the expected behavior generated by want
func test{{.VType}}Unary(t *testing.T, f func(_ archsimd.{{.VType}}) archsimd.{{.VType}}, want func(_ []{{.Etype}}) []{{.Etype}}) {
	n := {{.Count}}
	t.Helper()
	forSlice(t, {{.Etype}}s, n, func(x []{{.Etype}}) bool {
	 	t.Helper()
		a := archsimd.Load{{.VType}}(x)
		g := make([]{{.Etype}}, n)
		f(a).Store(g)
		w := want(x)
		return checkSlicesLogInput(t, g, w, 0.0, func() {t.Helper(); t.Logf("x=%v", x)})
	})
}
`

var unaryTemplate = templateOf("unary_helpers", unaryTestTemplate)
var unaryTemplateArm64 = shapedTemplateOf(arm64Shapes, "arm64_unary_helpers", unaryTestTemplate)

var unaryFlakyTemplate = shapedTemplateOf(unaryFlaky, "unary_flaky_helpers", `
// test{{.VType}}UnaryFlaky tests the simd unary method f against the expected behavior generated by want,
// but using a flakiness parameter because we haven't exactly figured out how simd floating point works
func test{{.VType}}UnaryFlaky(t *testing.T, f func(x archsimd.{{.VType}}) archsimd.{{.VType}}, want func(x []{{.Etype}}) []{{.Etype}}, flakiness float64) {
	n := {{.Count}}
	t.Helper()
	forSlice(t, {{.Etype}}s, n, func(x []{{.Etype}}) bool {
	 	t.Helper()
		a := archsimd.Load{{.VType}}(x)
		g := make([]{{.Etype}}, n)
		f(a).Store(g)
		w := want(x)
		return checkSlicesLogInput(t, g, w, flakiness, func() {t.Helper(); t.Logf("x=%v", x)})
	})
}
`)

var convertTemplate = templateOf("convert_helpers", `
// test{{.VType}}ConvertTo{{.OEType}} tests the simd conversion method f against the expected behavior generated by want.
// The conversion keeps the vector width the same, so if the element size changes, so does the element count.
// The expected result is the low elements of want(x), padded with zeros: a narrowing conversion converts all of x,
// and a widening conversion converts only the low elements of x.
func test{{.VType}}ConvertTo{{.OEType}}(t *testing.T, f func(x archsimd.{{.VType}}) archsimd.{{.OVType}}, want func(x []{{.Etype}}) []{{.OEtype}}) {
	n := {{.Count}}
	t.Helper()
	forSlice(t, {{.Etype}}s, n, func(x []{{.Etype}}) bool {
	 	t.Helper()
		a := archsimd.Load{{.VType}}(x)
		g := make([]{{.OEtype}}, {{.OCount}})
		f(a).Store(g)
		w := make([]{{.OEtype}}, {{.OCount}})
		copy(w, want(x))
		return checkSlicesLogInput(t, g, w, 0.0, func() {t.Helper(); t.Logf("x=%v", x)})
	})
}
`)

var (
	// templates and shapes for conversion.
	// TODO: this includes shapes where in and out have the same element type,
	// which are not needed.
	unaryToInt8    = convertTemplate.target("int", 8)
	unaryToUint8   = convertTemplate.target("uint", 8)
	unaryToInt16   = convertTemplate.target("int", 16)
	unaryToUint16  = convertTemplate.target("uint", 16)
	unaryToInt32   = convertTemplate.target("int", 32)
	unaryToUint32  = convertTemplate.target("uint", 32)
	unaryToInt64   = convertTemplate.target("int", 64)
	unaryToUint64  = convertTemplate.target("uint", 64)
	unaryToFloat32 = convertTemplate.target("float", 32)
	unaryToFloat64 = convertTemplate.target("float", 64)
)

var convertLoTemplate = shapedTemplateOf(allShapes, "convert_lo_helpers", `
// test{{.VType}}ConvertLoTo{{.OVType}} tests the simd conversion method f against the expected behavior generated by want.
// This converts only the low {{.OCount}} elements.
func test{{.VType}}ConvertLoTo{{.OVType}}(t *testing.T, f func(x archsimd.{{.VType}}) archsimd.{{.OVType}}, want func(x []{{.Etype}}) []{{.OEtype}}) {
	n := {{.Count}}
	t.Helper()
	forSlice(t, {{.Etype}}s, n, func(x []{{.Etype}}) bool {
	 	t.Helper()
		a := archsimd.Load{{.VType}}(x)
		g := make([]{{.OEtype}}, {{.OCount}})
		f(a).Store(g)
		w := want(x)
		return checkSlicesLogInput(t, g, w, 0.0, func() {t.Helper(); t.Logf("x=%v", x)})
	})
}
`)

var (
	// templates and shapes for conversion of low elements.
	// The output is fixed to 128, 256, or 512 bits.
	// TODO: this includes shapes where in and out have the same element
	// type or length, which are not needed.
	unaryToInt64x2   = convertLoTemplate.targetFixed("int", 64, 2)
	unaryToInt64x4   = convertLoTemplate.targetFixed("int", 64, 4)
	unaryToUint64x2  = convertLoTemplate.targetFixed("uint", 64, 2)
	unaryToUint64x4  = convertLoTemplate.targetFixed("uint", 64, 4)
	unaryToInt64x8   = convertLoTemplate.targetFixed("int", 64, 8)
	unaryToUint64x8  = convertLoTemplate.targetFixed("uint", 64, 8)
	unaryToInt32x4   = convertLoTemplate.targetFixed("int", 32, 4)
	unaryToInt32x8   = convertLoTemplate.targetFixed("int", 32, 8)
	unaryToUint32x4  = convertLoTemplate.targetFixed("uint", 32, 4)
	unaryToUint32x8  = convertLoTemplate.targetFixed("uint", 32, 8)
	unaryToInt16x8   = convertLoTemplate.targetFixed("int", 16, 8)
	unaryToUint16x8  = convertLoTemplate.targetFixed("uint", 16, 8)
	unaryToFloat64x2 = convertLoTemplate.targetFixed("float", 64, 2)
	unaryToFloat64x4 = convertLoTemplate.targetFixed("float", 64, 4)
)

const binaryTestTemplate = `
// test{{.VType}}Binary tests the simd binary method f against the expected behavior generated by want
func test{{.VType}}Binary(t *testing.T, f func(_, _ archsimd.{{.VType}}) archsimd.{{.VType}}, want func(_, _ []{{.Etype}}) []{{.Etype}}) {
	n := {{.Count}}
	t.Helper()
	forSlicePair(t, {{.Etype}}s, n, func(x, y []{{.Etype}}) bool {
	 	t.Helper()
		a := archsimd.Load{{.VType}}(x)
		b := archsimd.Load{{.VType}}(y)
		g := make([]{{.Etype}}, n)
		f(a, b).Store(g)
		w := want(x, y)
		return checkSlicesLogInput(t, g, w, 0.0, func() {t.Helper(); t.Logf("x=%v", x); t.Logf("y=%v", y); })
	})
}
`

var binaryTemplate = templateOf("binary_helpers", binaryTestTemplate)
var binaryTemplateArm64 = shapedTemplateOf(arm64Shapes, "arm64_binary_helpers", binaryTestTemplate)

// ARM64 shift test helper templates

var shiftAllTestTemplate = shapedTemplateOf(integerShapes, "shift_all_helpers", `
// test{{.VType}}ShiftAll tests a shift-all method (unary + scalar uint64).
func test{{.VType}}ShiftAll(t *testing.T, f func(_ archsimd.{{.VType}}, _ uint64) archsimd.{{.VType}}, want func(_ []{{.Etype}}, _ uint64) []{{.Etype}}) {
	n := {{.Count}}
	t.Helper()
	forSlice(t, {{.Etype}}s, n, func(x []{{.Etype}}) bool {
		t.Helper()
		for _, amt := range testShiftAllAmts {
			a := archsimd.Load{{.VType}}(x)
			g := make([]{{.Etype}}, n)
			f(a, amt).Store(g)
			w := want(x, amt)
			if !checkSlicesLogInput(t, g, w, 0.0, func() { t.Helper(); t.Logf("x=%v, amt=%d", x, amt) }) {
				return false
			}
		}
		return true
	})
}
`)

var shiftMixedTestTemplateArm64 = shapedTemplateOf(arm64UintToIntShapes, "arm64_shift_mixed_helpers", `
// test{{.VType}}Shift tests a shift-like method where the first operand is {{.VType}}
// and the second operand is {{.OVType}} (mixed-type shift).
func test{{.VType}}Shift(t *testing.T, f func(_ archsimd.{{.VType}}, _ archsimd.{{.OVType}}) archsimd.{{.VType}}, want func(_ []{{.Etype}}, _ []{{.OEtype}}) []{{.Etype}}) {
	n := {{.Count}}
	t.Helper()
	forSliceMixed(t, {{.Etype}}s, {{.OEtype}}s, n, func(x []{{.Etype}}, y []{{.OEtype}}) bool {
		t.Helper()
		a := archsimd.Load{{.VType}}(x)
		b := archsimd.Load{{.OVType}}(y)
		g := make([]{{.Etype}}, n)
		f(a, b).Store(g)
		w := want(x, y)
		return checkSlicesLogInput(t, g, w, 0.0, func() { t.Helper(); t.Logf("x=%v", x); t.Logf("y=%v", y) })
	})
}
`)

const ternaryTestTemplateText = `
// test{{.VType}}Ternary tests the simd ternary method f against the expected behavior generated by want
func test{{.VType}}Ternary(t *testing.T, f func(_, _, _ archsimd.{{.VType}}) archsimd.{{.VType}}, want func(_, _, _ []{{.Etype}}) []{{.Etype}}) {
	n := {{.Count}}
	t.Helper()
	forSliceTriple(t, {{.Etype}}s, n, func(x, y, z []{{.Etype}}) bool {
	 	t.Helper()
		a := archsimd.Load{{.VType}}(x)
		b := archsimd.Load{{.VType}}(y)
		c := archsimd.Load{{.VType}}(z)
		g := make([]{{.Etype}}, n)
		f(a, b, c).Store(g)
		w := want(x, y, z)
		return checkSlicesLogInput(t, g, w, 0.0, func() {t.Helper(); t.Logf("x=%v", x); t.Logf("y=%v", y); t.Logf("z=%v", z); })
	})
}
`

const ternaryFlakyTestTemplateText = `
// test{{.VType}}TernaryFlaky tests the simd ternary method f against the expected behavior generated by want,
// but using a flakiness parameter because we haven't exactly figured out how simd floating point works
func test{{.VType}}TernaryFlaky(t *testing.T, f func(x, y, z archsimd.{{.VType}}) archsimd.{{.VType}}, want func(x, y, z []{{.Etype}}) []{{.Etype}}, flakiness float64) {
	n := {{.Count}}
	t.Helper()
	forSliceTriple(t, {{.Etype}}s, n, func(x, y, z []{{.Etype}}) bool {
	 	t.Helper()
		a := archsimd.Load{{.VType}}(x)
		b := archsimd.Load{{.VType}}(y)
		c := archsimd.Load{{.VType}}(z)
		g := make([]{{.Etype}}, n)
		f(a, b, c).Store(g)
		w := want(x, y, z)
		return checkSlicesLogInput(t, g, w, flakiness, func() {t.Helper(); t.Logf("x=%v", x); t.Logf("y=%v", y); t.Logf("z=%v", z); })
	})
}
`

var ternaryTemplate = templateOf("ternary_helpers", ternaryTestTemplateText)
var ternaryFlakyTemplate = shapedTemplateOf(ternaryFlaky, "ternary_helpers", ternaryFlakyTestTemplateText)

const reduceTestTemplateText = `
func test{{.VType}}Reduce(t *testing.T, f func(_ archsimd.{{.VType}}) {{.Etype}}, want func(_ []{{.Etype}}) {{.Etype}}) {
	n := {{.Count}}
	t.Helper()
	forSlice(t, {{.Etype}}s, n, func(x []{{.Etype}}) bool {
	 	t.Helper()
		a := archsimd.Load{{.VType}}(x)
		g := f(a)
		w := want(x)
{{- if eq .Base "Float" }}
		if g != w && !(math.IsNaN(float64(g)) && math.IsNaN(float64(w))) {
{{- else}}
		if g != w {
{{- end}}
			t.Errorf("got %v, want %v, input %v", g, w, x)
			return false
		}
		return true
	})
}
`

// arm64ReduceTestShapes covers all types with Reduce test helpers.
var arm64ReduceTestShapes = &shapes{
	vecs:   []int{128},
	ints:   []int{8, 16, 32, 64},
	uints:  []int{8, 16, 32, 64},
	floats: []int{32, 64},
}

var reduceTestTemplateArm64 = shapedTemplateOf(arm64ReduceTestShapes, "reduce_arm64_helpers", reduceTestTemplateText)

func reduceTestPrologue(s, ba string, out io.Writer) {
	fmt.Fprintf(out,
		`// Code generated by '%s'; DO NOT EDIT.

//go:build goexperiment.simdstable && %s

// This file contains functions testing %s.
// Each function in this file is specialized for a
// particular simd type <BaseType><Width>x<Count>.

package simd_test

import (
	"math"
	"simd/archsimd"
	"testing"
)
`, "tmplgen", ba, "simd reduce methods")
}

var compareTemplate = templateOf("compare_helpers", `
// test{{.VType}}Compare tests the simd comparison method f against the expected behavior generated by want
func test{{.VType}}Compare(t *testing.T, f func(_, _ archsimd.{{.VType}}) archsimd.Mask{{.WxC}}, want func(_, _ []{{.Etype}}) []int64) {
	n := {{.Count}}
	t.Helper()
	forSlicePair(t, {{.Etype}}s, n, func(x, y []{{.Etype}}) bool {
	 	t.Helper()
		a := archsimd.Load{{.VType}}(x)
		b := archsimd.Load{{.VType}}(y)
		g := make([]int{{.EWidth}}, n)
		f(a, b).ToInt{{.WxC}}().Store(g)
		w := want(x, y)
		return checkSlicesLogInput(t, s64(g), w, 0.0, func() {t.Helper(); t.Logf("x=%v", x); t.Logf("y=%v", y); })
	})
}
`)

var compareUnaryTemplate = shapedTemplateOf(floatShapes, "compare_unary_helpers", `
// test{{.VType}}UnaryCompare tests the simd unary comparison method f against the expected behavior generated by want
func test{{.VType}}UnaryCompare(t *testing.T, f func(x archsimd.{{.VType}}) archsimd.Mask{{.WxC}}, want func(x []{{.Etype}}) []int64) {
	n := {{.Count}}
	t.Helper()
	forSlice(t, {{.Etype}}s, n, func(x []{{.Etype}}) bool {
	 	t.Helper()
		a := archsimd.Load{{.VType}}(x)
		g := make([]int{{.EWidth}}, n)
		f(a).ToInt{{.WxC}}().Store(g)
		w := want(x)
		return checkSlicesLogInput(t, s64(g), w, 0.0, func() {t.Helper(); t.Logf("x=%v", x)})
	})
}
`)

// TODO this has not been tested yet.
var compareMaskedTemplate = templateOf("comparemasked_helpers", `
// test{{.VType}}CompareMasked tests the simd masked comparison method f against the expected behavior generated by want
// The mask is applied to the output of want; anything not in the mask, is zeroed.
func test{{.VType}}CompareMasked(t *testing.T,
	f func(_, _ archsimd.{{.VType}}, m archsimd.Mask{{.WxC}}) archsimd.Mask{{.WxC}},
	want func(_, _ []{{.Etype}}) []int64) {
	n := {{.Count}}
	t.Helper()
	forSlicePairMasked(t, {{.Etype}}s, n, func(x, y []{{.Etype}}, m []bool) bool {
	 	t.Helper()
		a := archsimd.Load{{.VType}}(x)
		b := archsimd.Load{{.VType}}(y)
		k := archsimd.LoadInt{{.WxC}}(toVect[int{{.EWidth}}](m)).ToMask()
		g := make([]int{{.EWidth}}, n)
		f(a, b, k).ToInt{{.WxC}}().Store(g)
		w := want(x, y)
		for i := range m {
			if !m[i] {
				w[i] = 0
			}
		}
		return checkSlicesLogInput(t, s64(g), w, 0.0, func() {t.Helper(); t.Logf("x=%v", x); t.Logf("y=%v", y); t.Logf("m=%v", m); })
	})
}
`)

var avx512MaskedLoadSliceTemplate = shapedTemplateOf(avx512Shapes, "avx 512 load slice part", `
// Load{{.VType}}Part loads a {{.VType}} from the slice s, it returns the loaded vector and the
// number of elements loaded.
// If s has fewer than {{.Count}} elements, the remaining elements of the vector are filled with zeroes.
// If s has {{.Count}} or more elements, the function is equivalent to Load{{.VType}}.
func Load{{.VType}}Part(s []{{.Etype}}) ({{.VType}}, int) {
	l := len(s)
	if l >= {{.Count}} {
		return Load{{.VType}}(s), {{.Count}}
	}
	if l == 0 {
		var x {{.VType}}
		return x, 0
	}
	mask := Mask{{.WxC}}FromBits({{.OxFF}} >> ({{.Count}} - l))
	return load{{.VType}}ArrayMasked(pa{{.VType}}(s), mask), l
}

// StorePart stores the {{.Count}} elements of x into the slice s.
// It stores as many elements as will fit in s.
// If s has {{.Count}} or more elements, the method is equivalent to x.Store.
func (x {{.VType}}) StorePart(s []{{.Etype}}) int {
	l := len(s)
	if l >= {{.Count}} {
		x.Store(s)
		return {{.Count}}
	}
	if l == 0 {
		return 0
	}
	mask := Mask{{.WxC}}FromBits({{.OxFF}} >> ({{.Count}} - l))
	x.StoreArrayMasked(pa{{.VType}}(s), mask)
	return l
}
`)

var avx2MaskedLoadSliceTemplate = shapedTemplateOf(avx2MaskedLoadShapes, "avx 2 load slice part", `
// Load{{.VType}}Part loads a {{.VType}} from the slice s, it returns the loaded vector and the
// number of elements loaded.
// If s has fewer than {{.Count}} elements, the remaining elements of the vector are filled with zeroes.
// If s has {{.Count}} or more elements, the function is equivalent to Load{{.VType}}.
func Load{{.VType}}Part(s []{{.Etype}}) ({{.VType}}, int) {
	l := len(s)
	if l >= {{.Count}} {
		return Load{{.VType}}(s), {{.Count}}
	}
	if l == 0 {
		var x {{.VType}}
		return x, 0
	}
	mask := vecMask{{.EWidth}}[len(vecMask{{.EWidth}})/2-l:]
	return load{{.VType}}ArrayMasked(pa{{.VType}}(s), LoadInt{{.WxC}}(mask).asMask()), l
}

// StorePart stores the {{.Count}} elements of x into the slice s.
// It stores as many elements as will fit in s.
// If s has {{.Count}} or more elements, the method is equivalent to x.Store.
func (x {{.VType}}) StorePart(s []{{.Etype}}) int {
	l := len(s)
	if l >= {{.Count}} {
		x.Store(s)
		return {{.Count}}
	}
	if l == 0 {
		return 0
	}
	mask := vecMask{{.EWidth}}[len(vecMask{{.EWidth}})/2-l:]
	x.StoreArrayMasked(pa{{.VType}}(s), LoadInt{{.WxC}}(mask).asMask())
	return l
}
`)

var avx2SmallLoadSliceTemplate = shapedTemplateOf(avx2SmallLoadPunShapes, "avx 2 small load slice part", `
// Load{{.VType}}Part loads a {{.VType}} from the slice s, it returns the loaded vector and the
// number of elements loaded.
// If s has fewer than {{.Count}} elements, the remaining elements of the vector are filled with zeroes.
// If s has {{.Count}} or more elements, the function is equivalent to Load{{.VType}}.
func Load{{.VType}}Part(s []{{.Etype}}) ({{.VType}}, int) {
	if len(s) == 0 {
		var zero {{.VType}}
		return zero, 0
	}
	t := unsafe.Slice((*int{{.EWidth}})(unsafe.Pointer(&s[0])), len(s))
	v, l := LoadInt{{.WxC}}Part(t)
	return v.ToBits(), l
}

// StorePart stores the {{.Count}} elements of x into the slice s.
// It stores as many elements as will fit in s.
// If s has {{.Count}} or more elements, the method is equivalent to x.Store.
func (x {{.VType}}) StorePart(s []{{.Etype}}) int {
	if len(s) == 0 {
		return 0
	}
	t := unsafe.Slice((*int{{.EWidth}})(unsafe.Pointer(&s[0])), len(s))
	return x.BitsToInt{{.EWidth}}().StorePart(t)
}
`)

func (t templateData) CPUfeature() string {
	switch t.Vwidth {
	case 128:
		return "AVX"
	case 256:
		switch t.Base {
		case "Float":
			return "AVX"
		case "Int", "Uint":
			return "AVX2"
		default:
			panic(fmt.Errorf("unexpected base type %q", t.Base))
		}
	case 512:
		return "AVX512"
	}
	panic(fmt.Errorf("unexpected vector width %d", t.Vwidth))
}

var avx2SignedComparisonsTemplate = shapedTemplateOf(avx2SignedComparisons, "avx2 signed comparisons", `
// Less returns a mask whose elements indicate whether x < y.
//
// Emulated, CPU Feature: {{.CPUfeature}}
func (x {{.VType}}) Less(y {{.VType}}) Mask{{.WxC}} {
	return y.Greater(x)
}

// GreaterEqual returns a mask whose elements indicate whether x >= y.
//
// Emulated, CPU Feature: {{.CPUfeature}}
func (x {{.VType}}) GreaterEqual(y {{.VType}}) Mask{{.WxC}} {
	return y.Greater(x).ToInt{{.WxC}}().Not().asMask()
}

// LessEqual returns a mask whose elements indicate whether x <= y.
//
// Emulated, CPU Feature: {{.CPUfeature}}
func (x {{.VType}}) LessEqual(y {{.VType}}) Mask{{.WxC}} {
	return x.Greater(y).ToInt{{.WxC}}().Not().asMask()
}

// NotEqual returns a mask whose elements indicate whether x != y.
//
// Emulated, CPU Feature: {{.CPUfeature}}
func (x {{.VType}}) NotEqual(y {{.VType}}) Mask{{.WxC}} {
	return x.Equal(y).ToInt{{.WxC}}().Not().asMask()
}
`)

var uintRotateAllTemplate = sgutil.TemplateNamed("uintRotateAll", `
// RotateAllLeft rotates all elements left by the specified amount
//
// Emulated{{if eq .Vwidth 256}}, CPU Feature: AVX2{{end}}
func (x {{.VType}}) RotateAllLeft(shift uint64) {{.VType}} {
	shift = shift & ({{.EWidth}}-1)
	nshift := {{.EWidth}} - shift
	return x.ShiftAllLeft(shift).Or(x.ShiftAllRight(nshift))
}

// RotateAllRight rotates all elements right by the specified amount
//
// Emulated{{if eq .Vwidth 256}}, CPU Feature: AVX2{{end}}
func (x {{.VType}}) RotateAllRight(shift uint64) {{.VType}} {
	shift = shift & ({{.EWidth}}-1)
	nshift := {{.EWidth}} - shift
	return x.ShiftAllLeft(nshift).Or(x.ShiftAllRight(shift))
}
`)

var bitWiseIntTemplate = shapedTemplateOf(intShapes, "bitwise int complement", `
// Not returns the bitwise complement of x.
//
// Emulated, CPU Feature: {{.CPUfeature}}
func (x {{.VType}}) Not() {{.VType}} {
	return x.Xor(x.Equal(x).ToInt{{.WxC}}())
}

// Neg returns the element-wise negation of x.
//
// Emulated, CPU Feature: {{.CPUfeature}}
func (x {{.VType}}) Neg() {{.VType}} {
	var zero {{.VType}}
	return zero.Sub(x)
}

// Not returns the bitwise complement of x.
//
// Emulated, CPU Feature: {{.CPUfeature}}
func (x Mask{{.WxC}}) Not() Mask{{.WxC}} {
	return x.ToInt{{.WxC}}().Not().asMask()
}

`)

var bitWiseUintTemplate = shapedTemplateOf(uintShapes, "bitwise uint complement", `
// Not returns the bitwise complement of x.
//
// Emulated, CPU Feature: {{.CPUfeature}}
func (x {{.VType}}) Not() {{.VType}} {
	return x.Xor(x.Equal(x).ToInt{{.WxC}}().ToBits())
}
`)

// avx2UnsignedComparisonsTemplate emulates unsigned comparisons, which have
// no native instructions below AVX512, by flipping the sign bits and using the
// signed comparison. For 16-, 32-, and 64-bit elements, the sign-bit constant
// is built from all ones and a shift. There is no 8-bit shift, so for bytes it
// uses a broadcast. Both are AVX at 128 bits.
//
// For 8-, 16-, and 32-bit elements, GreaterEqual and LessEqual instead use
// unsigned min/max (VPMAXU[BWD]/VPMINU[BWD], which are available at the same
// feature level as VPCMPEQ[BWD]), since x >= y iff max(x, y) == x and x <= y
// iff min(x, y) == x. This is two instructions instead of sign flipping
// followed by negation. 64-bit unsigned min/max requires AVX512.
var avx2UnsignedComparisonsTemplate = shapedTemplateOf(avx2UnsignedComparisons, "avx2 unsigned comparisons", `
// Greater returns a mask whose elements indicate whether x > y.
//
// Emulated, CPU Feature: {{.CPUfeature}}
func (x {{.VType}}) Greater(y {{.VType}}) Mask{{.WxC}} {
{{- if ne .EWidth 64}}
	return x.Min(y).Equal(x).Not()
{{- else}}
	a, b := x.BitsToInt{{.EWidth}}(), y.BitsToInt{{.EWidth}}()
	ones := x.Equal(x).ToInt{{.WxC}}()
	signs := ones.ShiftAllLeft({{.EWidth}}-1)
	return a.Xor(signs).Greater(b.Xor(signs))
{{- end}}
}

// Less returns a mask whose elements indicate whether x < y.
//
// Emulated, CPU Feature: {{.CPUfeature}}
func (x {{.VType}}) Less(y {{.VType}}) Mask{{.WxC}} {
{{- if ne .EWidth 64}}
	return x.Max(y).Equal(x).Not()
{{- else}}
	a, b := x.BitsToInt{{.EWidth}}(), y.BitsToInt{{.EWidth}}()
	ones := x.Equal(x).ToInt{{.WxC}}()
	signs := ones.ShiftAllLeft({{.EWidth}}-1)
	return b.Xor(signs).Greater(a.Xor(signs))
{{- end}}
}

// GreaterEqual returns a mask whose elements indicate whether x >= y.
//
// Emulated, CPU Feature: {{.CPUfeature}}
func (x {{.VType}}) GreaterEqual(y {{.VType}}) Mask{{.WxC}} {
{{- if ne .EWidth 64}}
	return x.Max(y).Equal(x)
{{- else}}
	a, b := x.BitsToInt{{.EWidth}}(), y.BitsToInt{{.EWidth}}()
	ones := x.Equal(x).ToInt{{.WxC}}()
	signs := ones.ShiftAllLeft({{.EWidth}}-1)
	return b.Xor(signs).Greater(a.Xor(signs)).ToInt{{.WxC}}().Xor(ones).asMask()
{{- end}}
}

// LessEqual returns a mask whose elements indicate whether x <= y.
//
// Emulated, CPU Feature: {{.CPUfeature}}
func (x {{.VType}}) LessEqual(y {{.VType}}) Mask{{.WxC}} {
{{- if ne .EWidth 64}}
	return x.Min(y).Equal(x)
{{- else}}
	a, b := x.BitsToInt{{.EWidth}}(), y.BitsToInt{{.EWidth}}()
	ones := x.Equal(x).ToInt{{.WxC}}()
	signs := ones.ShiftAllLeft({{.EWidth}}-1)
	return a.Xor(signs).Greater(b.Xor(signs)).ToInt{{.WxC}}().Xor(ones).asMask()
{{- end}}
}

// NotEqual returns a mask whose elements indicate whether x != y.
//
// Emulated, CPU Feature: {{.CPUfeature}}
func (x {{.VType}}) NotEqual(y {{.VType}}) Mask{{.WxC}} {
	a, b := x.BitsToInt{{.EWidth}}(), y.BitsToInt{{.EWidth}}()
	ones := x.Equal(x).ToInt{{.WxC}}()
	return a.Equal(b).ToInt{{.WxC}}().Xor(ones).asMask()
}
`)

var floatIsNaNTemplate = shapedTemplateOf(floatShapes, "float IsNaN methods", `
// Asm: {{if eq .EWidth 32}}VCMPPS{{else}}VCMPPD{{end}}, CPU Feature: {{.CPUfeature}}
func (x {{.VType}}) IsNaN() (z Mask{{.WxC}})
`)

var avx2IsZeroTemplate = shapedTemplateOf(avx2IntegerShapes, "avx2 IsZero methods", `
// Performance: This method compiles to VPTEST x, x.
// x.And(y).IsZero() and x.AndNot(y).IsZero() will be optimized to VPTEST x, y.
//
// Asm: VPTEST, CPU Feature: {{.CPUfeature}}
func (x {{.VType}}) IsZero() bool
`)

var unsafePATemplate = templateOf("unsafe PA helper", `
// pa{{.VType}} returns a type-unsafe pointer to array that can
// only be used with partial load/store operations that only
// access the known-safe portions of the array.
//
//go:nocheckptr
func pa{{.VType}}(s []{{.Etype}}) *[{{.Count}}]{{.Etype}} {
	return (*[{{.Count}}]{{.Etype}})(unsafe.Pointer(&s[0]))
}
`)

var maskedTemplate = shapedTemplateOf(allShapes, ".Masked and .IfElse methods", `
// CPU Feature: {{.CPUfeature}}
func (x {{.VType}}) Masked(mask Mask{{.WxC}}) {{.VType}}

// CPU Feature: {{.CPUfeature}}
func (x {{.VType}}) IfElse(mask Mask{{.WxC}}, y {{.VType}}) {{.VType}}
`)

func (t templateData) CPUfeatureBC() string {
	switch t.Vwidth {
	case 128:
		return "AVX"
	case 256:
		return "AVX2"
	case 512:
		return "AVX512"
	}
	panic(fmt.Errorf("unexpected vector width %d", t.Vwidth))
}

// broadcastTemplate generates the amd64 Broadcast functions. These use
// VPBROADCAST/VBROADCASTS[SD], which require AVX2 even at 128 bits, but the
// compiler implements 128-bit broadcasts with AVX shuffles unless it knows AVX2
// is available (see AMD64latelower.rules), so 128-bit broadcasts need only AVX.
var broadcastTemplate = templateOf("Broadcast functions", `
// Broadcast{{.VType}} returns a vector with the input
// x assigned to all elements of the output.
//
// Emulated, CPU Feature: {{.CPUfeatureBC}}
func Broadcast{{.VType}}(x {{.Etype}}) {{.VType}} {
	var v {{.As128BitVec }}
	return v.SetElem(0, x).broadcast1To{{.Count}}()
}
`)

var broadcastTemplateArm64 = shapedTemplateOf(arm64Shapes, "arm64_broadcast", `
// Broadcast{{.VType}} returns a vector with the input
// x assigned to all elements of the output.
func Broadcast{{.VType}}(x {{.Etype}}) {{.VType}} {
	var v {{.VType}}
	return v.SetElem(0, x).broadcast1To{{.Count}}()
}
`)

var stringTemplateArm64 = shapedTemplateOf(arm64Shapes, "arm64_String methods", `
// String returns a string representation of SIMD vector x.
func (x {{.VType}}) String() string {
	var s [{{.Count}}]{{.Etype}}
	x.StoreArray(&s)
	return simdfmt.SliceToString(s[:])
}
`)

// hiToLo128TemplateText implements HiToLo for 128-bit vectors by moving 64-bit
// element 1 to element 0 of a zero vector. It is used for arm64 NEON and wasm,
// which have only 128-bit vectors. It would also work for 128-bit amd64
// vectors, but there InterleaveHi does the same in one instruction (see
// hiToLoTemplateAMD64). On arm64, this compiles to a single DUP (VDUPDextr
// [1]), which the hi-half folding rules recognize.
const hiToLo128TemplateText = `
func (x {{.VType}}) HiToLo() {{.VType}} {
	var v {{.VType}}
{{- if and (eq .Base "Float") (eq .EWidth 64)}}
	return v.SetElem(0, x.Elem(1))
{{- else if (eq .EWidth 64)}}
{{-  if (eq .Base "Uint")}}
	return v.BitsToFloat64().SetElem(0, x.BitsToFloat64().Elem(1)).ToBits()
{{-  else}}
	return v.ToBits().BitsToFloat64().SetElem(0, x.ToBits().BitsToFloat64().Elem(1)).ToBits().BitsTo{{.Base}}{{.EWidth}}()
{{-  end}}
{{- else}}
{{-  if (eq .Base "Uint")}}
	return v.ReshapeToUint64s().BitsToFloat64().SetElem(0, x.ReshapeToUint64s().BitsToFloat64().Elem(1)).ToBits().ReshapeToUint{{.EWidth}}s()
{{-  else}}
	return v.ToBits().ReshapeToUint64s().BitsToFloat64().SetElem(0, x.ToBits().ReshapeToUint64s().BitsToFloat64().Elem(1)).ToBits().ReshapeToUint{{.EWidth}}s().BitsTo{{.Base}}{{.EWidth}}()
{{-  end}}
{{- end}}
}
`

var getHiTemplateArm64 = shapedTemplateOf(arm64Shapes, "arm64_HiToLo methods", hiToLo128TemplateText)

var hiToLoTemplateWasm = shapedTemplateOf(wasmShapes, "wasm_HiToLo methods", hiToLo128TemplateText)

// ToUint64s returns the method chain that reinterprets a value of type
// t.VType as a vector of uint64s.
func (t templateData) ToUint64s() string {
	switch {
	case t.Base == "Uint" && t.EWidth == 64:
		return ""
	case t.Base == "Uint":
		return ".ReshapeToUint64s()"
	case t.EWidth == 64:
		return ".ToBits()"
	}
	return ".ToBits().ReshapeToUint64s()"
}

// FromUint64s returns the method chain that reinterprets a vector of uint64s
// with the same width as t.VType back to t.VType.
func (t templateData) FromUint64s() string {
	s := ""
	if t.EWidth != 64 {
		s = fmt.Sprintf(".ReshapeToUint%ds()", t.EWidth)
	}
	if t.Base != "Uint" {
		s += fmt.Sprintf(".BitsTo%s%d()", t.Base, t.EWidth)
	}
	return s
}

// hiToLoTemplateAMD64 implements HiToLo for amd64 vectors of all widths. It
// relies on amd64-only operations (concatPermute128Scalars, and Hi/SetLo),
// so it is only used for amd64.
var hiToLoTemplateAMD64 = templateOf("amd64 HiToLo methods", `
// Emulated, CPU Feature: {{.CPUfeature}}
func (x {{.VType}}) HiToLo() {{.VType}} {
{{- if eq .Vwidth 128}}
	var zero Uint64x2
	return x{{.ToUint64s}}.InterleaveHi(zero){{.FromUint64s}}
{{- else if eq .Vwidth 256}}
	var zero {{.VType}}
	return x.concatPermute128Scalars(1, 2, zero)
{{- else}}
	var zero {{.VType}}
	return zero.SetLo(x.Hi())
{{- end}}
}
`)

// sveTypes are the SVE scalable vector element types, as (Base, EWidth)
// pairs.
var sveTypes = []struct {
	base  string
	width int
}{
	{"Int", 8}, {"Int", 16}, {"Int", 32}, {"Int", 64},
	{"Uint", 8}, {"Uint", 16}, {"Uint", 32}, {"Uint", 64},
	{"Float", 32}, {"Float", 64},
}

// hiToLoTemplateSVE implements HiToLo for SVE scalable vectors.
//
// SVE has no vector extract whose distance depends on the vector length, so
// this interleaves the high half of x with zeros (ZIP2) and then takes the even
// elements (UZP1). Doing this on 64-bit elements works for any element type.
var hiToLoTemplateSVE = template.Must(template.New("sve HiToLo methods").Parse(`
// Emulated, CPU Feature: SVE
func (x {{.VType}}) HiToLo() {{.VType}} {
	var zero Uint64s
	return x{{.ToUint64s}}.InterleaveHi(zero).ConcatEven(zero){{.FromUint64s}}
}
`))

// lessTemplateSVE implements Less for SVE scalable vectors as Greater with
// the operands swapped, as arm64LessTemplate does for NEON. SVE's CMPLT, CMPLO
// and FCMLT are assembler aliases of CMPGT, CMPHI and FCMGT with swapped
// operands.
var lessTemplateSVE = template.Must(template.New("sve Less methods").Parse(`
// Emulated, CPU Feature: SVE
func (x {{.VType}}) Less(y {{.VType}}) Mask{{.EWidth}}s {
	return y.Greater(x)
}
`))

// lessEqualTemplateSVE implements LessEqual for SVE scalable vectors as
// GreaterEqual with the operands swapped, as arm64LessEqualTemplate does for
// NEON. SVE's CMPLE, CMPLS and FCMLE are assembler aliases of CMPGE, CMPHS and
// FCMGE with swapped operands.
var lessEqualTemplateSVE = template.Must(template.New("sve LessEqual methods").Parse(`
// Emulated, CPU Feature: SVE
func (x {{.VType}}) LessEqual(y {{.VType}}) Mask{{.EWidth}}s {
	return y.GreaterEqual(x)
}
`))

var reduceSumTemplateArm64 = shapedTemplateOf(arm64ReduceIntegerShapes, "arm64_ReduceSum methods", `
// ReduceSum reduces x by summing all elements.
//
// Emulated
func (x {{.VType}}) ReduceSum() {{.Etype}} {
	return x.reduceSum().Elem(0)
}
`)

var reduceMinMaxTemplateArm64 = shapedTemplateOf(arm64ReduceMinMaxShapes, "arm64_ReduceMax/Min methods", `
// ReduceMax reduces x by taking the maximum of all elements.
//
// Emulated
func (x {{.VType}}) ReduceMax() {{.Etype}} {
	return x.reduceMax().Elem(0)
}

// ReduceMin reduces x by taking the minimum of all elements.
//
// Emulated
func (x {{.VType}}) ReduceMin() {{.Etype}} {
	return x.reduceMin().Elem(0)
}
`)

var reduceSum64TemplateArm64 = shapedTemplateOf(arm64ReduceSum64Shapes, "arm64_64bit_ReduceSum methods", `
// ReduceSum reduces x by summing all elements.
//
// Emulated
func (x {{.VType}}) ReduceSum() {{.Etype}} {
	return x.ConcatAddPairs(x).Elem(0)
}
`)

var reduceMinMax64TemplateArm64 = shapedTemplateOf(arm64ReduceMinMax64Shapes, "arm64_64bit_ReduceMax/Min methods", `
// ReduceMax reduces x by taking the maximum of all elements.
//
// Emulated
func (x {{.VType}}) ReduceMax() {{.Etype}} {
	return x.ConcatMaxPairs(x).Elem(0)
}

// ReduceMin reduces x by taking the minimum of all elements.
//
// Emulated
func (x {{.VType}}) ReduceMin() {{.Etype}} {
	return x.ConcatMinPairs(x).Elem(0)
}
`)

var maskCvtTemplate = shapedTemplateOf(intShapes, "Mask conversions", `
// ToMask returns a mask whose i'th element is set if x[i] is non-zero.
{{- if eq .Vwidth 256}}
//
// Emulated, CPU Feature: AVX2
{{- end}}
func (x {{.Base}}{{.WxC}}) ToMask() (z Mask{{.WxC}}) {
	return x.NotEqual({{.Base}}{{.WxC}}{})
}
`)

var arm64MaskCvtTemplate = shapedTemplateOf(arm64IntShapes, "Mask conversions", `
// ToMask returns a mask whose i'th element is set if x[i] is non-zero.
func (x {{.Base}}{{.WxC}}) ToMask() (z Mask{{.WxC}}) {
	return x.NotEqual({{.Base}}{{.WxC}}{})
}
`)

// ARM64 derived comparison templates.
// On ARM64 NEON, Equal, Greater, and GreaterEqual are hardware-backed.
// Less, LessEqual, and NotEqual are derived.

var arm64LessTemplate = shapedTemplateOf(arm64Shapes, "arm64_less", `
// Less returns a mask whose elements indicate whether x < y.
func (x {{.VType}}) Less(y {{.VType}}) Mask{{.WxC}} {
	return y.Greater(x)
}
`)

var arm64LessEqualTemplate = shapedTemplateOf(arm64Shapes, "arm64_less_equal", `
// LessEqual returns a mask whose elements indicate whether x <= y.
func (x {{.VType}}) LessEqual(y {{.VType}}) Mask{{.WxC}} {
	return y.GreaterEqual(x)
}
`)

var arm64NotEqualTemplate = shapedTemplateOf(arm64Shapes, "arm64_not_equal", `
// NotEqual returns a mask whose elements indicate whether x != y.
func (x {{.VType}}) NotEqual(y {{.VType}}) Mask{{.WxC}} {
	return x.Equal(y).Not()
}
`)

// ARM64 Masked/Merge templates using bitSelect (picks y's bits where mask=1, keeps x's bits where mask=0).

var arm64MaskedMergeTemplate = shapedTemplateOf(arm64Shapes, "arm64_masked_merge", `
// Masked returns x but with elements zeroed where mask is false.
func (x {{.VType}}) Masked(mask Mask{{.WxC}}) {{.VType}} {
	im := mask.ToInt{{.WxC}}()
{{- if eq .Base "Int" }}
	return im.And(x)
{{- else if eq .Base "Uint" }}
	return im.And(x.BitsToInt{{.EWidth}}()).ToBits()
{{- else }}
	return im.And(x.ToBits().BitsToInt{{.EWidth}}()).ToBits().BitsTo{{.Base}}{{.EWidth}}()
{{- end }}
}

// IfElse returns x but with elements set to y where mask is false.
func (x {{.VType}}) IfElse(mask Mask{{.WxC}}, y {{.VType}}) {{.VType}} {
{{- if eq .WxC "8x16" }}
{{-   if eq .Base "Int" }}
	return x.bitSelect(y, mask.ToInt8x16())
{{- else if eq .Base "Uint" }}
	return x.BitsToInt8().bitSelect(y.BitsToInt8(), mask.ToInt8x16()).ToBits()
{{-   else }}
	return x.ToBits().BitsToInt8().bitSelect(y.ToBits().BitsToInt8(), mask.ToInt8x16()).ToBits().BitsTo{{.Base}}{{.EWidth}}()
{{-   end }}
{{- else if eq .Base "Uint" }}
	im := mask.ToInt{{.WxC}}().ToBits().ReshapeToUint8s().BitsToInt8()
	ix := x.ReshapeToUint8s().BitsToInt8()
	iy := y.ReshapeToUint8s().BitsToInt8()
	return ix.bitSelect(iy, im).ToBits().ReshapeToUint{{.EWidth}}s()
{{- else }}
	im := mask.ToInt{{.WxC}}().ToBits().ReshapeToUint8s().BitsToInt8()
	ix := x.ToBits().ReshapeToUint8s().BitsToInt8()
	iy := y.ToBits().ReshapeToUint8s().BitsToInt8()
	return ix.bitSelect(iy, im).ToBits().ReshapeToUint{{.EWidth}}s().BitsTo{{.Base}}{{.EWidth}}()
{{- end }}
}
`)

var compareTemplateArm64 = shapedTemplateOf(arm64Shapes, "arm64_compare_helpers", `
// test{{.VType}}Compare tests the simd comparison method f against the expected behavior generated by want
func test{{.VType}}Compare(t *testing.T, f func(_, _ archsimd.{{.VType}}) archsimd.Mask{{.WxC}}, want func(_, _ []{{.Etype}}) []int64) {
	n := {{.Count}}
	t.Helper()
	forSlicePair(t, {{.Etype}}s, n, func(x, y []{{.Etype}}) bool {
	 	t.Helper()
		a := archsimd.Load{{.VType}}(x)
		b := archsimd.Load{{.VType}}(y)
		g := make([]int{{.EWidth}}, n)
		f(a, b).ToInt{{.WxC}}().Store(g)
		w := want(x, y)
		return checkSlicesLogInput(t, s64(g), w, 0.0, func() {t.Helper(); t.Logf("x=%v", x); t.Logf("y=%v", y); })
	})
}
`)

var arm64MaskToString = shapedTemplateOf(arm64IntShapes, "arm64_maskToString", `
// String returns a string representation of SIMD mask x.
func (x Mask{{.WxC}}) String() string {
	var s [{{.Count}}]{{.Etype}}
	x.ToInt{{.WxC}}().Neg().StoreArray(&s)
	return simdfmt.SliceToString(s[:])
}
`)

var stringTemplate = shapedTemplateOf(allShapes, "String methods", `
// String returns a string representation of SIMD vector x.
func (x {{.VType}}) String() string {
	var s [{{.Count}}]{{.Etype}}
	x.StoreArray(&s)
	return simdfmt.SliceToString(s[:])
}
`)

var maskToString = shapedTemplateOf(intShapes, "maskToString", `
// String returns a string representation of SIMD mask x.
func (x Mask{{.WxC}}) String() string {
	var s [{{.Count}}]{{.Etype}}
{{- if eq .Vwidth 256}}
	x.ToInt{{.WxC}}().StoreArray(&s)
	// True elements are -1. Negate them in scalar code: a vector Neg of a
	// 256-bit integer vector would require AVX2, but the 256-bit mask types
	// only require AVX.
	for i := range s {
		s[i] = -s[i]
	}
{{- else}}
	x.ToInt{{.WxC}}().Neg().StoreArray(&s)
{{- end}}
	return simdfmt.SliceToString(s[:])
}
`)

// File paths
const (
	SIMD = "simd/archsimd/"
	TD   = "simd/archsimd/internal/simd_test/"
	SSA  = "cmd/compile/internal/ssacompile/"
)

var files gentools.Files

func main() {
	genFlags := gentools.RegisterFlags(nil)

	sl := flag.String("sl", SIMD+"slice_gen_amd64.go", "file name for slice operations")
	cm := flag.String("cm", SIMD+"compare_gen_amd64.go", "file name for comparison operations")
	mm := flag.String("mm", SIMD+"maskmerge_gen_amd64.go", "file name for mask/merge operations")
	op := flag.String("op", SIMD+"other_gen_amd64.go", "file name for other operations")
	ush := flag.String("ush", SIMD+"unsafe_helpers.go", "file name for unsafe helpers")
	nc := flag.String("nc", SIMD+"converts_gen_amd64.go", "file name for emulated narrowing conversions")
	shf := flag.String("shf", SIMD+"shuffles_gen_amd64.go", "file name for emulated shuffles")
	bh := flag.String("bh", TD+"binary_helpers_%W_test.go", "file name for binary test helpers")
	uh := flag.String("uh", TD+"unary_helpers_%W_test.go", "file name for unary test helpers")
	cvh := flag.String("cvh", TD+"convert_helpers_%W_test.go", "file name for conversion test helpers")
	th := flag.String("th", TD+"ternary_helpers_%W_test.go", "file name for ternary test helpers")
	ch := flag.String("ch", TD+"compare_helpers_%W_test.go", "file name for compare test helpers")
	cmh := flag.String("cmh", TD+"comparemasked_helpers_test.go", "file name for compare-masked test helpers")
	sh := flag.String("sh", TD+"shift_helpers_%W_test.go", "file name for shift test helpers")
	eq := flag.String("eq", TD+"equal_%W_gen_test.go", "file name for == tests")
	eqSimd := flag.String("eqSimd", "simd/equal_gen_test.go", "file name for == tests on the types of package simd")
	// ARM64-specific
	slArm64 := flag.String("slArm64", SIMD+"slice_gen_arm64.go", "file name for ARM64 slice operations")
	opArm64 := flag.String("opArm64", SIMD+"other_gen_arm64.go", "file name for ARM64 other operations")
	shArm64 := flag.String("shArm64", TD+"shift_helpers_arm64_test.go", "file name for ARM64 shift test helpers")
	cmArm64 := flag.String("cmArm64", SIMD+"compare_gen_arm64.go", "file name for ARM64 comparison operations")
	mmArm64 := flag.String("mmArm64", SIMD+"maskmerge_gen_arm64.go", "file name for ARM64 mask/merge operations")
	rhArm64 := flag.String("rhArm64", TD+"reduce_helpers_arm64_test.go", "file name for ARM64 reduce test helpers")
	// wasm-specific
	opWasm := flag.String("opWasm", SIMD+"other_gen_wasmx.go", "file name for wasm other operations")
	// SVE-specific
	opSVE := flag.String("opSVE", SIMD+"other_gen_sve.go", "file name for SVE other operations")
	flag.Parse()

	specDir := specgen.MustFindSpecDir(genFlags.GOROOT)
	specIdx, err := specgen.LoadIndex(specDir, nil)
	if err != nil {
		fmt.Fprintf(os.Stderr, "loading spec: %v\n", err)
		os.Exit(1)
	}
	files.AddPostProcessor(specdoc.Filler(specIdx, specdoc.Options{
		AllowDocRewrite: true,
		RejectUnknown:   true,
	}))

	defer files.FlushOrExit()

	if *sl != "" {
		one(*sl, unsafePrologue,
			sliceTemplate,
			avx512MaskedLoadSliceTemplate,
			avx2MaskedLoadSliceTemplate,
			avx2SmallLoadSliceTemplate,
		)
	}
	if *cm != "" {
		one(*cm, prologue,
			avx2SignedComparisonsTemplate,
			avx2UnsignedComparisonsTemplate,
			floatIsNaNTemplate,
		)
	}
	if *mm != "" {
		one(*mm, prologue,
			maskedTemplate,
		)
	}
	if *op != "" {
		one(*op, simdfmtPrologue,
			broadcastTemplate,
			maskCvtTemplate,
			bitWiseIntTemplate,
			bitWiseUintTemplate,
			stringTemplate,
			maskToString,
			shapeAndTemplate{amdUintShiftAllShapes, uintRotateAllTemplate},
			avx2IsZeroTemplate,
			hiToLoTemplateAMD64,
		)
	}
	if *nc != "" {
		narrowConversions(*nc)
	}
	if *shf != "" {
		emulatedShuffles(*shf)
	}
	if *ush != "" {
		one(*ush, unsafePrologue, unsafePATemplate)
	}
	if *uh != "" {
		one(*uh, curryTestPrologue("unary simd methods"), unaryTemplate)
	}
	if *cvh != "" {
		one(*cvh, curryTestPrologue("conversion simd methods"),
			unaryToInt8, unaryToUint8, unaryToInt16, unaryToUint16,
			unaryToInt32, unaryToUint32, unaryToInt64, unaryToUint64,
			unaryToFloat32, unaryToFloat64,
			unaryToInt64x2, unaryToInt64x4,
			unaryToUint64x2, unaryToUint64x4,
			unaryToInt64x8, unaryToUint64x8,
			unaryToInt32x4, unaryToInt32x8,
			unaryToUint32x4, unaryToUint32x8,
			unaryToInt16x8, unaryToUint16x8,
			unaryToFloat64x2, unaryToFloat64x4,
			unaryFlakyTemplate,
		)
	}
	if *bh != "" {
		one(*bh, curryTestPrologue("binary simd methods"), binaryTemplate)
	}
	if *th != "" {
		one(*th, curryTestPrologue("ternary simd methods"), ternaryTemplate, ternaryFlakyTemplate)
	}
	if *ch != "" {
		one(*ch, curryTestPrologue("simd methods that compare two operands"), compareTemplate, compareUnaryTemplate)
	}
	if *cmh != "" {
		one(*cmh, curryTestPrologue("simd methods that compare two operands under a mask"), compareMaskedTemplate)
	}
	if *sh != "" {
		one(*sh, curryTestPrologue("shift simd methods"),
			shiftAllTestTemplate,
		)
	}
	if *eq != "" {
		one(*eq, equalTestPrologue, equalTestTemplate)
	}
	if *eqSimd != "" {
		// The types of package simd have the same element types as the
		// SVE vectors.
		oneSVE(*eqSimd, simdEqualTestPrologue, simdEqualTestTemplate)
	}

	// ARM64-specific generation
	if *slArm64 != "" {
		one(*slArm64, prologue, sliceTemplateArm64)
	}
	if *opArm64 != "" {
		one(*opArm64, simdfmtPrologue,
			broadcastTemplateArm64,
			stringTemplateArm64,
			getHiTemplateArm64,
			arm64MaskCvtTemplate,
			shapeAndTemplate{neonUintShiftAllShapes, uintRotateAllTemplate},
			reduceSumTemplateArm64,
			reduceMinMaxTemplateArm64,
			reduceSum64TemplateArm64,
			reduceMinMax64TemplateArm64)
	}
	if *shArm64 != "" {
		oneArch(*shArm64, "arm64", curryTestPrologue("shift simd methods"), filterAll,
			shiftMixedTestTemplateArm64,
		)
	}
	if *cmArm64 != "" {
		one(*cmArm64, prologue,
			arm64LessTemplate,
			arm64LessEqualTemplate,
			arm64NotEqualTemplate,
		)
	}
	if *mmArm64 != "" {
		one(*mmArm64, simdfmtPrologue,
			arm64MaskedMergeTemplate,
			arm64MaskToString,
		)
	}
	if *rhArm64 != "" {
		oneArch(*rhArm64, "arm64", reduceTestPrologue, filterAll, reduceTestTemplateArm64)
	}

	// wasm-specific generation
	if *opWasm != "" {
		oneArch(*opWasm, "(wasm || wasm32)", wasmPrologue, filterAll, hiToLoTemplateWasm)
	}

	// SVE-specific generation
	if *opSVE != "" {
		oneSVE(*opSVE, svePrologue, hiToLoTemplateSVE, lessTemplateSVE, lessEqualTemplateSVE)
	}

	nonTemplateRewrites(SSA+"tern_helpers.go", ssaPrologue, classifyBooleanSIMD, ternOpForLogical)

}

func ternOpForLogical(out io.Writer) {
	fmt.Fprintf(out, `
func ternOpForLogical(op ssaop.Op) ssaop.Op {
	switch op {
`)

	intShapes.forAllShapes(func(seq int, t, upperT string, w, c int, out io.Writer) {
		wt, ct := w, c
		if wt < 32 {
			wt = 32
			ct = (w * c) / wt
		}
		fmt.Fprintf(out, "case ssaop.OpAndInt%[1]dx%[2]d, ssaop.OpOrInt%[1]dx%[2]d, ssaop.OpXorInt%[1]dx%[2]d,ssaop.OpAndNotInt%[1]dx%[2]d: return ssaop.OpternInt%[3]dx%[4]d\n", w, c, wt, ct)
		fmt.Fprintf(out, "case ssaop.OpAndUint%[1]dx%[2]d, ssaop.OpOrUint%[1]dx%[2]d, ssaop.OpXorUint%[1]dx%[2]d,ssaop.OpAndNotUint%[1]dx%[2]d: return ssaop.OpternUint%[3]dx%[4]d\n", w, c, wt, ct)
	}, out)

	// 256-bit mask logic has its own ops, which the 256-bit integer ternary
	// logic op can implement.
	fmt.Fprintf(out, "case ssaop.OpAndMask256, ssaop.OpOrMask256, ssaop.OpXorMask256, ssaop.OpAndNotMask256: return ssaop.OpternInt32x8\n")

	fmt.Fprintf(out, `
	}
	return op
}
`)

}

func classifyBooleanSIMD(out io.Writer) {
	fmt.Fprintf(out, `
type SIMDLogicalOP uint8
const (
	// boolean simd operations, for reducing expression to VPTERNLOG* instructions
	// sloInterior is set for non-root nodes in logical-op expression trees.
	// the operations are even-numbered.
	sloInterior SIMDLogicalOP = 1
	sloNone SIMDLogicalOP = 2 * iota
	sloAnd
	sloOr
	sloAndNot
	sloXor
	sloNot
)
func classifyBooleanSIMD(v *ssa.Value) SIMDLogicalOP {
	// 128-bit mask logic uses the integer vector ops, and 256-bit mask logic
	// has its own ops, which are listed here too. 512-bit mask logic
	// (OpAndMask512 and so on) is deliberately left out: those masks are in
	// K registers, and moving them to vectors for a ternary logic op and back
	// costs more than doing the logic on the K registers.
	switch v.Op {
		case `)
	intShapes.forAllShapes(func(seq int, t, upperT string, w, c int, out io.Writer) {
		op := "And"
		if seq > 0 {
			fmt.Fprint(out, ",")
		}
		fmt.Fprintf(out, "ssaop.Op%s%s%dx%d", op, upperT, w, c)
	}, out)

	fmt.Fprintf(out, `, ssaop.OpAndMask256:
		return sloAnd

		case `)
	intShapes.forAllShapes(func(seq int, t, upperT string, w, c int, out io.Writer) {
		op := "Or"
		if seq > 0 {
			fmt.Fprint(out, ",")
		}
		fmt.Fprintf(out, "ssaop.Op%s%s%dx%d", op, upperT, w, c)
	}, out)

	fmt.Fprintf(out, `, ssaop.OpOrMask256:
		return sloOr

		case `)
	intShapes.forAllShapes(func(seq int, t, upperT string, w, c int, out io.Writer) {
		op := "AndNot"
		if seq > 0 {
			fmt.Fprint(out, ",")
		}
		fmt.Fprintf(out, "ssaop.Op%s%s%dx%d", op, upperT, w, c)
	}, out)

	fmt.Fprintf(out, `, ssaop.OpAndNotMask256:
		return sloAndNot
	case ssaop.OpXorMask256:
		return sloXor
`)

	// "Not" is encoded as x.Xor(x.Equal(x).ToInt8x16().ToBits())
	// i.e. xor.Args[0] == x, xor.Args[1].Op == Equal...
	// because ToInt8x16 and ToBits are puns/passthroughs.

	intShapes.forAllShapes(
		func(seq int, t, upperT string, w, c int, out io.Writer) {
			fmt.Fprintf(out, "case ssaop.OpXor%s%dx%d: ", upperT, w, c)
			fmt.Fprintf(out, `
				if y := v.Args[1]; y.Op == ssaop.OpEqual%s%dx%d &&
				   y.Args[0] == y.Args[1] {
				   		return sloNot
				}
				`, upperT, w, c)
			fmt.Fprintf(out, "return sloXor\n")
		}, out)

	fmt.Fprintf(out, `
	}
	return sloNone
}
`)
}

func nonTemplateRewrites(filename string, prologue func(s string, out io.Writer), rewrites ...func(out io.Writer)) {
	if filename == "" {
		return
	}
	buf := files.NewGoFile(filename)
	prologue("tmplgen", buf)
	for _, rewrite := range rewrites {
		rewrite(buf)
	}
}

func one(filename string, prologue func(s, buildArch string, out io.Writer), sats ...shapeAndTemplate) {
	if filename == "" {
		return
	}

	if strings.Contains(filename, "%W") {
		smallFile := strings.ReplaceAll(filename, "%W", "128")
		largeFile := strings.ReplaceAll(filename, "%W", "wider")
		oneArch(smallFile, "(amd64 || wasm || wasm32 || arm64)", prologue, filterSmallOnly, sats...)
		oneArch(largeFile, "amd64", prologue, filterLarge, sats...)
		return
	}
	oneArch(filename, "amd64", prologue, filterAll, sats...)
}

func oneArch(filename, buildArch string, prologue func(s, buildArch string, out io.Writer), filter shapeFilter, sats ...shapeAndTemplate) {
	if filename == "" {
		return
	}
	buf := files.NewGoFile(filename)
	prologue("tmplgen", buildArch, buf)
	for _, sat := range sats {
		sat.forTemplates(buf, filter)
	}
}

// oneSVE writes a file containing templates ts expanded for each SVE scalable
// vector type. Only the VType, Base, EWidth, and Etype fields of templateData
// are set.
func oneSVE(filename string, prologue func(s string, out io.Writer), ts ...*template.Template) {
	if filename == "" {
		return
	}
	buf := files.NewGoFile(filename)
	prologue("tmplgen", buf)
	for _, t := range ts {
		for _, st := range sveTypes {
			err := t.Execute(buf, templateData{
				VType:  fmt.Sprintf("%s%ds", st.base, st.width),
				Base:   st.base,
				EWidth: st.width,
				Etype:  fmt.Sprintf("%s%d", strings.ToLower(st.base), st.width),
			})
			if err != nil {
				panic(fmt.Errorf("template execute failed, %v", err))
			}
		}
	}
}
