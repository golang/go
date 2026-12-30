// Copyright 2011 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package template

import (
	"bytes"
	"fmt"
	"io"
	"strings"
	"testing"
)

func TestFindEndTag(t *testing.T) {
	tests := []struct {
		s, tag string
		want   int
	}{
		{"", "tag", -1},
		{"hello </textarea> hello", "textarea", 6},
		{"hello </TEXTarea> hello", "textarea", 6},
		{"hello </textAREA>", "textarea", 6},
		{"hello </textarea", "textareax", -1},
		{"hello </textarea>", "tag", -1},
		{"hello tag </textarea", "tag", -1},
		{"hello </tag> </other> </textarea> <other>", "textarea", 22},
		{"</textarea> <other>", "textarea", 0},
		{"<div> </div> </TEXTAREA>", "textarea", 13},
		{"<div> </div> </TEXTAREA\t>", "textarea", 13},
		{"<div> </div> </TEXTAREA >", "textarea", 13},
		{"<div> </div> </TEXTAREAfoo", "textarea", -1},
		{"</TEXTAREAfoo </textarea>", "textarea", 14},
		{"<</script >", "script", 1},
		{"</script>", "textarea", -1},
	}
	for _, test := range tests {
		if got := indexTagEnd([]byte(test.s), []byte(test.tag)); test.want != got {
			t.Errorf("%q/%q: want\n\t%d\nbut got\n\t%d", test.s, test.tag, test.want, got)
		}
	}
}

// Test that end tags are found when the text of a template holds
// several special elements, and end tags that do not end an element.
func TestSpecialElementEnds(t *testing.T) {
	const x = "<x>"
	tests := []struct {
		text, want string
	}{
		{
			`<script>a = "</script>"; b = '</SCRIPT >'; c = {{.}}</script>{{.}}`,
			`<script>a = "\x3C/script>"; b = '\x3C/SCRIPT >'; c = "\u003cx\u003e"</script>&lt;x&gt;`,
		},
		{
			`<script>/* </script> */ a = {{.}}</script><script>b = "c"; d = {{.}}</script>{{.}}`,
			`<script>  a = "\u003cx\u003e"</script><script>b = "c"; d = "\u003cx\u003e"</script>&lt;x&gt;`,
		},
		{
			`<script>a = "</style>" < b; c = {{.}}</script><title></script>{{.}}</title>{{.}}`,
			`<script>a = "</style>" < b; c = "\u003cx\u003e"</script><title>&lt;/script>&lt;x&gt;</title>&lt;x&gt;`,
		},
		{
			`<style>a { b: "c" } </script> d { e: "{{.}}" }</style><textarea></style>{{.}}</textarea>{{.}}`,
			`<style>a { b: "c" } </script> d { e: "\3cx\3e " }</style><textarea>&lt;/style>&lt;x&gt;</textarea>&lt;x&gt;`,
		},
	}
	for _, test := range tests {
		var b strings.Builder
		if err := Must(New("").Parse(test.text)).Execute(&b, x); err != nil {
			t.Errorf("%s: %v", test.text, err)
		} else if got := b.String(); got != test.want {
			t.Errorf("%s:\ngot  %s\nwant %s", test.text, got, test.want)
		}
	}
}

func BenchmarkEscapeInlineScript(b *testing.B) {
	for _, n := range []int{100, 1000, 10000} {
		b.Run(fmt.Sprintf("statements=%d", n), func(b *testing.B) {
			text := "<script>" + strings.Repeat(`if (a) { b("c", 'd') } `, n) + "</script>"
			b.SetBytes(int64(len(text)))
			b.ReportAllocs()
			for b.Loop() {
				if err := Must(New("").Parse(text)).Execute(io.Discard, nil); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkTemplateSpecialTags(b *testing.B) {

	r := struct {
		Name, Gift string
	}{"Aunt Mildred", "bone china tea set"}

	h1 := "<textarea> Hello Hello Hello </textarea> "
	h2 := "<textarea> <p> Dear {{.Name}},\n{{with .Gift}}Thank you for the lovely {{.}}. {{end}}\nBest wishes. </p>\n</textarea>"
	html := strings.Repeat(h1, 100) + h2 + strings.Repeat(h1, 100) + h2

	var buf bytes.Buffer
	for i := 0; i < b.N; i++ {
		tmpl := Must(New("foo").Parse(html))
		if err := tmpl.Execute(&buf, r); err != nil {
			b.Fatal(err)
		}
		buf.Reset()
	}
}
