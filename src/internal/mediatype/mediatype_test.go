// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package mediatype_test

import (
	"internal/asan"
	"internal/mediatype"
	"internal/msan"
	"internal/race"
	"internal/testenv"
	"slices"
	"testing"
)

type param struct {
	k, v string
}

func TestParseAndNextParam(t *testing.T) {
	tests := []struct {
		in      string
		wantMT  string
		wantP   []param
		wantErr error
	}{
		{
			in:     "text/plain",
			wantMT: "text/plain",
		},
		{
			in:     "  TEXT/PLAIN ; charset=utf-8 ",
			wantMT: "text/plain",
			wantP:  []param{{"charset", "utf-8"}},
		},
		{
			in:     "text/plain;",
			wantMT: "text/plain",
		},
		{
			in:     "text/plain; charset=utf-8; ",
			wantMT: "text/plain",
			wantP:  []param{{"charset", "utf-8"}},
		},
		{
			in:     `form-data; name="foo"; filename="bar.txt"`,
			wantMT: "form-data",
			wantP:  []param{{"name", "foo"}, {"filename", "bar.txt"}},
		},
		{
			in:     `form-data; name="a\"b\\c"; filename=""`,
			wantMT: "form-data",
			wantP:  []param{{"name", `a"b\c`}, {"filename", ""}},
		},
		{
			in:     `form-data; name="file"; filename="C:\dev\go\robots.txt"`,
			wantMT: "form-data",
			wantP:  []param{{"name", "file"}, {"filename", `C:\dev\go\robots.txt`}},
		},
		{
			// *-encoded parameters and continuations are returned literally without decoding.
			in:     `form-data; name="foo"; filename*=UTF-8''bar%20baz.txt; a*0="x"; a*1="y"`,
			wantMT: "form-data",
			wantP: []param{
				{"name", "foo"},
				{"filename*", "UTF-8''bar%20baz.txt"},
				{"a*0", "x"},
				{"a*1", "y"},
			},
		},
		{
			in:      "",
			wantErr: mediatype.ErrNoMediaType,
		},
		{
			in:      `"attachment"`,
			wantErr: mediatype.ErrNoMediaType,
		},
		{
			in:      "bogus bogus",
			wantErr: mediatype.ErrNoSlashAfterFirstToken,
		},
		{
			in:      "bogus/<script>alert</script>",
			wantErr: mediatype.ErrNoTokenAfterSlash,
		},
		{
			in:      "bogus/bogus<script>alert</script>",
			wantErr: mediatype.ErrUnexpectedContentAfterMediaSubtype,
		},
		{
			in:      "text/plain; boundary=",
			wantMT:  "text/plain",
			wantErr: mediatype.ErrInvalidMediaParameter,
		},
		{
			in:      "text/plain; ;a=1",
			wantMT:  "text/plain",
			wantErr: mediatype.ErrInvalidMediaParameter,
		},
		{
			in:      `text/plain; a="1" b="2"`,
			wantMT:  "text/plain",
			wantP:   []param{{"a", "1"}},
			wantErr: mediatype.ErrInvalidMediaParameter,
		},
		{
			in:      `text/plain; a="unclosed`,
			wantMT:  "text/plain",
			wantErr: mediatype.ErrInvalidMediaParameter,
		},
		{
			in:      "text/plain; a=\"line1\nline2\"",
			wantMT:  "text/plain",
			wantErr: mediatype.ErrInvalidMediaParameter,
		},
	}

	for _, tc := range tests {
		mt, params, err := mediatype.Parse(tc.in)
		if mt != tc.wantMT {
			t.Errorf("Parse(%q) mediatype = %q, want %q", tc.in, mt, tc.wantMT)
		}
		if err != nil {
			if err != tc.wantErr {
				t.Errorf("Parse(%q) err = %v, want %v", tc.in, err, tc.wantErr)
			}
			continue
		}
		var gotP []param
		for params != "" {
			var k, v string
			k, v, params, err = mediatype.NextParam(params)
			if err != nil {
				break
			}
			if k == "" {
				break
			}
			gotP = append(gotP, param{k, v})
		}
		if err != tc.wantErr {
			t.Errorf("NextParam(%q) err = %v, want %v", tc.in, err, tc.wantErr)
		}
		if !slices.Equal(gotP, tc.wantP) {
			t.Errorf("Parse(%q) params = %v, want %v", tc.in, gotP, tc.wantP)
		}
	}
}

func TestDecodeExtValue(t *testing.T) {
	tests := []struct {
		in     string
		want   string
		wantOK bool
	}{
		{"UTF-8''foo-%c3%a4-%e2%82%ac.html", "foo-ä-€.html", true},
		{"us-ascii'en'hello%20world.txt", "hello world.txt", true},
		{"utf-8''plain.txt", "plain.txt", true},
		{"''foo.html", "", false},
		{"ISO-8859-1''foo.html", "", false},
		{"UTF-8'missing-second-quote", "", false},
		{"UTF-8''bad%2", "", false},
		{"UTF-8''bad%zz", "", false},
	}
	for _, tc := range tests {
		got, ok := mediatype.DecodeExtValue(tc.in)
		if got != tc.want || ok != tc.wantOK {
			t.Errorf("DecodeExtValue(%q) = (%q, %v), want (%q, %v)", tc.in, got, ok, tc.want, tc.wantOK)
		}
	}
}

func TestParseParams(t *testing.T) {
	tests := []struct {
		in          string
		wantName    string
		wantNameSet bool
		wantFile    string
		wantFileSet bool
		wantErr     error
	}{
		{
			in:          `; name="foo"; filename="bar.txt"`,
			wantName:    "foo",
			wantNameSet: true,
			wantFile:    "bar.txt",
			wantFileSet: true,
		},
		{
			in:          `; name="foo"; filename="fallback.txt"; filename*=UTF-8''bar-%c3%a4.txt`,
			wantName:    "foo",
			wantNameSet: true,
			wantFile:    "bar-ä.txt",
			wantFileSet: true,
		},
		{
			in:          `; filename*=UTF-8''bar-%c3%a4.txt; filename="fallback.txt"`,
			wantFile:    "bar-ä.txt",
			wantFileSet: true,
		},
		{
			in:          `; filename="fallback.txt"; filename*=ISO-8859-1''bar.txt`,
			wantFile:    "fallback.txt",
			wantFileSet: true,
		},
		{
			in:          `; filename*=UTF-8''a%20b.txt; filename*=UTF-8''a%20b.txt`,
			wantFile:    "a b.txt",
			wantFileSet: true,
		},
		{
			in:      `; filename*=UTF-8''a.txt; filename*=UTF-8''b.txt`,
			wantErr: mediatype.ErrInvalidMediaParameter,
		},
		{
			in:      `; name="a"; name="b"`,
			wantErr: mediatype.ErrInvalidMediaParameter,
		},
		{
			in:          `; name="a"; name="a"; name*=UTF-8''ignored`,
			wantName:    "a",
			wantNameSet: true,
		},
		{
			in:      `; filename="foo.txt"; bogus`,
			wantErr: mediatype.ErrInvalidMediaParameter,
		},
	}

	for _, tc := range tests {
		params := []mediatype.Param{
			{Name: "name"},
			{Name: "filename", AllowExt: true},
		}
		err := mediatype.ParseParams(tc.in, params)
		if err != tc.wantErr {
			t.Errorf("ParseParams(%q) err = %v, want %v", tc.in, err, tc.wantErr)
			continue
		}
		if tc.wantErr != nil {
			continue
		}
		if params[0].Value != tc.wantName || params[0].IsSet != tc.wantNameSet {
			t.Errorf("ParseParams(%q) name = (%q, %v), want (%q, %v)",
				tc.in, params[0].Value, params[0].IsSet, tc.wantName, tc.wantNameSet)
		}
		if params[1].Value != tc.wantFile || params[1].IsSet != tc.wantFileSet {
			t.Errorf("ParseParams(%q) filename = (%q, %v), want (%q, %v)",
				tc.in, params[1].Value, params[1].IsSet, tc.wantFile, tc.wantFileSet)
		}
	}
}

func TestAllocs(t *testing.T) {
	if race.Enabled || asan.Enabled || msan.Enabled {
		t.Skip("skipping test in race, asan, and msan modes")
	}
	testenv.SkipIfOptimizationOff(t)
	inputs := []string{
		`text/event-stream; charset=utf-8`,
		`multipart/form-data; boundary="abc123"`,
		`form-data; name="field"; filename="file.txt"`,
	}
	for _, in := range inputs {
		allocs := testing.AllocsPerRun(100, func() {
			_, params, err := mediatype.Parse(in)
			if err != nil {
				t.Fatal(err)
			}
			paramset := []mediatype.Param{
				{Name: "name"},
				{Name: "filename", AllowExt: true},
			}
			if err := mediatype.ParseParams(params, paramset); err != nil {
				t.Fatal(err)
			}
		})
		if allocs != 0 {
			t.Errorf("Parse+ParseParams(%q) allocs = %v, want 0", in, allocs)
		}
	}
}
