// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package json

import "testing"

func TestStringTagUnmarshalNumber(t *testing.T) {
	for _, tt := range []struct {
		input string
		want  Number
		ok    bool
	}{
		{`"12"`, "12", true},
		{`"\"-1.2e3\""`, "-1.2e3", true},
		{`"\"\\u0031\\u0032\""`, "12", true},
		{`"null"`, "7", true},
		{`"\"01\""`, "7", false},
		{`"\"12\"x"`, "7", false},
		{`12`, "7", false},
	} {
		v := struct {
			F Number `json:",string"`
		}{"7"}
		err := Unmarshal([]byte(`{"F":`+tt.input+`}`), &v)
		if (err == nil) != tt.ok || v.F != tt.want {
			t.Errorf("input %s: got %q, %v; want %q, success %v", tt.input, v.F, err, tt.want, tt.ok)
		}
	}
	var plain Number
	if err := Unmarshal([]byte(`"\"12\""`), &plain); err == nil {
		t.Error("accepted doubly quoted number without string tag")
	}
}

func TestStringTagUnmarshalText(t *testing.T) {
	v := struct {
		F textUnmarshalerString `json:",string"`
	}{}
	for _, tt := range []struct{ input, want string }{
		{`{"F":"\"FOO\""}`, "foo"},
		{`{"F":"null"}`, "foo"},
		{`{"F":"\"\\ud800\""}`, "\ufffd"},
	} {
		if err := Unmarshal([]byte(tt.input), &v); err != nil || string(v.F) != tt.want {
			t.Errorf("input %s: got %q, %v; want %q", tt.input, v.F, err, tt.want)
		}
	}
	if err := Unmarshal([]byte(`{"F":"FOO"}`), &v); err == nil {
		t.Error("accepted unquoted inner text")
	}
}
