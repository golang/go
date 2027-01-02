// errorcheck -0 -m -l

// Copyright 2027 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package foo

var stringSink string
var stringBytes []byte

func stringAssignLocal() {
	s := "prefix"
	s += string(stringBytes) // ERROR "string\(stringBytes\) does not escape$"
	stringSink = s
}

func stringAssignGlobal() {
	stringSink += string(stringBytes) // ERROR "string\(stringBytes\) does not escape$"
}

func stringAssignMap(m map[string]string) { // ERROR "m does not escape$"
	m["key"] += string(stringBytes) // ERROR "string\(stringBytes\) does not escape$"
}

type namedString string

var namedSink namedString

func stringAssignNamed() {
	namedSink += namedString(stringBytes) // ERROR "namedString\(stringBytes\) does not escape$"
}

func stringAssignPointer(p *string) { // ERROR "p does not escape$"
	*p += string(stringBytes) // ERROR "string\(stringBytes\) does not escape$"
}
