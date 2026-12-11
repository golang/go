// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package utf16_test

import (
	"fmt"
	"unicode/utf16"
)

func ExampleEncode() {
	u := utf16.Encode([]rune("a€😀"))
	fmt.Printf("%#04x\n", u)
	// Output: [0x0061 0x20ac 0xd83d 0xde00]
}

func ExampleDecode() {
	u := []uint16{0x61, 0x20ac, 0xd83d, 0xde00, 0xd800}
	fmt.Printf("%q\n", utf16.Decode(u))
	// Output: ['a' '€' '😀' '�']
}

func ExampleAppendRune() {
	u := []uint16{0x61}
	u = utf16.AppendRune(u, '€')
	u = utf16.AppendRune(u, '😀')
	fmt.Printf("%#04x\n", u)
	// Output: [0x0061 0x20ac 0xd83d 0xde00]
}

func ExampleRuneLen() {
	fmt.Println(utf16.RuneLen('€'))
	fmt.Println(utf16.RuneLen('😀'))
	fmt.Println(utf16.RuneLen(0xd800))
	// Output:
	// 1
	// 2
	// -1
}

func ExampleEncodeRune() {
	r1, r2 := utf16.EncodeRune('😀')
	fmt.Printf("%#x %#x\n", r1, r2)

	r1, r2 = utf16.EncodeRune('€')
	fmt.Printf("%#x %#x\n", r1, r2)
	// Output:
	// 0xd83d 0xde00
	// 0xfffd 0xfffd
}

func ExampleDecodeRune() {
	r := utf16.DecodeRune(0xd83d, 0xde00)
	fmt.Printf("%c\n", r)

	r = utf16.DecodeRune('a', 'b')
	fmt.Printf("%#x\n", r)
	// Output:
	// 😀
	// 0xfffd
}

func ExampleIsSurrogate() {
	fmt.Println(utf16.IsSurrogate(0xd83d))
	fmt.Println(utf16.IsSurrogate(0xde00))
	fmt.Println(utf16.IsSurrogate('a'))
	// Output:
	// true
	// true
	// false
}
