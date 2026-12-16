// errorcheck

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package p

type Speaker interface{ Speak() string }

class Box implements Speaker { // ERROR "does not implement Speaker"
	v int
}

class Cat {
	func init() {}
	func init(x int) {} // ERROR "more than one constructor"
	func Meow() { super.Meow() } // ERROR "undefined: super"
}

class Bad {
	func init() int { return 0 } // ERROR "constructor must not have results"
}
