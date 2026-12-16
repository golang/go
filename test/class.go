// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Test class declarations (desugared by the parser).

package main

import "fmt"

type Speaker interface{ Speak() string }

class Animal implements Speaker, fmt.Stringer {
	Name string
	Age  int

	func init(name string, age int) {
		this.Name = name
		this.Age = age
	}

	func Speak() string  { return this.Name + " speaks" }
	func String() string { return fmt.Sprintf("%s(%d)", this.Name, this.Age) }
	func Birthday()      { this.Age++ }
}

class Dog extends Animal implements Speaker {
	Breed string

	func init(name, breed string) {
		this.Animal = *NewAnimal(name, 1)
		this.Breed = breed
		if breed == "" {
			this.Breed = "mutt"
			return
		}
	}

	func Speak() string { return super.Speak() + " woof" }

	// A method may declare its own local named super.
	func Shadow() int {
		super := 7
		return super
	}
}

class Stack[K comparable, V any] {
	keys []K
	vals []V

	func Push(k K, v V) {
		this.keys = append(this.keys, k)
		this.vals = append(this.vals, v)
	}
	func Len() int { return len(this.keys) }
}

class counter {
	n int
	func init() { this.n = 10 }
	func Inc() int { this.n++; return this.n }
}

func check(got, want any) {
	if got != want {
		panic(fmt.Sprintf("got %v, want %v", got, want))
	}
}

func main() {
	class := 1 // still an identifier
	_ = class

	a := NewAnimal("cat", 3)
	d := NewDog("rex", "")
	var s Speaker = d
	check(a.Speak(), "cat speaks")
	check(s.Speak(), "rex speaks woof")
	check(d.Breed, "mutt")
	d.Birthday()
	check(d.String(), "rex(2)")
	check(d.Shadow(), 7)

	st := &Stack[string, int]{}
	st.Push("a", 1)
	check(st.Len(), 1)

	check(newCounter().Inc(), 11)
}
