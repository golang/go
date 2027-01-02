// run

// Copyright 2027 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Check that m[k] op= r doesn't insert k into the map if the operation
// panics because of the value of r.

package main

func mustPanic(name string, f func(m map[int]int)) {
	m := map[int]int{1: 1}
	defer func() {
		if recover() == nil {
			panic(name + ": did not panic")
		}
		if len(m) != 1 || m[1] != 1 {
			panic(name + ": map was modified")
		}
	}()
	f(m)
}

//go:noinline
func lsh[T int8 | int64](m map[int]int, k int, n T) { m[k] <<= n }

//go:noinline
func rsh[T int8 | int64](m map[int]int, k int, n T) { m[k] >>= n }

//go:noinline
func div(m map[int]int, k, n int) { m[k] /= n }

//go:noinline
func mod(m map[int]int, k, n int) { m[k] %= n }

func main() {
	mustPanic("<<= int8", func(m map[int]int) { lsh(m, 2, int8(-1)) })
	mustPanic("<<= int64", func(m map[int]int) { lsh(m, 2, int64(-1)) })
	mustPanic(">>= int8", func(m map[int]int) { rsh(m, 2, int8(-1)) })
	mustPanic(">>= int64", func(m map[int]int) { rsh(m, 2, int64(-1)) })
	mustPanic("/=", func(m map[int]int) { div(m, 2, 0) })
	mustPanic("%=", func(m map[int]int) { mod(m, 2, 0) })

	m := map[int]int{1: 6}
	lsh(m, 1, int8(3))
	if m[1] != 48 {
		panic("wrong result of <<=")
	}
	rsh(m, 1, int64(2))
	if m[1] != 12 {
		panic("wrong result of >>=")
	}
	lsh(m, 2, int64(0))
	if v, ok := m[2]; !ok || v != 0 {
		panic("<<= did not insert the key")
	}
}
