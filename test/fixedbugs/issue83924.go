// run

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"hash/maphash"
	"unique"
)

type S[T any] any

type I[T any] interface{}

func makeS[T any](v S[T]) unique.Handle[S[T]] { return unique.Make(v) }

func makeI[T any](v I[T]) unique.Handle[I[T]] { return unique.Make(v) }

func hashI[T any](seed maphash.Seed, v I[T]) uint64 { return maphash.Comparable(seed, v) }

func main() {
	if makeS[int](1) != makeS[int](1) {
		panic("unique.Make: different handles for equal values")
	}
	if makeI[string]("a").Value() != "a" {
		panic("unique.Make: wrong value")
	}
	seed := maphash.MakeSeed()
	if hashI[int](seed, 1) != hashI[int](seed, 1) {
		panic("maphash.Comparable: different hashes for equal values")
	}
}
