// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package contraire

// Config defines the set of probabilities that Contraire will use while
// generating an AST.
type Config struct {
	// Limits the maximum depth of type expressions. This is crucial for
	// type expressions with a >1 branching factor to prevent infinite
	// recursion (probabilistically).
	TypeExprMaxDepth int

	ConstDeclMaxCount int // [1, N]
	TypeDeclMaxCount  int // [1, N]

	// Binary outcomes, each <= 100.
	PTypeIsAlias int

	// Each group below must sum to 100.
	PConstName         int
	PConstLtrl         int
	PConstUnsafeSizeof int

	PTypeName int
	PTypeLtrl int

	PTypeMap     int
	PTypeBasic   int
	PTypeArray   int
	PTypeSlice   int
	PTypePointer int
}

// cfg is a reasonable default config.
var cfg = &Config{
	TypeExprMaxDepth: 2,

	ConstDeclMaxCount: 4,
	TypeDeclMaxCount:  4,

	PTypeIsAlias: 20,

	PConstName:         40,
	PConstLtrl:         40,
	PConstUnsafeSizeof: 20,

	PTypeName: 50,
	PTypeLtrl: 50,

	PTypeMap:     20,
	PTypeBasic:   20,
	PTypeArray:   20,
	PTypeSlice:   20,
	PTypePointer: 20,
}
