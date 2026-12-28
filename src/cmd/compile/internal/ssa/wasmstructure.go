// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ssa

// A WasmOp is the opcode of a Wasm structured control-flow instruction.
type WasmOp uint8

const (
	WasmBlock   WasmOp = iota // block
	WasmLoop                  // loop
	WasmIf                    // if, on the block's condition (or constant false if Never)
	WasmElse                  // else
	WasmEnd                   // end of the innermost block, loop, or if
	WasmBr                    // br Depth
	WasmBrIf                  // br_if Depth, on the block's condition
	WasmBrTable               // br_table Tables[Depth], on the block's control value
)

// A WasmInsn is a structured control-flow instruction to emit.
type WasmInsn struct {
	Op WasmOp
	// Depth is the label index of a WasmBr or WasmBrIf (the number of
	// enclosing blocks, loops, and ifs to skip), or the index into
	// WasmStructure.Tables for a WasmBrTable.
	Depth int32
	// Negate reports whether a WasmIf or WasmBrIf tests the negation of
	// the block's condition.
	Negate bool
	// Never reports whether a WasmIf's condition is constant false (see
	// never in cmd/compile/internal/ssacompile/wasmstructure.go).
	Never bool
}

// A WasmStructure is the structured control flow of a function, produced by
// the "wasm structure" pass for the code generator. The function's blocks are
// in the order in which their code must be emitted.
type WasmStructure struct {
	// Prologue is emitted before the values of the first block.
	Prologue []WasmInsn
	// After[b.ID] is emitted after the values of block b, in place of jumps
	// to its successors; a BlockRet emits its return before After[b.ID].
	After [][]WasmInsn
	// Tables holds the target label-index slices for WasmBrTable instructions.
	Tables [][]uint64
}
