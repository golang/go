// errorcheck -0 -m -l

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Verify escape analysis self-assignment filtering in multi-value assignments:
// side-effect-free idioms (field/pointer/nested/closure/addrtaken swaps, etc.)
// remain ignored, while assignments containing side effects do not suppress escape.

package p

type holder struct {
	buf  []*int
	buf2 []*int
}

type outer struct {
	h holder
}

type sliceHeap []*int

type myHeap struct {
	items []*int
}

type entry struct {
	x int
}

type entryPair struct {
	cur, prev entry
}

var (
	global holder
	sink   any
)

// Struct-field slice swap (sort.Interface.Swap idiom).
func (h *myHeap) Swap(i, j int) { // ERROR "h does not escape$"
	h.items[i], h.items[j] = h.items[j], h.items[i] // ERROR "ignoring self-assignment"
}

// Pointer-to-slice swap (container/heap idiom).
func (h *sliceHeap) Swap(i, j int) { // ERROR "h does not escape$"
	(*h)[i], (*h)[j] = (*h)[j], (*h)[i] // ERROR "ignoring self-assignment"
}

// Nested struct field swap.
func nestedSwap(o *outer) { // ERROR "o does not escape$"
	o.h.buf, o.h.buf2 = o.h.buf2, o.h.buf // ERROR "ignoring self-assignment"
}

// Addrtaken slice swap.
func addrtakenSwap(items []*int) { // ERROR "items does not escape$"
	p := &items
	_ = p
	items[0], items[1] = items[1], items[0] // ERROR "ignoring self-assignment"
}

// Non-inlined closure slice swap (sort.Slice idiom).
//
//go:noinline
func runSwap(f func(int, int)) { // ERROR "f does not escape$"
	f(0, 1)
}

func closureSwap(items []*int) { // ERROR "items does not escape$"
	runSwap(func(i, j int) { // ERROR "func literal does not escape$"
		items[i], items[j] = items[j], items[i] // ERROR "ignoring self-assignment"
	})
}

// Pure RHS expressions (comparison, address-of, min, struct literal) alongside self-assign.
func pureRHS(b *holder, n int) (bool, *int, int) { // ERROR "b does not escape$"
	var x int // ERROR "moved to heap: x$"
	var ok bool
	var p *int
	b.buf, ok = b.buf[1:], len(b.buf) > 1    // ERROR "ignoring self-assignment"
	b.buf, p = b.buf[1:], &x                 // ERROR "ignoring self-assignment"
	b.buf, n = b.buf[:n], min(n, cap(b.buf)) // ERROR "ignoring self-assignment"
	return ok, p, n
}

func structLitShift(e *entryPair) { // ERROR "e does not escape$"
	e.cur, e.prev = entry{x: 1}, e.cur // ERROR "ignoring self-assignment"
}

// Side-effect-free base reassignment in multi-assignment is still safe.
func safeReassignBase(b *holder) { // ERROR "b does not escape$"
	b, b.buf = &global, b.buf[:] // ERROR "ignoring self-assignment"
	_ = b
}

//go:noinline
func sideEffect() int {
	return 0
}

//go:noinline
func sideEffect2() (int, int) {
	return 0, 1
}

// Multi-assignments with side effects must NOT ignore self-assignment.
func unsafeRHS(b *holder) { // ERROR "leaking param content: b$"
	var dummy int
	b.buf, dummy = b.buf[:], sideEffect()
	_ = dummy
}

func unsafeNewExpr(b *holder) { // ERROR "leaking param content: b$"
	var dummy int
	b.buf, dummy = b.buf[:], *new(sideEffect())
	_ = dummy
}

func unsafeMinMulti(b *holder) { // ERROR "leaking param content: b$"
	var dummy int
	b.buf, dummy = b.buf[:], min(sideEffect2())
	_ = dummy
}

func unsafeSecondSliceBound(b *holder) { // ERROR "leaking param content: b$"
	b.buf, b.buf2 = b.buf[:], b.buf2[:sideEffect()]
}

func unsafeLHSIndex(b *holder, arr *[2]int) { // ERROR "leaking param content: b$" "arr does not escape$"
	b.buf, arr[sideEffect()] = b.buf[:], 0
}

// Single-value OINDEX self-assignments with side effects hidden in Node.Init
// must also NOT ignore self-assignment.
func unsafeSingleIndexNewExpr(h *myHeap) { // ERROR "leaking param content: h$"
	h.items[*new(sideEffect())] = h.items[1]
}

func unsafeSingleIndexMinMulti(h *myHeap) { // ERROR "leaking param content: h$"
	h.items[min(sideEffect2())] = h.items[1]
}
