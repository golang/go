// Copyright 2021 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package fuzz

import (
	"encoding/binary"
	"fmt"
	"math/bits"
)

// ResetCoverage sets all of the counters for each edge of the instrumented
// source code to 0.
func ResetCoverage() {
	cov := coverage()
	clear(cov)
}

// SnapshotCoverage copies the current counter values into coverageSnapshot,
// preserving them for later inspection. SnapshotCoverage also rounds each
// counter down to the nearest power of two. This lets the coordinator store
// multiple values for each counter by OR'ing them together.
func SnapshotCoverage() {
	snapshotCoverageBytes(coverageSnapshot, coverage())
}

// snapshotCoverageBytes rounds each counter down to a power of two,
// writing zero for a zero counter.
func snapshotCoverageBytes(dst, src []byte) {
	for len(src) >= 8 {
		word := binary.LittleEndian.Uint64(src)
		if word != 0 {
			// Set every bit below the top bit of each byte. The masks
			// discard bits shifted in from neighboring bytes.
			word |= (word >> 1) & 0x7f7f7f7f7f7f7f7f
			word |= (word >> 2) & 0x3f3f3f3f3f3f3f3f
			word |= (word >> 4) & 0x0f0f0f0f0f0f0f0f
			// Remove the lower bits. No byte borrows from another because
			// the subtrahend in each byte is at most that byte's value.
			word -= (word >> 1) & 0x7f7f7f7f7f7f7f7f
		}
		binary.LittleEndian.PutUint64(dst, word)
		src, dst = src[8:], dst[8:]
	}
	for i, b := range src {
		dst[i] = pow2Table[b]
	}
}

// diffCoverage returns a set of bits set in snapshot but not in base.
// If there are no new bits set, diffCoverage returns nil.
func diffCoverage(base, snapshot []byte) []byte {
	if len(base) != len(snapshot) {
		panic(fmt.Sprintf("the number of coverage bits changed: before=%d, after=%d", len(base), len(snapshot)))
	}
	found := false
	for i := range snapshot {
		if snapshot[i]&^base[i] != 0 {
			found = true
			break
		}
	}
	if !found {
		return nil
	}
	diff := make([]byte, len(snapshot))
	for i := range diff {
		diff[i] = snapshot[i] &^ base[i]
	}
	return diff
}

// countNewCoverageBits returns the number of bits set in snapshot that are not
// set in base.
func countNewCoverageBits(base, snapshot []byte) int {
	n := 0
	for i := range snapshot {
		n += bits.OnesCount8(snapshot[i] &^ base[i])
	}
	return n
}

// isCoverageSubset returns true if all the base coverage bits are set in
// snapshot.
func isCoverageSubset(base, snapshot []byte) bool {
	for i, v := range base {
		if v&snapshot[i] != v {
			return false
		}
	}
	return true
}

// hasCoverageBit returns true if snapshot has at least one bit set that is
// also set in base.
func hasCoverageBit(base, snapshot []byte) bool {
	for i := range snapshot {
		if snapshot[i]&base[i] != 0 {
			return true
		}
	}
	return false
}

func countBits(cov []byte) int {
	n := 0
	for _, c := range cov {
		n += bits.OnesCount8(c)
	}
	return n
}

var (
	coverageEnabled  = len(coverage()) > 0
	coverageSnapshot = make([]byte, len(coverage()))

	// _counters and _ecounters mark the start and end, respectively, of where
	// the 8-bit coverage counters reside in memory. They're known to cmd/link,
	// which specially assigns their addresses for this purpose.
	_counters, _ecounters [0]byte

	// lookup table for faster power of two rounding
	pow2Table [256]byte
)

func init() {
	for i := range pow2Table {
		b := byte(i)
		b |= b >> 1
		b |= b >> 2
		b |= b >> 4
		b -= b >> 1
		pow2Table[i] = b
	}
}
