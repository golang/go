// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package wasm

import (
	"bytes"
	"cmd/internal/obj"
	"cmd/internal/objabi"
	"cmd/link/internal/ld"
	"cmd/link/internal/loader"
	"cmd/link/internal/sym"
	"cmp"
	"encoding/binary"
	"fmt"
	"slices"
	"strings"
	"unicode/utf8"
)

var (
	wasmCallPrefix  = []byte{0x23, 0x00, 0x41, 0x08, 0x6b, 0x24, 0x00, 0x23, 0x00, 0x42}
	wasmStoreCall   = []byte{0x37, 0x03, 0x00, 0x41, 0x00, 0x10}
	wasmMsGuard     = []byte{0x23, 0x00, 0x23, 0x02, 0xa7, 0x28, 0x02, 0x10, 0x4d, 0x04, 0x40}
	wasmNilGuard    = []byte{0x50, 0x04, 0x40}
	wasmNoresSuffix = []byte{0x04, 0x40, 0x00, 0x0b}
	wasmIndSuffix   = []byte{0x37, 0x03, 0x00, 0x42, 0x10, 0x88, 0xa7, 0x21, 0x00, 0x41, 0x00, 0x20, 0x00, 0x11, 0x00, 0x00}
)

type irFunc struct {
	name    string
	typ     uint32
	chunks  [][]byte // len(chunks) == len(targets) + 1
	targets []int    // logical index into allIR
}

type nonZeroReloc struct {
	off int32
	typ objabi.RelocType
	sym loader.Sym
	add int64
}

func collectNonZeroRelocs(relocs loader.Relocs) []nonZeroReloc {
	out := make([]nonZeroReloc, 0, relocs.Count())
	for ri := 0; ri < relocs.Count(); ri++ {
		r := relocs.At(ri)
		if r.Siz() == 0 {
			continue
		}
		out = append(out, nonZeroReloc{
			off: r.Off(),
			typ: r.Type(),
			sym: r.Sym(),
			add: r.Add(),
		})
	}
	return out
}

func isWasmWordOrDot(b byte) bool {
	return b == '.' || b == '_' || ('0' <= b && b <= '9') || ('A' <= b && b <= 'Z') || ('a' <= b && b <= 'z')
}

// sanitizeWasmFuncName matches nameRegexp.ReplaceAllString(s, "_") (`[^\w.]`)
// without invoking the regexp engine, returning s directly with zero allocations
// when every byte already belongs to `[0-9A-Za-z_.]`.
func sanitizeWasmFuncName(s string) string {
	i := 0
	for i < len(s) && isWasmWordOrDot(s[i]) {
		i++
	}
	if i == len(s) {
		return s
	}
	var b strings.Builder
	b.Grow(len(s))
	b.WriteString(s[:i])
	for j := i; j < len(s); {
		c := s[j]
		if c < utf8.RuneSelf {
			if isWasmWordOrDot(c) {
				b.WriteByte(c)
			} else {
				b.WriteByte('_')
			}
			j++
			continue
		}
		_, width := utf8.DecodeRuneInString(s[j:])
		b.WriteByte('_')
		j += width
	}
	return b.String()
}

func decodeUlebAt(b []byte, pos int) (val uint64, next int, ok bool) {
	shift := uint(0)
	for pos < len(b) && shift < 64 {
		c := b[pos]
		pos++
		val |= uint64(c&0x7f) << shift
		if c&0x80 == 0 {
			return val, pos, true
		}
		shift += 7
	}
	return 0, pos, false
}

func decodeSlebAt(b []byte, pos int) (val int64, next int, ok bool) {
	shift := uint(0)
	for pos < len(b) && shift < 64 {
		c := b[pos]
		pos++
		val |= int64(c&0x7f) << shift
		shift += 7
		if c&0x80 == 0 {
			if shift < 64 && c&0x40 != 0 {
				val |= -(int64(1) << shift)
			}
			return val, pos, true
		}
	}
	return 0, pos, false
}

// parseWasmInstStarts walks a Go-assembled Wasm function body from its local
// declarations header to the closing 0x0b and returns the exact instruction
// start bitmap plus ordered instruction start offsets. Returns nil on any
// unrecognized encoding.
func parseWasmInstStarts(P []byte, rels []nonZeroReloc) ([]bool, []int32) {
	isStart, starts, ok := parseWasmInstStartsInto(P, rels, nil, nil)
	if !ok {
		return nil, nil
	}
	return isStart, starts
}

func parseWasmInstStartsInto(P []byte, rels []nonZeroReloc, isStartBuf []bool, startsBuf []int32) ([]bool, []int32, bool) {
	if len(P) < 2 || P[len(P)-1] != 0x0b {
		return isStartBuf, startsBuf[:0], false
	}
	orderedRels := rels
	for i := 1; i < len(rels); i++ {
		if rels[i].off < rels[i-1].off {
			orderedRels = slices.Clone(rels)
			slices.SortStableFunc(orderedRels, func(a, b nonZeroReloc) int {
				return cmp.Compare(a.off, b.off)
			})
			break
		}
	}

	nDecls, pos, ok := decodeUlebAt(P, 0)
	if !ok {
		return isStartBuf, startsBuf[:0], false
	}
	for i := uint64(0); i < nDecls; i++ {
		_, pos, ok = decodeUlebAt(P, pos)
		if !ok || pos >= len(P) {
			return isStartBuf, startsBuf[:0], false
		}
		pos++ // valtype
	}

	var isStart []bool
	if cap(isStartBuf) < len(P) {
		isStart = make([]bool, len(P))
	} else {
		isStart = isStartBuf[:len(P)]
		clear(isStart)
	}
	var starts []int32
	if cap(startsBuf) < len(P)/2 {
		starts = make([]int32, 0, len(P)/2)
	} else {
		starts = startsBuf[:0]
	}

	relIdx := 0
	relTypeAt := func(off int32) (objabi.RelocType, bool) {
		for relIdx < len(orderedRels) && orderedRels[relIdx].off < off {
			relIdx++
		}
		found := false
		var typ objabi.RelocType
		for relIdx < len(orderedRels) && orderedRels[relIdx].off == off {
			typ = orderedRels[relIdx].typ
			found = true
			relIdx++
		}
		return typ, found
	}

	for pos < len(P) {
		isStart[pos] = true
		starts = append(starts, int32(pos))
		op := P[pos]
		pos++
		switch {
		case op == 0x02 || op == 0x03 || op == 0x04: // block, loop, if
			if pos >= len(P) {
				return isStart, starts[:0], false
			}
			pos++
		case op == 0x0c || op == 0x0d || (op >= 0x20 && op <= 0x24): // br, br_if, local/global
			_, pos, ok = decodeUlebAt(P, pos)
			if !ok {
				return isStart, starts[:0], false
			}
		case op == 0x0e: // br_table
			cnt, p2, ok2 := decodeUlebAt(P, pos)
			if !ok2 {
				return isStart, starts[:0], false
			}
			pos = p2
			for k := uint64(0); k <= cnt; k++ {
				_, pos, ok = decodeUlebAt(P, pos)
				if !ok {
					return isStart, starts[:0], false
				}
			}
		case op == 0x10: // call
			if rt, has := relTypeAt(int32(pos)); has && (rt == objabi.R_CALL || rt == objabi.R_WASMIMPORT) {
				// 0 bytes in P before relocation expansion
			} else {
				_, pos, ok = decodeUlebAt(P, pos)
				if !ok {
					return isStart, starts[:0], false
				}
			}
		case op == 0x11: // call_indirect
			_, pos, ok = decodeUlebAt(P, pos)
			if !ok || pos >= len(P) {
				return isStart, starts[:0], false
			}
			pos++ // tableidx
		case op >= 0x28 && op <= 0x3e: // scalar load/store
			_, pos, ok = decodeUlebAt(P, pos)
			if !ok {
				return isStart, starts[:0], false
			}
			_, pos, ok = decodeUlebAt(P, pos)
			if !ok {
				return isStart, starts[:0], false
			}
		case op == 0x3f || op == 0x40: // memory.size, memory.grow
			if pos >= len(P) {
				return isStart, starts[:0], false
			}
			pos++
		case op == 0x41 || op == 0x42: // i32.const, i64.const
			if rt, has := relTypeAt(int32(pos)); has && (rt == objabi.R_ADDR || rt == objabi.R_WASMADDR32) {
				// 0 bytes in P before relocation expansion
			} else {
				_, pos, ok = decodeSlebAt(P, pos)
				if !ok {
					return isStart, starts[:0], false
				}
			}
		case op == 0x43: // f32.const
			pos += 4
			if pos > len(P) {
				return isStart, starts[:0], false
			}
		case op == 0x44: // f64.const
			pos += 8
			if pos > len(P) {
				return isStart, starts[:0], false
			}
		case op == 0xfc:
			sub, p2, ok2 := decodeUlebAt(P, pos)
			if !ok2 {
				return isStart, starts[:0], false
			}
			pos = p2
			switch {
			case sub <= 7:
			case sub == 10: // memory.copy
				pos += 2
			case sub == 11: // memory.fill
				pos++
			default:
				return isStart, starts[:0], false
			}
			if pos > len(P) {
				return isStart, starts[:0], false
			}
		case op == 0xfd:
			sub, p2, ok2 := decodeUlebAt(P, pos)
			if !ok2 {
				return isStart, starts[:0], false
			}
			pos = p2
			switch {
			case sub <= 11 || sub == 92 || sub == 93: // v128 load/store
				_, pos, ok = decodeUlebAt(P, pos)
				if !ok {
					return isStart, starts[:0], false
				}
				_, pos, ok = decodeUlebAt(P, pos)
				if !ok {
					return isStart, starts[:0], false
				}
			case sub >= 84 && sub <= 91: // v128 load/store lane
				_, pos, ok = decodeUlebAt(P, pos)
				if !ok {
					return isStart, starts[:0], false
				}
				_, pos, ok = decodeUlebAt(P, pos)
				if !ok || pos >= len(P) {
					return isStart, starts[:0], false
				}
				pos++
			case sub == 12 || sub == 13: // v128.const, i8x16.shuffle
				pos += 16
			case sub >= 21 && sub <= 34: // extract/replace lane
				_, pos, ok = decodeUlebAt(P, pos)
				if !ok {
					return isStart, starts[:0], false
				}
			}
			if pos > len(P) {
				return isStart, starts[:0], false
			}
		case op == 0x00 || op == 0x01 || op == 0x05 || op == 0x0b || op == 0x0f || op == 0x1a || op == 0x1b || (op >= 0x45 && op <= 0xc4):
			// 0 immediates
		default:
			return isStart, starts[:0], false
		}
	}
	if pos != len(P) {
		return isStart, starts[:0], false
	}
	return isStart, starts, true
}

// argStorePush describes one pure `[global.get 0; <push i64>; i64.store 3 <off>]`
// sequence verified on exact instruction boundaries.
type argStorePush struct {
	startOff int32
	endOff   int32
	spOff    int // 0 or 8
	pushRaw  []byte
	hasReloc bool
	relIdx   int
}

// matchPrevArgStore checks if an exact 3-instruction `[23 00; <pure i64 push>; 37 03 (00|08)]`
// ends at targetEnd and uses at most rels[maxRelIdx] (if any).
func matchPrevArgStore(P []byte, isStart []bool, starts []int32, endIdxInStarts int, rels []nonZeroReloc, prevRelIdx int) (argStorePush, int, int, bool) {
	if endIdxInStarts < 3 {
		return argStorePush{}, endIdxInStarts, prevRelIdx, false
	}
	iStore := starts[endIdxInStarts-1]
	iPush := starts[endIdxInStarts-2]
	iGetSP := starts[endIdxInStarts-3]
	targetEnd := starts[endIdxInStarts]

	// Verify iGetSP is `23 00` (global.get 0) with no reloc in [iGetSP, iPush)
	if iPush-iGetSP != 2 || P[iGetSP] != 0x23 || P[iGetSP+1] != 0x00 {
		return argStorePush{}, endIdxInStarts, prevRelIdx, false
	}
	// Verify iStore is `37 03 00` or `37 03 08` with no reloc in (iStore, targetEnd)
	if targetEnd-iStore != 3 || P[iStore] != 0x37 || P[iStore+1] != 0x03 || (P[iStore+2] != 0x00 && P[iStore+2] != 0x08 && P[iStore+2] != 0x10 && P[iStore+2] != 0x18) {
		return argStorePush{}, endIdxInStarts, prevRelIdx, false
	}
	// Check relocations overlapping [iGetSP, targetEnd)
	hasRel := false
	usedRel := -1
	if prevRelIdx >= 0 && rels[prevRelIdx].off > iGetSP && rels[prevRelIdx].off <= targetEnd {
		// Only allowed relocation is a single R_ADDR right at iPush+1 for `0x42 [R_ADDR]`
		if rels[prevRelIdx].typ != objabi.R_ADDR || rels[prevRelIdx].off != iPush+1 || iStore-iPush != 1 || P[iPush] != 0x42 {
			return argStorePush{}, endIdxInStarts, prevRelIdx, false
		}
		if prevRelIdx-1 >= 0 && rels[prevRelIdx-1].off > iGetSP {
			return argStorePush{}, endIdxInStarts, prevRelIdx, false
		}
		hasRel = true
		usedRel = prevRelIdx
	} else {
		// Validate pure non-reloc i64 push at [iPush, iStore)
		op := P[iPush]
		switch op {
		case 0x20: // local.get <idx> (idx != 0 because local 0 is i32 PC_B)
			v, nxt, ok := decodeUlebAt(P, int(iPush)+1)
			if !ok || nxt != int(iStore) || v == 0 {
				return argStorePush{}, endIdxInStarts, prevRelIdx, false
			}
		case 0x42: // i64.const <sleb>
			_, nxt, ok := decodeSlebAt(P, int(iPush)+1)
			if !ok || nxt != int(iStore) {
				return argStorePush{}, endIdxInStarts, prevRelIdx, false
			}
		case 0x23: // global.get 1..6 (all i64 globals)
			v, nxt, ok := decodeUlebAt(P, int(iPush)+1)
			if !ok || nxt != int(iStore) || v < 1 || v > 6 {
				return argStorePush{}, endIdxInStarts, prevRelIdx, false
			}
		default:
			return argStorePush{}, endIdxInStarts, prevRelIdx, false
		}
	}

	nextPrevRel := prevRelIdx
	if hasRel {
		nextPrevRel--
	}
	return argStorePush{
		startOff: iGetSP,
		endOff:   targetEnd,
		spOff:    int(P[iStore+2]),
		pushRaw:  P[iPush:iStore],
		hasReloc: hasRel,
		relIdx:   usedRel,
	}, endIdxInStarts - 3, nextPrevRel, true
}

func emitArgPush(w *bytes.Buffer, ldr *loader.Loader, a argStorePush, rels []nonZeroReloc) {
	w.Write(a.pushRaw)
	if a.hasReloc {
		r := rels[a.relIdx]
		writeSleb128(w, ldr.SymValue(r.sym)+r.add)
	}
}

func buildAndOptimizeWasmFuncs(
	ctxt *ld.Link,
	ldr *loader.Loader,
	types *[]*wasmFuncType,
	hostImports []*wasmFunc,
	hostImportMap map[loader.Sym]int64,
) (codeFns []*wasmFunc, elemFuncIdx []uint32, buildid []byte) {
	numReal := len(ctxt.Textp)
	numImports := len(hostImports)
	keepNames := !*ld.FlagS

	if stackSwitch {
		fns := make([]*wasmFunc, numReal)
		elemIdx := make([]uint32, numReal)
		var wfn bytes.Buffer
		for i, fn := range ctxt.Textp {
			wfn.Reset()
			rawName := ldr.SymName(fn)
			if rawName == "go:buildid" {
				writeUleb128(&wfn, 0)
				writeI32Const(&wfn, 0)
				wfn.WriteByte(0x0b)
				buildid = ldr.Data(fn)
			} else {
				relocs := ldr.Relocs(fn)
				P := ldr.Data(fn)
				off := int32(0)
				for ri := 0; ri < relocs.Count(); ri++ {
					r := relocs.At(ri)
					if r.Siz() == 0 {
						continue
					}
					wfn.Write(P[off:r.Off()])
					off = r.Off()
					rs := r.Sym()
					switch r.Type() {
					case objabi.R_ADDR:
						writeSleb128(&wfn, ldr.SymValue(rs)+r.Add())
					case objabi.R_WASMADDR32:
						addr := ldr.SymValue(rs) + r.Add()
						if ldr.SymType(rs).IsText() || addr < -1<<31 || addr > 1<<31-1 {
							ldr.Errorf(fn, "R_WASMADDR32 target %s+%d (%#x) out of 32-bit data range", ldr.SymName(rs), r.Add(), addr)
							continue
						}
						writeSleb128(&wfn, addr)
					case objabi.R_CALL:
						writeUleb128(&wfn, uint64(int64(numImports)+ldr.SymValue(rs)>>16-funcValueOffset))
					case objabi.R_WASMIMPORT:
						writeUleb128(&wfn, uint64(hostImportMap[rs]))
					default:
						ldr.Errorf(fn, "bad reloc type %d (%s)", r.Type(), sym.RelocName(ctxt.Arch, r.Type()))
					}
				}
				wfn.Write(P[off:])
			}
			typ := resolveWasmFuncType(ldr, fn, types)
			var name string
			if keepNames {
				name = sanitizeWasmFuncName(rawName)
			}
			fns[i] = &wasmFunc{Name: name, Type: typ, Code: bytes.Clone(wfn.Bytes())}
			elemIdx[i] = uint32(numImports + i)
		}
		return fns, elemIdx, buildid
	}

	fnTypes := make([]uint32, numReal)
	symToIdx := make(map[loader.Sym]int, numReal)
	for i, fn := range ctxt.Textp {
		fnTypes[i] = resolveWasmFuncType(ldr, fn, types)
		symToIdx[fn] = i
	}

	morestackNoCtxtSym := ldr.Lookup("runtime.morestack_noctxt", 0)
	morestackCtxtSym := ldr.Lookup("runtime.morestack", 0)
	sigpanicSym := ldr.Lookup("runtime.sigpanic", int(obj.ABIInternal))
	if sigpanicSym == 0 {
		sigpanicSym = ldr.Lookup("runtime.sigpanic", 0)
	}

	type sitePlan struct {
		kind         siteKind
		tgtIdx       int
		startOff     int32
		endOff       int32
		addrRelIdx   int
		consumedNext bool
		nArgs        int // 0..4 consecutive 8-byte SP slots starting at 0(SP)
		args         [4]argStorePush
	}

	type retPlan struct {
		startOff int32
		endOff   int32
		spDelta  int32
	}

	allRelocs := make([][]nonZeroReloc, numReal)
	fnSites := make([][]sitePlan, numReal)
	fnRets := make([][]retPlan, numReal)

	var directCnt [5]map[int]int
	for k := range directCnt {
		directCnt[k] = make(map[int]int)
	}
	noresCnt := make(map[int]int)
	retCnt := make(map[int32]int)
	msNoCtxtCnt := 0
	msCtxtCnt := 0
	nilCnt := 0
	indCnt := 0

	var isStartScratch []bool
	var startsScratch []int32

	for i, fn := range ctxt.Textp {
		if ldr.SymName(fn) == "go:buildid" {
			continue
		}
		P := ldr.Data(fn)
		rels := collectNonZeroRelocs(ldr.Relocs(fn))
		allRelocs[i] = rels

		var parseOK bool
		isStartScratch, startsScratch, parseOK = parseWasmInstStartsInto(P, rels, isStartScratch, startsScratch)
		var isStart []bool
		var starts []int32
		if parseOK {
			isStart = isStartScratch
			starts = startsScratch
		}

		var sites []sitePlan
		minAllowedOff := int32(0)
		minAllowedRel := 0

		for ri := 0; ri < len(rels); ri++ {
			if ri < minAllowedRel {
				continue
			}
			kind, tgtIdx, sOff, eOff, consumed := classifySite(P, rels, ri, symToIdx, fnTypes, morestackNoCtxtSym, morestackCtxtSym, sigpanicSym)
			if kind == siteNone || sOff < minAllowedOff || (isStart != nil && !isStart[sOff]) {
				continue
			}
			sp := sitePlan{
				kind:         kind,
				tgtIdx:       tgtIdx,
				startOff:     sOff,
				endOff:       eOff,
				addrRelIdx:   ri,
				consumedNext: consumed,
			}

			// Attempt 1..4-arg fusion on standard direct calls when instruction starts are verified.
			if kind == siteDirectCall && isStart != nil {
				if sIdx, ok := slices.BinarySearch(starts, sOff); ok {
					var rev [4]argStorePush
					nRev := 0
					curSIdx := sIdx
					curRel := ri - 1
					for nRev < 4 {
						a, nxtSIdx, nxtRel, okA := matchPrevArgStore(P, isStart, starts, curSIdx, rels, curRel)
						if !okA || a.startOff < minAllowedOff || (a.hasReloc && a.relIdx < minAllowedRel) {
							break
						}
						rev[nRev] = a
						nRev++
						curSIdx = nxtSIdx
						curRel = nxtRel
					}
					for k := nRev; k >= 1; k-- {
						mask := 0
						for j := 0; j < k; j++ {
							slot := rev[j].spOff / 8
							if slot >= 0 && slot < k {
								mask |= 1 << slot
							}
						}
						if mask == (1<<k)-1 {
							sp.nArgs = k
							sp.startOff = rev[k-1].startOff
							for j := 0; j < k; j++ {
								sp.args[rev[j].spOff/8] = rev[j]
							}
							break
						}
					}
				}
			}

			sites = append(sites, sp)
			minAllowedOff = sp.endOff
			if consumed {
				ri++
			}
			minAllowedRel = ri + 1

			switch sp.kind {
			case siteMsNoCtxt:
				msNoCtxtCnt++
			case siteMsCtxt:
				msCtxtCnt++
			case siteNilCheck:
				nilCnt++
			case siteDirectNoresume:
				noresCnt[sp.tgtIdx]++
			case siteDirectCall:
				directCnt[sp.nArgs][sp.tgtIdx]++
			case siteIndirectCall:
				indCnt++
			}
		}
		fnSites[i] = sites

		// Collect verified return-0 epilogues (`23 00; 41 <sleb N>; 6a; 24 00; 41 00; 0f`) outside outlined sites.
		if isStart != nil && len(starts) >= 6 {
			var rets []retPlan
			sitePtr := 0
			relPtr := 0
			for si := 0; si+5 < len(starts); si++ {
				s0 := starts[si]
				s1 := starts[si+1]
				s2 := starts[si+2]
				s3 := starts[si+3]
				s4 := starts[si+4]
				s5 := starts[si+5]
				var e5 int32
				if si+6 < len(starts) {
					e5 = starts[si+6]
				} else {
					e5 = int32(len(P))
				}
				if s1-s0 != 2 || P[s0] != 0x23 || P[s0+1] != 0x00 || P[s1] != 0x41 {
					continue
				}
				if e5-s2 != 6 || P[s2] != 0x6a || P[s3] != 0x24 || P[s3+1] != 0x00 || P[s4] != 0x41 || P[s4+1] != 0x00 || P[s5] != 0x0f {
					continue
				}
				delta, nxt, ok := decodeSlebAt(P, int(s1)+1)
				if !ok || nxt != int(s2) || delta <= 0 || delta > 1<<20 {
					continue
				}
				for sitePtr < len(sites) && sites[sitePtr].endOff <= s0 {
					sitePtr++
				}
				if sitePtr < len(sites) && sites[sitePtr].startOff < e5 {
					continue
				}
				for relPtr < len(rels) && rels[relPtr].off <= s0 {
					relPtr++
				}
				if relPtr < len(rels) && rels[relPtr].off <= e5 {
					continue
				}
				rets = append(rets, retPlan{startOff: s0, endOff: e5, spDelta: int32(delta)})
				retCnt[int32(delta)]++
				si += 5
			}
			fnRets[i] = rets
		}
	}

	var helpers []*irFunc
	addHelper := func(name string, sig *wasmFuncType, chunks [][]byte, targets []int) int {
		if !keepNames {
			name = ""
		}
		id := numReal + len(helpers)
		helpers = append(helpers, &irFunc{
			name:    name,
			typ:     lookupType(sig, types),
			chunks:  chunks,
			targets: targets,
		})
		return id
	}

	sigVoidToI32 := &wasmFuncType{Params: []byte{}, Results: []byte{I32}}
	sigI64ToI32 := &wasmFuncType{Params: []byte{I64}, Results: []byte{I32}}
	sigI64ToVoid := &wasmFuncType{Params: []byte{I64}, Results: []byte{}}
	sig2I64ToI32 := &wasmFuncType{Params: []byte{I64, I64}, Results: []byte{I32}}
	sigI32I64ToVoid := &wasmFuncType{Params: []byte{I32, I64}, Results: []byte{}}
	dedicatedSig := [5]*wasmFuncType{
		{Params: []byte{I64}, Results: []byte{I32}},
		{Params: []byte{I64, I64}, Results: []byte{I32}},
		{Params: []byte{I64, I64, I64}, Results: []byte{I32}},
		{Params: []byte{I64, I64, I64, I64}, Results: []byte{I32}},
		{Params: []byte{I64, I64, I64, I64, I64}, Results: []byte{I32}},
	}
	elemSig := [5]*wasmFuncType{
		{Params: []byte{I32, I64}, Results: []byte{I32}},
		{Params: []byte{I64, I32, I64}, Results: []byte{I32}},
		{Params: []byte{I64, I64, I32, I64}, Results: []byte{I32}},
		{Params: []byte{I64, I64, I64, I32, I64}, Results: []byte{I32}},
		{Params: []byte{I64, I64, I64, I64, I32, I64}, Results: []byte{I32}},
	}

	msNoCtxtHelper := -1
	if msNoCtxtCnt >= 3 {
		if tIdx, ok := symToIdx[morestackNoCtxtSym]; ok && fnTypes[tIdx] == 0 {
			msNoCtxtHelper = addHelper("logos.check_morestack_noctxt", sigI64ToI32, [][]byte{
				{0x00, 0x23, 0x00, 0x23, 0x02, 0xa7, 0x28, 0x02, 0x10, 0x4d, 0x04, 0x7f, 0x23, 0x00, 0x41, 0x08, 0x6b, 0x24, 0x00, 0x23, 0x00, 0x20, 0x00, 0x37, 0x03, 0x00, 0x41, 0x00, 0x10},
				{0x05, 0x41, 0x00, 0x0b, 0x0b},
			}, []int{tIdx})
		}
	}
	msCtxtHelper := -1
	if msCtxtCnt >= 3 {
		if tIdx, ok := symToIdx[morestackCtxtSym]; ok && fnTypes[tIdx] == 0 {
			msCtxtHelper = addHelper("logos.check_morestack", sigI64ToI32, [][]byte{
				{0x00, 0x23, 0x00, 0x23, 0x02, 0xa7, 0x28, 0x02, 0x10, 0x4d, 0x04, 0x7f, 0x23, 0x00, 0x41, 0x08, 0x6b, 0x24, 0x00, 0x23, 0x00, 0x20, 0x00, 0x37, 0x03, 0x00, 0x41, 0x00, 0x10},
				{0x05, 0x41, 0x00, 0x0b, 0x0b},
			}, []int{tIdx})
		}
	}
	nilHelper := -1
	if nilCnt >= 3 {
		if tIdx, ok := symToIdx[sigpanicSym]; ok && fnTypes[tIdx] == 0 {
			nilHelper = addHelper("logos.check_nil", sig2I64ToI32, [][]byte{
				{0x00, 0x20, 0x00, 0x50, 0x04, 0x7f, 0x23, 0x00, 0x41, 0x08, 0x6b, 0x24, 0x00, 0x23, 0x00, 0x20, 0x01, 0x37, 0x03, 0x00, 0x41, 0x00, 0x10},
				{0x05, 0x41, 0x00, 0x0b, 0x0b},
			}, []int{tIdx})
		}
	}
	indHelper := -1
	if indCnt >= 2 {
		indHelper = addHelper("logos.call_indirect", sig2I64ToI32, [][]byte{
			{0x00, 0x23, 0x00, 0x41, 0x08, 0x6b, 0x24, 0x00, 0x23, 0x00, 0x20, 0x01, 0x37, 0x03, 0x00, 0x41, 0x00, 0x20, 0x00, 0x42, 0x10, 0x88, 0xa7, 0x11, 0x00, 0x00, 0x0b},
		}, nil)
	}

	dedThresh := [5]int{7, 8, 10, 12, 14}
	var lowDirect [5]int
	lowNr := 0
	for tIdx := 0; tIdx < numReal; tIdx++ {
		for k := 0; k < 5; k++ {
			if c := directCnt[k][tIdx]; c > 0 && c < dedThresh[k] {
				lowDirect[k] += c
			}
		}
		if c := noresCnt[tIdx]; c > 0 && c < 7 {
			lowNr += c
		}
	}

	callElemHelpers := [5]int{-1, -1, -1, -1, -1}
	for k := 0; k < 5; k++ {
		if lowDirect[k] >= 3 {
			b := new(bytes.Buffer)
			b.WriteByte(0x00) // 0 locals
			for j := 0; j < k; j++ {
				b.Write([]byte{0x23, 0x00, 0x20, byte(j), 0x37, 0x03, byte(j * 8)})
			}
			b.Write([]byte{0x23, 0x00, 0x41, 0x08, 0x6b, 0x24, 0x00})
			b.Write([]byte{0x23, 0x00, 0x20, byte(k + 1), 0x37, 0x03, 0x00})
			b.Write([]byte{0x41, 0x00, 0x20, byte(k), 0x11, 0x00, 0x00, 0x0b})
			callElemHelpers[k] = addHelper(fmt.Sprintf("logos.call%d_elem", k), elemSig[k], [][]byte{b.Bytes()}, nil)
		}
	}
	callNrElemHelper := -1
	if lowNr >= 2 {
		callNrElemHelper = addHelper("logos.callnr_elem", sigI32I64ToVoid, [][]byte{
			{0x00, 0x23, 0x00, 0x41, 0x08, 0x6b, 0x24, 0x00, 0x23, 0x00, 0x20, 0x01, 0x37, 0x03, 0x00, 0x41, 0x00, 0x20, 0x00, 0x11, 0x00, 0x00, 0x04, 0x40, 0x00, 0x0b, 0x0b},
		}, nil)
	}

	noresHelper := make(map[int]int)
	var directHelpers [5]map[int]int
	for k := range directHelpers {
		directHelpers[k] = make(map[int]int)
	}
	for tIdx := 0; tIdx < numReal; tIdx++ {
		if noresCnt[tIdx] >= 7 {
			noresHelper[tIdx] = addHelper(fmt.Sprintf("logos.callnr_%d", tIdx), sigI64ToVoid, [][]byte{
				{0x00, 0x23, 0x00, 0x41, 0x08, 0x6b, 0x24, 0x00, 0x23, 0x00, 0x20, 0x00, 0x37, 0x03, 0x00, 0x41, 0x00, 0x10},
				{0x04, 0x40, 0x00, 0x0b, 0x0b},
			}, []int{tIdx})
		}
		for k := 0; k < 5; k++ {
			if directCnt[k][tIdx] >= dedThresh[k] {
				b := new(bytes.Buffer)
				b.WriteByte(0x00)
				for j := 0; j < k; j++ {
					b.Write([]byte{0x23, 0x00, 0x20, byte(j), 0x37, 0x03, byte(j * 8)})
				}
				b.Write([]byte{0x23, 0x00, 0x41, 0x08, 0x6b, 0x24, 0x00})
				b.Write([]byte{0x23, 0x00, 0x20, byte(k), 0x37, 0x03, 0x00, 0x41, 0x00, 0x10})
				directHelpers[k][tIdx] = addHelper(fmt.Sprintf("logos.call%d_%d", k, tIdx), dedicatedSig[k], [][]byte{b.Bytes(), {0x0b}}, []int{tIdx})
			}
		}
	}

	// Deterministic order for return-0 epilogue helpers (`SP += delta; return 0`).
	retHelper := make(map[int32]int)
	for delta := int32(8); delta <= 4096; delta += 8 {
		if retCnt[delta] >= 4 {
			rb := new(bytes.Buffer)
			rb.Write([]byte{0x00, 0x23, 0x00})
			writeI32Const(rb, delta)
			rb.Write([]byte{0x6a, 0x24, 0x00, 0x41, 0x00, 0x0b})
			retHelper[delta] = addHelper(fmt.Sprintf("logos.ret0_%d", delta), sigVoidToI32, [][]byte{rb.Bytes()}, nil)
		}
	}

	// Pass 2: emit allIR using sites, rets, and remaining relocations in monotonic offset order.
	allIR := make([]*irFunc, numReal+len(helpers))
	var cur bytes.Buffer
	for i, fn := range ctxt.Textp {
		rawName := ldr.SymName(fn)
		var name string
		if keepNames {
			name = sanitizeWasmFuncName(rawName)
		}
		if rawName == "go:buildid" {
			wfn := new(bytes.Buffer)
			writeUleb128(wfn, 0)
			writeI32Const(wfn, 0)
			wfn.WriteByte(0x0b)
			buildid = ldr.Data(fn)
			allIR[i] = &irFunc{name: name, typ: fnTypes[i], chunks: [][]byte{wfn.Bytes()}}
			continue
		}

		P := ldr.Data(fn)
		rels := allRelocs[i]
		sites := fnSites[i]
		rets := fnRets[i]

		estTargets := len(sites) + len(rets) + 1
		chunkArena := make([]byte, 0, len(P)+16)
		var chunks [][]byte
		var targets []int
		if estTargets > 1 {
			chunks = make([][]byte, 0, estTargets+1)
			targets = make([]int, 0, estTargets)
		}
		flushChunk := func() {
			start := len(chunkArena)
			chunkArena = append(chunkArena, cur.Bytes()...)
			end := len(chunkArena)
			chunks = append(chunks, chunkArena[start:end:end])
			cur.Reset()
		}

		cur.Reset()
		off := int32(0)
		si := 0
		rti := 0
		ri := 0

		emitPlainRelocsUpTo := func(limit int32) {
			for ri < len(rels) && rels[ri].off <= limit {
				r := rels[ri]
				if r.off < off {
					ri++
					continue
				}
				cur.Write(P[off:r.off])
				off = r.off
				switch r.typ {
				case objabi.R_ADDR:
					writeSleb128(&cur, ldr.SymValue(r.sym)+r.add)
				case objabi.R_WASMADDR32:
					addr := ldr.SymValue(r.sym) + r.add
					if ldr.SymType(r.sym).IsText() || addr < -1<<31 || addr > 1<<31-1 {
						ldr.Errorf(fn, "R_WASMADDR32 target %s+%d (%#x) out of 32-bit data range", ldr.SymName(r.sym), r.add, addr)
					} else {
						writeSleb128(&cur, addr)
					}
				case objabi.R_CALL:
					tIdx := int(ldr.SymValue(r.sym)>>16 - funcValueOffset)
					flushChunk()
					targets = append(targets, tIdx)
				case objabi.R_WASMIMPORT:
					writeUleb128(&cur, uint64(hostImportMap[r.sym]))
				default:
					ldr.Errorf(fn, "bad reloc type %d (%s)", r.typ, sym.RelocName(ctxt.Arch, r.typ))
				}
				ri++
			}
		}

		for si < len(sites) || rti < len(rets) {
			takeRet := false
			if rti < len(rets) {
				if si >= len(sites) || rets[rti].startOff < sites[si].startOff {
					takeRet = true
				}
			}
			if takeRet {
				rp := rets[rti]
				rti++
				hIdx, ok := retHelper[rp.spDelta]
				if !ok {
					continue
				}
				emitPlainRelocsUpTo(rp.startOff)
				cur.Write(P[off:rp.startOff])
				cur.WriteByte(0x10) // call $ret0_N
				flushChunk()
				targets = append(targets, hIdx)
				cur.WriteByte(0x0f) // return
				off = rp.endOff
				continue
			}

			sp := sites[si]
			si++
			emitPlainRelocsUpTo(sp.startOff)

			rAddr := rels[sp.addrRelIdx]
			emitted := false
			switch sp.kind {
			case siteMsNoCtxt:
				if msNoCtxtHelper >= 0 {
					depth, _, _ := decodeUlebAt(P, int(rels[sp.addrRelIdx+1].off)+1)
					cur.Write(P[off:sp.startOff])
					cur.WriteByte(0x42)
					writeSleb128(&cur, ldr.SymValue(rAddr.sym)+rAddr.add)
					cur.WriteByte(0x10)
					flushChunk()
					targets = append(targets, msNoCtxtHelper)
					cur.WriteByte(0x0d)
					writeUleb128(&cur, depth-1)
					emitted = true
				}
			case siteMsCtxt:
				if msCtxtHelper >= 0 {
					depth, _, _ := decodeUlebAt(P, int(rels[sp.addrRelIdx+1].off)+1)
					cur.Write(P[off:sp.startOff])
					cur.WriteByte(0x42)
					writeSleb128(&cur, ldr.SymValue(rAddr.sym)+rAddr.add)
					cur.WriteByte(0x10)
					flushChunk()
					targets = append(targets, msCtxtHelper)
					cur.WriteByte(0x0d)
					writeUleb128(&cur, depth-1)
					emitted = true
				}
			case siteNilCheck:
				if nilHelper >= 0 {
					depth, _, _ := decodeUlebAt(P, int(rels[sp.addrRelIdx+1].off)+1)
					cur.Write(P[off:sp.startOff])
					cur.WriteByte(0x42)
					writeSleb128(&cur, ldr.SymValue(rAddr.sym)+rAddr.add)
					cur.WriteByte(0x10)
					flushChunk()
					targets = append(targets, nilHelper)
					cur.WriteByte(0x0d)
					writeUleb128(&cur, depth-1)
					emitted = true
				}
			case siteDirectNoresume:
				if hIdx, ok := noresHelper[sp.tgtIdx]; ok {
					cur.Write(P[off:sp.startOff])
					cur.WriteByte(0x42)
					writeSleb128(&cur, ldr.SymValue(rAddr.sym)+rAddr.add)
					cur.WriteByte(0x10)
					flushChunk()
					targets = append(targets, hIdx)
					emitted = true
				} else if callNrElemHelper >= 0 {
					cur.Write(P[off:sp.startOff])
					writeI32Const(&cur, int32(funcValueOffset+sp.tgtIdx))
					cur.WriteByte(0x42)
					writeSleb128(&cur, ldr.SymValue(rAddr.sym)+rAddr.add)
					cur.WriteByte(0x10)
					flushChunk()
					targets = append(targets, callNrElemHelper)
					emitted = true
				}
			case siteDirectCall:
				k := sp.nArgs
				if hIdx, ok := directHelpers[k][sp.tgtIdx]; ok {
					cur.Write(P[off:sp.startOff])
					for j := 0; j < k; j++ {
						emitArgPush(&cur, ldr, sp.args[j], rels)
					}
					cur.WriteByte(0x42)
					writeSleb128(&cur, ldr.SymValue(rAddr.sym)+rAddr.add)
					cur.WriteByte(0x10)
					flushChunk()
					targets = append(targets, hIdx)
					emitted = true
				} else if eHelper := callElemHelpers[k]; eHelper >= 0 {
					cur.Write(P[off:sp.startOff])
					for j := 0; j < k; j++ {
						emitArgPush(&cur, ldr, sp.args[j], rels)
					}
					writeI32Const(&cur, int32(funcValueOffset+sp.tgtIdx))
					cur.WriteByte(0x42)
					writeSleb128(&cur, ldr.SymValue(rAddr.sym)+rAddr.add)
					cur.WriteByte(0x10)
					flushChunk()
					targets = append(targets, eHelper)
					emitted = true
				}
			case siteIndirectCall:
				if indHelper >= 0 {
					cur.Write(P[off:sp.startOff])
					cur.WriteByte(0x42)
					writeSleb128(&cur, ldr.SymValue(rAddr.sym)+rAddr.add)
					cur.WriteByte(0x10)
					flushChunk()
					targets = append(targets, indHelper)
					emitted = true
				}
			}

			if emitted {
				off = sp.endOff
				endRel := sp.addrRelIdx
				if sp.consumedNext {
					endRel++
				}
				if ri <= endRel {
					ri = endRel + 1
				}
			}
		}

		emitPlainRelocsUpTo(int32(len(P)))
		cur.Write(P[off:])
		if len(chunks) == 0 {
			chunks = [][]byte{bytes.Clone(cur.Bytes())}
		} else {
			flushChunk()
		}
		allIR[i] = &irFunc{name: name, typ: fnTypes[i], chunks: chunks, targets: targets}
	}
	for i, h := range helpers {
		allIR[numReal+i] = h
	}

	// Pass 3: multi-pass Identical Code Folding (ICF) over allIR.
	totalIR := len(allIR)
	canon := make([]int, totalIR)
	nextCanon := make([]int, totalIR)
	for i := range canon {
		canon[i] = i
	}
	var keyBuf bytes.Buffer
	var hdr [4]byte
	seen := make(map[string]int, totalIR)
	for iter := 0; iter < 3; iter++ {
		clear(seen)
		uniqueCnt := 0
		for i, fn := range allIR {
			keyBuf.Reset()
			binary.LittleEndian.PutUint32(hdr[:], fn.typ)
			keyBuf.Write(hdr[:])
			for k, t := range fn.targets {
				keyBuf.Write(fn.chunks[k])
				writeUleb128(&keyBuf, uint64(numImports+canon[t]))
			}
			keyBuf.Write(fn.chunks[len(fn.targets)])
			kb := keyBuf.Bytes()
			if cIdx, ok := seen[string(kb)]; ok {
				nextCanon[i] = cIdx
			} else {
				cIdx = uniqueCnt
				uniqueCnt++
				seen[string(kb)] = cIdx
				nextCanon[i] = cIdx
			}
		}
		changed := false
		for i := range canon {
			if canon[i] != nextCanon[i] {
				changed = true
				break
			}
		}
		canon, nextCanon = nextCanon, canon
		if !changed {
			break
		}
	}

	numUnique := 0
	for _, c := range canon {
		if c+1 > numUnique {
			numUnique = c + 1
		}
	}
	codeFns = make([]*wasmFunc, numUnique)
	var body bytes.Buffer
	for i, fn := range allIR {
		cIdx := canon[i]
		if codeFns[cIdx] != nil {
			continue
		}
		body.Reset()
		for k, t := range fn.targets {
			body.Write(fn.chunks[k])
			writeUleb128(&body, uint64(numImports+canon[t]))
		}
		body.Write(fn.chunks[len(fn.targets)])
		codeFns[cIdx] = &wasmFunc{
			Name: fn.name,
			Type: fn.typ,
			Code: bytes.Clone(body.Bytes()),
		}
	}

	elemFuncIdx = make([]uint32, numReal)
	for i := 0; i < numReal; i++ {
		elemFuncIdx[i] = uint32(numImports + canon[i])
	}
	return codeFns, elemFuncIdx, buildid
}

func resolveWasmFuncType(ldr *loader.Loader, fn loader.Sym, types *[]*wasmFuncType) uint32 {
	typ := uint32(0)
	if sig, ok := wasmFuncTypes[ldr.SymName(fn)]; ok {
		typ = lookupType(sig, types)
	}
	if s := ldr.WasmTypeSym(fn); s != 0 {
		var o obj.WasmFuncType
		o.Read(ldr.Data(s))
		t := &wasmFuncType{
			Params:  fieldsToTypes(o.Params),
			Results: fieldsToTypes(o.Results),
		}
		typ = lookupType(t, types)
	}
	return typ
}

type siteKind uint8

const (
	siteNone siteKind = iota
	siteMsNoCtxt
	siteMsCtxt
	siteNilCheck
	siteDirectNoresume
	siteDirectCall
	siteIndirectCall
)

func classifySite(
	P []byte,
	rels []nonZeroReloc,
	ri int,
	symToIdx map[loader.Sym]int,
	fnTypes []uint32,
	msNoCtxtSym, msCtxtSym, sigpanicSym loader.Sym,
) (kind siteKind, tgtIdx int, startOff, endOff int32, consumedNext bool) {
	rAddr := rels[ri]
	if rAddr.typ != objabi.R_ADDR {
		return siteNone, -1, 0, 0, false
	}
	prevRelEnd := int32(0)
	if ri > 0 {
		prevRelEnd = rels[ri-1].off
	}
	prefStart := rAddr.off - int32(len(wasmCallPrefix))
	if prefStart < prevRelEnd || !bytes.Equal(P[prefStart:rAddr.off], wasmCallPrefix) {
		return siteNone, -1, 0, 0, false
	}

	if ri+1 < len(rels) {
		rCall := rels[ri+1]
		if rCall.typ == objabi.R_CALL && rCall.off == rAddr.off+int32(len(wasmStoreCall)) && bytes.Equal(P[rAddr.off:rCall.off], wasmStoreCall) {
			tIdx, ok := symToIdx[rCall.sym]
			if !ok || fnTypes[tIdx] != 0 {
				return siteNone, -1, 0, 0, false
			}
			nextRelOff := int32(len(P))
			if ri+2 < len(rels) {
				nextRelOff = rels[ri+2].off
			}

			if ri == 0 && (rCall.sym == msNoCtxtSym || rCall.sym == msCtxtSym) {
				msStart := prefStart - int32(len(wasmMsGuard))
				if msStart >= 0 && bytes.Equal(P[msStart:prefStart], wasmMsGuard) {
					if int(rCall.off) < len(P) && P[rCall.off] == 0x0d {
						depth, pEnd, ok := decodeUlebAt(P, int(rCall.off)+1)
						if ok && depth >= 1 && pEnd < len(P) && P[pEnd] == 0x0b && int32(pEnd+1) <= nextRelOff {
							if rCall.sym == msNoCtxtSym {
								return siteMsNoCtxt, tIdx, msStart, int32(pEnd + 1), true
							}
							return siteMsCtxt, tIdx, msStart, int32(pEnd + 1), true
						}
					}
				}
			}

			if rCall.sym == sigpanicSym {
				nilStart := prefStart - int32(len(wasmNilGuard))
				if nilStart >= prevRelEnd && bytes.Equal(P[nilStart:prefStart], wasmNilGuard) {
					if int(rCall.off) < len(P) && P[rCall.off] == 0x0d {
						depth, pEnd, ok := decodeUlebAt(P, int(rCall.off)+1)
						if ok && depth >= 1 && pEnd < len(P) && P[pEnd] == 0x0b && int32(pEnd+1) <= nextRelOff {
							return siteNilCheck, tIdx, nilStart, int32(pEnd + 1), true
						}
					}
				}
			}

			noresEnd := rCall.off + int32(len(wasmNoresSuffix))
			if noresEnd <= nextRelOff && int(noresEnd) <= len(P) && bytes.Equal(P[rCall.off:noresEnd], wasmNoresSuffix) {
				return siteDirectNoresume, tIdx, prefStart, noresEnd, true
			}

			return siteDirectCall, tIdx, prefStart, rCall.off, true
		}
	}

	nextRelOff := int32(len(P))
	if ri+1 < len(rels) {
		nextRelOff = rels[ri+1].off
	}
	indEnd := rAddr.off + int32(len(wasmIndSuffix))
	if indEnd <= nextRelOff && int(indEnd) <= len(P) && bytes.Equal(P[rAddr.off:indEnd], wasmIndSuffix) {
		return siteIndirectCall, -1, prefStart, indEnd, false
	}

	return siteNone, -1, 0, 0, false
}
