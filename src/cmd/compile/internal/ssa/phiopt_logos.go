// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ssa

// phioptLogosPass1Bool handles negated-guard boolean Phi diamonds in pass 1:
//
//	if c { x = false } else { x = val }  ->  x = !c && val
//	if c { x = val }   else { x = true } ->  x = !c || val
//
// when val dominates the controlling BlockIf b0.
func phioptLogosPass1Bool(f *Func, b, b0 *Block, v *Value, reverse int, sdom SparseTree) bool {
	if !logosO2Enabled() {
		return false
	}
	c := b0.Controls[0]
	aTrue := v.Args[reverse]
	aFalse := v.Args[1-reverse]

	if aTrue.Op == OpConstBool && aTrue.AuxInt == 0 && sdom.IsAncestorEq(aFalse.Block, b0) {
		notC := b.NewValue1(v.Pos, OpNot, c.Type, c)
		v.reset(OpAndB)
		v.SetArgs2(notC, aFalse)
		if f.pass.debug > 0 {
			f.Warnl(b.Pos, "converted OpPhi to %v", v.Op)
		}
		return true
	}
	if aFalse.Op == OpConstBool && aFalse.AuxInt == 1 && sdom.IsAncestorEq(aTrue.Block, b0) {
		notC := b.NewValue1(v.Pos, OpNot, c.Type, c)
		v.reset(OpOrB)
		v.SetArgs2(notC, aTrue)
		if f.pass.debug > 0 {
			f.Warnl(b.Pos, "converted OpPhi to %v", v.Op)
		}
		return true
	}
	return false
}

// phioptLogosStrengthen generalizes pass 2 of phiopt at -O=2 and -O=3 across
// 2-predecessor join blocks dominated by a single-condition BlockIf (such as
// diamonds whose arms contain bounds checks, stores, or calls):
//   - resolves the dominating (b0, reverse) pair once per join block and
//     converts every eligible OpPhi in b.Values rather than stopping after the
//     first converted Phi;
//   - folds integer 0/1 Phis via phioptint across non-empty diamonds;
//   - folds guarded boolean AndB/OrB Phis (Phi(true, val), Phi(false, val),
//     Phi(val, false), Phi(val, true), and control-equality Phis) whenever val
//     dominates b0.
func phioptLogosStrengthen(f *Func, sdom SparseTree) bool {
	if !logosO2Enabled() {
		return false
	}
	var lca *lcaRange
	for _, b := range f.Blocks {
		if len(b.Preds) != 2 || len(b.Values) == 0 {
			continue
		}
		hasPhi := false
		for _, v := range b.Values {
			if v.Op == OpPhi && (v.Type.IsBoolean() || v.Type.IsInteger()) {
				hasPhi = true
				break
			}
		}
		if !hasPhi {
			continue
		}

		pb0 := b.Preds[0].b
		pb1 := b.Preds[1].b
		var b0 *Block
		var reverse int
		if pb0.Kind == BlockIf && pb0 == sdom.Parent(b) {
			ei := b.Preds[0].i
			sb1 := pb0.Succs[1-ei].b
			if len(sb1.Preds) == 1 && sdom.IsAncestorEq(sb1, pb1) {
				b0, reverse = pb0, ei
			}
		} else if pb1.Kind == BlockIf && pb1 == sdom.Parent(b) {
			ei := b.Preds[1].i
			sb0 := pb1.Succs[1-ei].b
			if len(sb0.Preds) == 1 && sdom.IsAncestorEq(sb0, pb0) {
				b0, reverse = pb1, 1-ei
			}
		} else {
			if lca == nil {
				lca = makeLCArange(f)
			}
			cand := lca.find(pb0, pb1)
			if cand.Kind == BlockIf {
				sb0 := cand.Succs[0].b
				sb1 := cand.Succs[1].b
				if len(sb0.Preds) == 1 && len(sb1.Preds) == 1 {
					if sdom.IsAncestorEq(sb0, pb0) && sdom.IsAncestorEq(sb1, pb1) {
						b0, reverse = cand, 0
					} else if sdom.IsAncestorEq(sb1, pb0) && sdom.IsAncestorEq(sb0, pb1) {
						b0, reverse = cand, 1
					}
				}
			}
		}
		if b0 == nil {
			continue
		}

		c := b0.Controls[0]
		for _, v := range b.Values {
			if v.Op != OpPhi {
				continue
			}
			if v.Type.IsInteger() {
				phioptint(v, b0, reverse)
				continue
			}
			if !v.Type.IsBoolean() {
				continue
			}

			aTrue := v.Args[reverse]
			aFalse := v.Args[1-reverse]
			if aTrue.Op == OpConstBool && aFalse.Op == OpConstBool {
				if aTrue.AuxInt != aFalse.AuxInt {
					convertPhi(b0, v, reverse)
				}
				continue
			}
			if aTrue.Op == OpConstBool && sdom.IsAncestorEq(aFalse.Block, b0) {
				if aTrue.AuxInt == 1 {
					v.reset(OpOrB)
					v.SetArgs2(c, aFalse)
				} else {
					notC := b.NewValue1(v.Pos, OpNot, c.Type, c)
					v.reset(OpAndB)
					v.SetArgs2(notC, aFalse)
				}
				if f.pass.debug > 0 {
					f.Warnl(b.Pos, "converted OpPhi to %v", v.Op)
				}
				continue
			}
			if aFalse.Op == OpConstBool && sdom.IsAncestorEq(aTrue.Block, b0) {
				if aFalse.AuxInt == 0 {
					v.reset(OpAndB)
					v.SetArgs2(c, aTrue)
				} else {
					notC := b.NewValue1(v.Pos, OpNot, c.Type, c)
					v.reset(OpOrB)
					v.SetArgs2(notC, aTrue)
				}
				if f.pass.debug > 0 {
					f.Warnl(b.Pos, "converted OpPhi to %v", v.Op)
				}
				continue
			}
			if aFalse == c && sdom.IsAncestorEq(aTrue.Block, b0) {
				v.reset(OpAndB)
				v.SetArgs2(c, aTrue)
				if f.pass.debug > 0 {
					f.Warnl(b.Pos, "converted OpPhi to %v", v.Op)
				}
				continue
			}
			if aTrue == c && sdom.IsAncestorEq(aFalse.Block, b0) {
				v.reset(OpOrB)
				v.SetArgs2(c, aFalse)
				if f.pass.debug > 0 {
					f.Warnl(b.Pos, "converted OpPhi to %v", v.Op)
				}
				continue
			}
		}
	}
	return true
}
