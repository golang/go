// Copyright 2022 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ecdsa

import (
	"crypto/elliptic"
	"crypto/internal/fips140/bigmod"
	"crypto/internal/fips140only"
	"crypto/sha512"
	"errors"
	"io"
	"math/big"
	"math/rand/v2"

	"golang.org/x/crypto/cryptobyte"
	"golang.org/x/crypto/cryptobyte/asn1"
)

// This file contains a math/big implementation of ECDSA that is only used for
// deprecated custom curves.

func generateLegacy(c elliptic.Curve, rand io.Reader) (*PrivateKey, error) {
	if fips140only.Enforced() {
		return nil, errors.New("crypto/ecdsa: use of custom curves is not allowed in FIPS 140-only mode")
	}

	k, err := randFieldElement(c, rand)
	if err != nil {
		return nil, err
	}

	priv := new(PrivateKey)
	priv.PublicKey.Curve = c
	priv.D = k
	priv.PublicKey.X, priv.PublicKey.Y = c.ScalarBaseMult(k.Bytes())
	return priv, nil
}

// hashToInt converts a hash value to an integer. Per FIPS 186-4, Section 6.4,
// we use the left-most bits of the hash to match the bit-length of the order of
// the curve. This also performs Step 5 of SEC 1, Version 2.0, Section 4.1.3.
func hashToInt(hash []byte, c elliptic.Curve) *big.Int {
	orderBits := c.Params().N.BitLen()
	orderBytes := (orderBits + 7) / 8
	if len(hash) > orderBytes {
		hash = hash[:orderBytes]
	}

	ret := new(big.Int).SetBytes(hash)
	excess := len(hash)*8 - orderBits
	if excess > 0 {
		ret.Rsh(ret, uint(excess))
	}
	return ret
}

var errZeroParam = errors.New("zero parameter")

// Sign signs a hash (which should be the result of hashing a larger message)
// using the private key, priv. If the hash is longer than the bit-length of the
// private key's curve order, the hash will be truncated to that length. It
// returns the signature as a pair of integers. Most applications should use
// [SignASN1] instead of dealing directly with r, s.
//
// The signature is randomized. Since Go 1.26, a secure source of random bytes
// is always used, and the Reader is ignored unless GODEBUG=cryptocustomrand=1
// is set. This setting will be removed in a future Go release. Instead, use
// [testing/cryptotest.SetGlobalRandom].
func Sign(rand io.Reader, priv *PrivateKey, hash []byte) (r, s *big.Int, err error) {
	sig, err := SignASN1(rand, priv, hash)
	if err != nil {
		return nil, nil, err
	}

	r, s = new(big.Int), new(big.Int)
	var inner cryptobyte.String
	input := cryptobyte.String(sig)
	if !input.ReadASN1(&inner, asn1.SEQUENCE) ||
		!input.Empty() ||
		!inner.ReadASN1Integer(r) ||
		!inner.ReadASN1Integer(s) ||
		!inner.Empty() {
		return nil, nil, errors.New("invalid ASN.1 from SignASN1")
	}
	return r, s, nil
}

func signLegacy(priv *PrivateKey, csprng io.Reader, hash []byte) (sig []byte, err error) {
	if fips140only.Enforced() {
		return nil, errors.New("crypto/ecdsa: use of custom curves is not allowed in FIPS 140-only mode")
	}

	c := priv.Curve

	// SEC 1, Version 2.0, Section 4.1.3
	N := c.Params().N
	if N.Sign() == 0 {
		return nil, errZeroParam
	}
	orderBytes := (N.BitLen() + 7) / 8

	// Derive a domain-separated hedged seed from CSPRNG entropy, private key,
	// and message hash using SHA-512 instead of modulo-32 XOR folding.
	var randEntropy [32]byte
	if _, err := io.ReadFull(csprng, randEntropy[:]); err != nil {
		return nil, err
	}
	h := sha512.New()
	h.Write([]byte("go-ecdsa-legacy-hedge-v1"))
	h.Write(randEntropy[:])
	if priv.D.Sign() >= 0 && priv.D.BitLen() <= orderBytes*8 {
		privBytes := make([]byte, orderBytes)
		priv.D.FillBytes(privBytes)
		h.Write(privBytes)
		clear(privBytes)
	} else {
		h.Write(priv.D.Bytes())
	}
	h.Write(hash)
	digest := h.Sum(nil)
	var seed [32]byte
	copy(seed[:], digest[:32])
	clear(digest)
	clear(randEntropy[:])
	csprng = rand.NewChaCha8(seed)
	clear(seed[:])

	// Precompute constant-time Fermat exponent N-2 for odd prime group orders
	// to avoid variable-time math/big.Int.ModInverse on the secret nonce k.
	var modN *bigmod.Modulus
	var nMinus2 []byte
	if N.BitLen() > 2 && N.Bit(0) == 1 && N.ProbablyPrime(20) {
		if m, err := bigmod.NewModulus(N.Bytes()); err == nil {
			if two, err := bigmod.NewNat().SetBytes([]byte{2}, m); err == nil {
				modN = m
				nMinus2 = bigmod.NewNat().ExpandFor(m).Sub(two, m).Bytes(m)
			}
		}
	}

	kBuf := make([]byte, orderBytes)
	defer clear(kBuf)

	var k, kInv, r, s *big.Int
	for {
		for {
			k, err = randFieldElement(c, csprng)
			if err != nil {
				return nil, err
			}
			k.FillBytes(kBuf)

			if modN != nil {
				kNat, err := bigmod.NewNat().SetBytes(kBuf, modN)
				if err != nil {
					return nil, err
				}
				kInvNat := bigmod.NewNat().Exp(kNat, nMinus2, modN)
				kInv = new(big.Int).SetBytes(kInvNat.Bytes(modN))
			} else {
				// Fallback for non-prime/even test curves: multiplicatively blind k
				// before calling variable-time ModInverse.
				b, err := randFieldElement(c, csprng)
				if err != nil {
					return nil, err
				}
				bk := new(big.Int).Mul(k, b)
				bk.Mod(bk, N)
				bkInv := new(big.Int).ModInverse(bk, N)
				if bkInv == nil {
					continue
				}
				kInv = bkInv.Mul(bkInv, b)
				kInv.Mod(kInv, N)
			}

			// Pass fixed-length zero-padded scalar bytes to avoid Minerva-style
			// leading-zero length leaks in custom curve ScalarBaseMult routines.
			r, _ = c.ScalarBaseMult(kBuf)
			r.Mod(r, N)
			if r.Sign() != 0 {
				break
			}
		}

		e := hashToInt(hash, c)
		s = new(big.Int).Mul(priv.D, r)
		s.Add(s, e)
		s.Mul(s, kInv)
		s.Mod(s, N) // N != 0
		if s.Sign() != 0 {
			break
		}
	}

	return encodeSignature(r.Bytes(), s.Bytes())
}

// Verify verifies the signature in r, s of hash using the public key, pub. Its
// return value records whether the signature is valid. Most applications should
// use VerifyASN1 instead of dealing directly with r, s.
//
// The inputs are not considered confidential, and may leak through timing side
// channels, or if an attacker has control of part of the inputs.
func Verify(pub *PublicKey, hash []byte, r, s *big.Int) bool {
	if r.Sign() <= 0 || s.Sign() <= 0 {
		return false
	}
	sig, err := encodeSignature(r.Bytes(), s.Bytes())
	if err != nil {
		return false
	}
	return VerifyASN1(pub, hash, sig)
}

func verifyLegacy(pub *PublicKey, hash []byte, sig []byte) bool {
	if fips140only.Enforced() {
		panic("crypto/ecdsa: use of custom curves is not allowed in FIPS 140-only mode")
	}

	rBytes, sBytes, err := parseSignature(sig)
	if err != nil {
		return false
	}
	r, s := new(big.Int).SetBytes(rBytes), new(big.Int).SetBytes(sBytes)

	c := pub.Curve
	N := c.Params().N

	if r.Sign() <= 0 || s.Sign() <= 0 {
		return false
	}
	if r.Cmp(N) >= 0 || s.Cmp(N) >= 0 {
		return false
	}

	// SEC 1, Version 2.0, Section 4.1.4
	e := hashToInt(hash, c)
	w := new(big.Int).ModInverse(s, N)

	u1 := e.Mul(e, w)
	u1.Mod(u1, N)
	u2 := w.Mul(r, w)
	u2.Mod(u2, N)

	x1, y1 := c.ScalarBaseMult(u1.Bytes())
	x2, y2 := c.ScalarMult(pub.X, pub.Y, u2.Bytes())
	x, y := c.Add(x1, y1, x2, y2)

	if x.Sign() == 0 && y.Sign() == 0 {
		return false
	}
	x.Mod(x, N)
	return x.Cmp(r) == 0
}

var one = new(big.Int).SetInt64(1)

// randFieldElement returns a random element of the order of the given
// curve using the procedure given in FIPS 186-4, Appendix B.5.2.
func randFieldElement(c elliptic.Curve, rand io.Reader) (k *big.Int, err error) {
	for {
		N := c.Params().N
		b := make([]byte, (N.BitLen()+7)/8)
		if _, err = io.ReadFull(rand, b); err != nil {
			return
		}
		if excess := len(b)*8 - N.BitLen(); excess > 0 {
			b[0] >>= excess
		}
		k = new(big.Int).SetBytes(b)
		if k.Sign() != 0 && k.Cmp(N) < 0 {
			return
		}
	}
}
