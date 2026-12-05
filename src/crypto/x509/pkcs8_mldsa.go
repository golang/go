// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build !fips140v1.0

package x509

import (
	"crypto/internal/fips140/mldsa"
	publicmldsa "crypto/mldsa"
	"crypto/subtle"
)

// mldsaExpandedKeySize returns the size of the FIPS 204 semi-expanded private
// key encoding for params, or zero if params are unknown.
func mldsaExpandedKeySize(params publicmldsa.Parameters) int {
	switch params {
	case publicmldsa.MLDSA44():
		return 2560
	case publicmldsa.MLDSA65():
		return 4032
	case publicmldsa.MLDSA87():
		return 4896
	}
	return 0
}

// mldsaExpandedKeyMatchesSeed reports whether expandedKey is the FIPS 204
// semi-expanded encoding of the private key derived from seed. This is the
// seed consistency check of RFC 9881, Section 8.2.
func mldsaExpandedKeyMatchesSeed(params publicmldsa.Parameters, seed, expandedKey []byte) bool {
	var k *mldsa.PrivateKey
	var err error
	switch params {
	case publicmldsa.MLDSA44():
		k, err = mldsa.NewPrivateKey44(seed)
	case publicmldsa.MLDSA65():
		k, err = mldsa.NewPrivateKey65(seed)
	case publicmldsa.MLDSA87():
		k, err = mldsa.NewPrivateKey87(seed)
	default:
		return false
	}
	if err != nil {
		return false
	}
	return subtle.ConstantTimeCompare(mldsa.TestingOnlyPrivateKeySemiExpandedBytes(k), expandedKey) == 1
}
