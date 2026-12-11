// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build fips140v1.0

package x509

import "crypto/mldsa"

// The FIPS 140-3 Go Cryptographic Module v1.0.0 does not include ML-DSA, so
// mldsa.NewPrivateKey fails before these are reached.

func mldsaExpandedKeySize(params mldsa.Parameters) int { return 0 }

func mldsaExpandedKeyMatchesSeed(params mldsa.Parameters, seed, expandedKey []byte) bool {
	return false
}
