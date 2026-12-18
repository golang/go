// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package tls

import (
	"crypto"
	"crypto/mlkem"
)

type kemPrivateKeyGenerator func() (crypto.Decapsulator, error)
type kemPublicKeyGenerator func(encapsulationKey []byte) (crypto.Encapsulator, error)

func newMLKEMPrivateKey768() (crypto.Decapsulator, error) {
	return mlkem.GenerateKey768()
}

func newMLKEMPublicKey768(encapsulationKey []byte) (crypto.Encapsulator, error) {
	return mlkem.NewEncapsulationKey768(encapsulationKey)
}

func newMLKEMPrivateKey1024() (crypto.Decapsulator, error) {
	return mlkem.GenerateKey1024()
}

func newMLKEMPublicKey1024(encapsulationKey []byte) (crypto.Encapsulator, error) {
	return mlkem.NewEncapsulationKey1024(encapsulationKey)
}
