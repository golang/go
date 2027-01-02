// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build goexperiment.simdstable && (amd64 || wasm || wasm32 || arm64)

package bridge

func (x Float32s) ToArch() any {
	return nil
}

func (x Float64s) ToArch() any {
	return nil
}

func (x Int16s) ToArch() any {
	return nil
}

func (x Int32s) ToArch() any {
	return nil
}

func (x Int64s) ToArch() any {
	return nil
}

func (x Int8s) ToArch() any {
	return nil
}

func (x Mask16s) ToArch() any {
	return nil
}

func (x Mask32s) ToArch() any {
	return nil
}

func (x Mask64s) ToArch() any {
	return nil
}

func (x Mask8s) ToArch() any {
	return nil
}

func (x Uint16s) ToArch() any {
	return nil
}

func (x Uint32s) ToArch() any {
	return nil
}

func (x Uint64s) ToArch() any {
	return nil
}

func (x Uint8s) ToArch() any {
	return nil
}
