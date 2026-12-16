// asmcheck

//go:build s390x

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package codegen

// Verify that s390x Zero lowering computes the end-pointer offset in 64 bits
// without truncating sizes over 2 GiB to int32, while folding offsets that fit
// in int32 into ADDconst.

func zeroSmall(p *[2048]byte) {
	// s390x:`ADD \$1792,` -`MOVD \$1792,`
	*p = [2048]byte{}
}

func zero2GiBPlus1(p *[1<<31 + 1]byte) {
	// s390x:`ADD \$2147483392,` -`ADD \$-`
	*p = [1<<31 + 1]byte{}
}

func zero2GiBPlus256(p *[1<<31 + 256]byte) {
	// s390x:`MOVD \$2147483648,` -`ADD \$-`
	*p = [1<<31 + 256]byte{}
}

func zero4GiBPlus2048(p *[1<<32 + 2048]byte) {
	// s390x:`MOVD \$i64\.0000000100000700\(SB\),` -`ADD \$1792,`
	*p = [1<<32 + 2048]byte{}
}
