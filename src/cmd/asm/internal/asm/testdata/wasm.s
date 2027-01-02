// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

#include "../../../../../runtime/textflag.h"

// The encodings are checked in order (see checkWasmEncodings). The TEXT
// line's encoding is the locals declaration (one i32, the local SP) and
// the prologue that loads the local SP from the global SP.
TEXT testWasm(SB), NOSPLIT, $0-0                          // 01017f23002101
	TableGet $1                                       // 2501
	TableSet $1                                       // 2601
	TableGrow $1                                      // fc0f01
	TableSize $1                                      // fc1001
	RefNull                                           // d002
	RefIsNull                                         // d1
	RefFunc testWasm(SB)                              // d2
	ContNew                                           // e002
	Suspend $0                                        // e20023002101
	Resume                                            // e30201000000
	Block                                             // 0240
	Throw $1                                          // 0801
	End                                               // 0b
	V128Load8Splat 5(SP)                              // 2001fd070005
	V128Load64Lane $5, $1                             // fd57030501
	V128Store64Lane $200, $1                          // fd5b03c80101
