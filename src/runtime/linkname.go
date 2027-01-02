// Copyright 2024 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package runtime

import _ "unsafe"

// write should be an internal detail (used in internal/godebug and syscall),
// but widely used packages access it using linkname.
// Notable members of the hall of shame include:
//   - github.com/ooni/oohttp
//   - github.com/sw33tLie/oohttp
//
// Do not remove or change the type signature.
// See go.dev/issue/67401.
//
//go:linkname write

// used by cgo
//go:linknamestd _cgo_panic_internal
//go:linkname cgoAlwaysFalse
//go:linkname cgoUse
//go:linkname cgoKeepAlive
//go:linkname cgoCheckPointer
//go:linkname cgoCheckResult
//go:linkname cgoNoCallback
//go:linkname gobytes
//go:linkname gostringn

// used in plugin
//go:linknamestd doInit

// used in math/bits
//go:linknamestd overflowError
//go:linknamestd divideError

// used in tests
//go:linkname extraMInUse
//go:linknamestd blockevent
//go:linkname haveHighResSleep
//go:linknamestd blockUntilEmptyFinalizerQueue
//go:linknamestd lockedOSThread
