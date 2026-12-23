// Copyright 2024 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package syscall

import _ "unsafe"

// used by os
//go:linknamestd closedir
//go:linknamestd readdir_r

// used by internal/poll
//go:linknamestd fdopendir

// used by internal/syscall/unix
//go:linknamestd unlinkat
//go:linknamestd openat
//go:linknamestd fstatat

// used by cmd/link (including bootstrap)
//go:linkname msync

// fcntl should be an internal detail (used by cmd/link),
// but widely used packages access it using linkname.
// Notable members of the hall of shame include:
//   - github.com/criyle/go-sandbox
//
// Do not remove or change the type signature.
// See go.dev/issue/67401.
//
//go:linkname fcntl
