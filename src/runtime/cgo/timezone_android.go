// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build !goexperiment.runtimecgopurego && android

package cgo

import _ "unsafe" // for go:linkname

//go:cgo_import_static x_cgo_android_timezone
//go:linkname x_cgo_android_timezone x_cgo_android_timezone
//go:linkname _cgo_android_timezone runtime._cgo_android_timezone
var x_cgo_android_timezone byte
var _cgo_android_timezone = &x_cgo_android_timezone
