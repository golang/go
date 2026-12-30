// Copyright 2014 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package runtime

import "unsafe" // for go:cgo_export_static, go:cgo_export_dynamic, and go:linkname

// Export the main function.
//
// Used by the app package to start all-Go Android apps that are
// loaded via JNI. See golang.org/x/mobile/app.

//go:cgo_export_static main.main
//go:cgo_export_dynamic main.main

//go:linkname _cgo_android_timezone
var _cgo_android_timezone unsafe.Pointer // pointer to C function

const androidPropValueMax = 92 // PROP_VALUE_MAX from <sys/system_properties.h>

type androidTimezoneArg struct {
	buf  *byte
	size int32
	n    int32
}

//go:linkname time_androidTimezone time.cgoAndroidTimezone
func time_androidTimezone() (string, bool) {
	if _cgo_android_timezone == nil {
		return "", false
	}
	var buf [androidPropValueMax]byte
	arg := androidTimezoneArg{
		buf:  &buf[0],
		size: int32(len(buf)),
	}
	asmcgocall(_cgo_android_timezone, unsafe.Pointer(&arg))
	KeepAlive(&buf)
	if arg.n <= 0 || int(arg.n) >= len(buf) {
		return "", true
	}
	return string(buf[:arg.n]), true
}
