// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build !netgo && cgo && (aix || darwin || dragonfly || freebsd || netbsd || openbsd)

package cgotest

/*
#include <sys/types.h>
#include <sys/socket.h>
#include <netinet/in.h>
*/
import "C"

import (
	"syscall"
	"unsafe"
)

// Verify Len field matches sin_len / sin6_len on platforms that have it.
var (
	_ [0]byte = [unsafe.Offsetof(syscall.RawSockaddrInet4{}.Len) - unsafe.Offsetof(C.struct_sockaddr_in{}.sin_len)]byte{}
	_ [0]byte = [unsafe.Sizeof(syscall.RawSockaddrInet4{}.Len) - unsafe.Sizeof(C.struct_sockaddr_in{}.sin_len)]byte{}
	_ [0]byte = [unsafe.Offsetof(syscall.RawSockaddrInet6{}.Len) - unsafe.Offsetof(C.struct_sockaddr_in6{}.sin6_len)]byte{}
	_ [0]byte = [unsafe.Sizeof(syscall.RawSockaddrInet6{}.Len) - unsafe.Sizeof(C.struct_sockaddr_in6{}.sin6_len)]byte{}
)
