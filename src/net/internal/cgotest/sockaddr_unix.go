// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build !netgo && cgo && unix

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

// Verify syscall.RawSockaddrInet4 and syscall.RawSockaddrInet6 match
// C.struct_sockaddr_in and C.struct_sockaddr_in6.
var (
	_ [0]byte = [unsafe.Sizeof(syscall.RawSockaddrInet4{}) - unsafe.Sizeof(C.struct_sockaddr_in{})]byte{}
	_ [0]byte = [uintptr(syscall.SizeofSockaddrInet4) - unsafe.Sizeof(C.struct_sockaddr_in{})]byte{}

	_ [0]byte = [unsafe.Offsetof(syscall.RawSockaddrInet4{}.Family) - unsafe.Offsetof(C.struct_sockaddr_in{}.sin_family)]byte{}
	_ [0]byte = [unsafe.Sizeof(syscall.RawSockaddrInet4{}.Family) - unsafe.Sizeof(C.struct_sockaddr_in{}.sin_family)]byte{}
	_ [0]byte = [unsafe.Offsetof(syscall.RawSockaddrInet4{}.Port) - unsafe.Offsetof(C.struct_sockaddr_in{}.sin_port)]byte{}
	_ [0]byte = [unsafe.Sizeof(syscall.RawSockaddrInet4{}.Port) - unsafe.Sizeof(C.struct_sockaddr_in{}.sin_port)]byte{}
	_ [0]byte = [unsafe.Offsetof(syscall.RawSockaddrInet4{}.Addr) - unsafe.Offsetof(C.struct_sockaddr_in{}.sin_addr)]byte{}
	_ [0]byte = [unsafe.Sizeof(syscall.RawSockaddrInet4{}.Addr) - unsafe.Sizeof(C.struct_sockaddr_in{}.sin_addr)]byte{}

	_ [0]byte = [unsafe.Sizeof(syscall.RawSockaddrInet6{}) - unsafe.Sizeof(C.struct_sockaddr_in6{})]byte{}
	_ [0]byte = [uintptr(syscall.SizeofSockaddrInet6) - unsafe.Sizeof(C.struct_sockaddr_in6{})]byte{}

	_ [0]byte = [unsafe.Offsetof(syscall.RawSockaddrInet6{}.Family) - unsafe.Offsetof(C.struct_sockaddr_in6{}.sin6_family)]byte{}
	_ [0]byte = [unsafe.Sizeof(syscall.RawSockaddrInet6{}.Family) - unsafe.Sizeof(C.struct_sockaddr_in6{}.sin6_family)]byte{}
	_ [0]byte = [unsafe.Offsetof(syscall.RawSockaddrInet6{}.Port) - unsafe.Offsetof(C.struct_sockaddr_in6{}.sin6_port)]byte{}
	_ [0]byte = [unsafe.Sizeof(syscall.RawSockaddrInet6{}.Port) - unsafe.Sizeof(C.struct_sockaddr_in6{}.sin6_port)]byte{}
	_ [0]byte = [unsafe.Offsetof(syscall.RawSockaddrInet6{}.Flowinfo) - unsafe.Offsetof(C.struct_sockaddr_in6{}.sin6_flowinfo)]byte{}
	_ [0]byte = [unsafe.Sizeof(syscall.RawSockaddrInet6{}.Flowinfo) - unsafe.Sizeof(C.struct_sockaddr_in6{}.sin6_flowinfo)]byte{}
	_ [0]byte = [unsafe.Offsetof(syscall.RawSockaddrInet6{}.Addr) - unsafe.Offsetof(C.struct_sockaddr_in6{}.sin6_addr)]byte{}
	_ [0]byte = [unsafe.Sizeof(syscall.RawSockaddrInet6{}.Addr) - unsafe.Sizeof(C.struct_sockaddr_in6{}.sin6_addr)]byte{}
	_ [0]byte = [unsafe.Offsetof(syscall.RawSockaddrInet6{}.Scope_id) - unsafe.Offsetof(C.struct_sockaddr_in6{}.sin6_scope_id)]byte{}
	_ [0]byte = [unsafe.Sizeof(syscall.RawSockaddrInet6{}.Scope_id) - unsafe.Sizeof(C.struct_sockaddr_in6{}.sin6_scope_id)]byte{}
)
