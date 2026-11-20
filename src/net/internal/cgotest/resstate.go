// Copyright 2023 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build !netgo && cgo && darwin

package cgotest

/*
#include <sys/types.h>
#include <sys/socket.h>
#include <netdb.h>
#include <resolv.h>
*/
import "C"

import (
	"internal/syscall/unix"
	"unsafe"
)

// This will cause a compile error when the size of
// unix.ResState is too small.
type _ [unsafe.Sizeof(unix.ResState{}) - unsafe.Sizeof(C.struct___res_state{})]byte

// Verify unix.Addrinfo matches C.struct_addrinfo.
var (
	_ [0]byte = [unsafe.Sizeof(unix.Addrinfo{}) - unsafe.Sizeof(C.struct_addrinfo{})]byte{}

	_ [0]byte = [unsafe.Offsetof(unix.Addrinfo{}.Flags) - unsafe.Offsetof(C.struct_addrinfo{}.ai_flags)]byte{}
	_ [0]byte = [unsafe.Sizeof(unix.Addrinfo{}.Flags) - unsafe.Sizeof(C.struct_addrinfo{}.ai_flags)]byte{}
	_ [0]byte = [unsafe.Offsetof(unix.Addrinfo{}.Family) - unsafe.Offsetof(C.struct_addrinfo{}.ai_family)]byte{}
	_ [0]byte = [unsafe.Sizeof(unix.Addrinfo{}.Family) - unsafe.Sizeof(C.struct_addrinfo{}.ai_family)]byte{}
	_ [0]byte = [unsafe.Offsetof(unix.Addrinfo{}.Socktype) - unsafe.Offsetof(C.struct_addrinfo{}.ai_socktype)]byte{}
	_ [0]byte = [unsafe.Sizeof(unix.Addrinfo{}.Socktype) - unsafe.Sizeof(C.struct_addrinfo{}.ai_socktype)]byte{}
	_ [0]byte = [unsafe.Offsetof(unix.Addrinfo{}.Protocol) - unsafe.Offsetof(C.struct_addrinfo{}.ai_protocol)]byte{}
	_ [0]byte = [unsafe.Sizeof(unix.Addrinfo{}.Protocol) - unsafe.Sizeof(C.struct_addrinfo{}.ai_protocol)]byte{}
	_ [0]byte = [unsafe.Offsetof(unix.Addrinfo{}.Addrlen) - unsafe.Offsetof(C.struct_addrinfo{}.ai_addrlen)]byte{}
	_ [0]byte = [unsafe.Sizeof(unix.Addrinfo{}.Addrlen) - unsafe.Sizeof(C.struct_addrinfo{}.ai_addrlen)]byte{}
	_ [0]byte = [unsafe.Offsetof(unix.Addrinfo{}.Canonname) - unsafe.Offsetof(C.struct_addrinfo{}.ai_canonname)]byte{}
	_ [0]byte = [unsafe.Sizeof(unix.Addrinfo{}.Canonname) - unsafe.Sizeof(C.struct_addrinfo{}.ai_canonname)]byte{}
	_ [0]byte = [unsafe.Offsetof(unix.Addrinfo{}.Addr) - unsafe.Offsetof(C.struct_addrinfo{}.ai_addr)]byte{}
	_ [0]byte = [unsafe.Sizeof(unix.Addrinfo{}.Addr) - unsafe.Sizeof(C.struct_addrinfo{}.ai_addr)]byte{}
	_ [0]byte = [unsafe.Offsetof(unix.Addrinfo{}.Next) - unsafe.Offsetof(C.struct_addrinfo{}.ai_next)]byte{}
	_ [0]byte = [unsafe.Sizeof(unix.Addrinfo{}.Next) - unsafe.Sizeof(C.struct_addrinfo{}.ai_next)]byte{}

	_ [0]byte = [unix.AI_CANONNAME - C.AI_CANONNAME]byte{}
	_ [0]byte = [unix.AI_ALL - C.AI_ALL]byte{}
	_ [0]byte = [unix.AI_V4MAPPED - C.AI_V4MAPPED]byte{}
	_ [0]byte = [unix.AI_MASK - C.AI_MASK]byte{}

	_ [0]byte = [unix.EAI_ADDRFAMILY - C.EAI_ADDRFAMILY]byte{}
	_ [0]byte = [unix.EAI_AGAIN - C.EAI_AGAIN]byte{}
	_ [0]byte = [unix.EAI_NODATA - C.EAI_NODATA]byte{}
	_ [0]byte = [unix.EAI_NONAME - C.EAI_NONAME]byte{}
	_ [0]byte = [unix.EAI_SERVICE - C.EAI_SERVICE]byte{}
	_ [0]byte = [unix.EAI_SYSTEM - C.EAI_SYSTEM]byte{}
	_ [0]byte = [unix.EAI_OVERFLOW - C.EAI_OVERFLOW]byte{}

	_ [0]byte = [unix.NI_NAMEREQD - C.NI_NAMEREQD]byte{}
)
