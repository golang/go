// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"fmt"
	"internal/abi"
	"syscall"
	"unsafe"
)

func init() {
	register("CallbackCalleeSave", CallbackCalleeSave)
}

// callWithRegs is a C function, see callback_windows_arm64.s.
func callWithRegs()

// clobberRegs overwrites R19-R26 and F8-F15, which Go code may do.
func clobberRegs()

func CallbackCalleeSave() {
	var args [10]uintptr
	cb := syscall.NewCallback(func(a, b, c, d, e, f, g, h, i, j uintptr) uintptr {
		args = [...]uintptr{a, b, c, d, e, f, g, h, i, j}
		clobberRegs()
		return 42
	})

	var regs [18]uint64
	for i := range regs {
		regs[i] = 0x4000_0000_0000_0000 + uint64(i)
	}
	want := regs
	ret, _, _ := syscall.SyscallN(abi.FuncPCABI0(callWithRegs), cb, uintptr(unsafe.Pointer(&regs)))

	for i := range regs {
		if regs[i] != want[i] {
			name := fmt.Sprintf("R%d", 19+i)
			if i >= 10 {
				name = fmt.Sprintf("F%d", 8+i-10)
			}
			fmt.Printf("%s = %#x after callback, want %#x\n", name, regs[i], want[i])
		}
	}
	if wantArgs := [...]uintptr{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}; args != wantArgs {
		fmt.Printf("callback arguments = %v, want %v\n", args, wantArgs)
	}
	if ret != 42 {
		fmt.Printf("callback returned %d, want 42\n", ret)
	}
	fmt.Println("done")
}
