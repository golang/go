// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build linux && (amd64 || arm64)

package cache

import (
	"strings"
	"syscall"
	"time"
	"unsafe"
)

const (
	atFDCWD            = -0x64
	atSymlinkNofollow  = 0x100
	shardStatStackPath = 512
)

type shardStatMeta struct {
	dev     uint64
	ino     uint64
	size    int64
	modTime time.Time
	mode    uint32
	hasID   bool
}

func (m shardStatMeta) isDir() bool {
	return m.mode&syscall.S_IFMT == syscall.S_IFDIR
}

func (m shardStatMeta) isRegular() bool {
	return m.mode&syscall.S_IFMT == syscall.S_IFREG
}

func (m shardStatMeta) sameFile(other shardStatMeta) bool {
	return m.hasID && other.hasID && m.dev == other.dev && m.ino == other.ino
}

func statShardPath(path string) (shardStatMeta, error) {
	if path == "" || strings.IndexByte(path, 0) >= 0 {
		return shardStatMeta{}, syscall.EINVAL
	}
	var st syscall.Stat_t
	if len(path) < shardStatStackPath {
		var buf [shardStatStackPath]byte
		copy(buf[:], path)
		dirfd := atFDCWD
		for {
			_, _, errno := syscall.Syscall6(
				syscall.SYS_NEWFSTATAT,
				uintptr(dirfd),
				uintptr(unsafe.Pointer(&buf[0])),
				uintptr(unsafe.Pointer(&st)),
				atSymlinkNofollow,
				0,
				0,
			)
			if errno == syscall.EINTR {
				continue
			}
			if errno != 0 {
				return shardStatMeta{}, errno
			}
			break
		}
	} else if err := syscall.Lstat(path, &st); err != nil {
		return shardStatMeta{}, err
	}
	return shardStatMeta{
		dev:     uint64(st.Dev),
		ino:     uint64(st.Ino),
		size:    st.Size,
		modTime: time.Unix(st.Mtim.Unix()),
		mode:    st.Mode,
		hasID:   true,
	}, nil
}
