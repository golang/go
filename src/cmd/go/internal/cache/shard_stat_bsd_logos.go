// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build darwin || freebsd || netbsd

package cache

import (
	"syscall"
	"time"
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
	var st syscall.Stat_t
	if err := syscall.Lstat(path, &st); err != nil {
		return shardStatMeta{}, err
	}
	return shardStatMeta{
		dev:     uint64(st.Dev),
		ino:     uint64(st.Ino),
		size:    st.Size,
		modTime: time.Unix(st.Mtimespec.Unix()),
		mode:    uint32(st.Mode),
		hasID:   true,
	}, nil
}
