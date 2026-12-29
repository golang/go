// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build !(linux && (amd64 || arm64)) && !darwin && !freebsd && !netbsd

package cache

import (
	"io/fs"
	"os"
	"time"
)

type shardStatMeta struct {
	info    fs.FileInfo
	size    int64
	modTime time.Time
	mode    fs.FileMode
}

func (m shardStatMeta) isDir() bool {
	return m.mode.IsDir()
}

func (m shardStatMeta) isRegular() bool {
	return m.mode.IsRegular()
}

func (m shardStatMeta) sameFile(other shardStatMeta) bool {
	return m.info != nil && other.info != nil && os.SameFile(m.info, other.info)
}

func statShardPath(path string) (shardStatMeta, error) {
	info, err := os.Lstat(path)
	if err != nil {
		return shardStatMeta{}, err
	}
	return shardStatMeta{
		info:    info,
		size:    info.Size(),
		modTime: info.ModTime(),
		mode:    info.Mode(),
	}, nil
}
