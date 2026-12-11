// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build arm64 && darwin

package cpu

// DataCacheSizes returns the size of each data cache from lowest
// level in the hierarchy to highest, preferring performance-core
// (perflevel0) cache parameters when available on Apple Silicon.
//
// Unlike other parts of this package's public API, it is not safe
// to reference early in runtime initialization because it allocates.
// It's intended for testing only.
func DataCacheSizes() []uintptr {
	if l1 := sysctlUint([]byte("hw.perflevel0.l1dcachesize\x00")); l1 != 0 {
		return collectCacheHierarchy(l1,
			[]byte("hw.perflevel0.l2cachesize\x00"),
			[]byte("hw.perflevel0.l3cachesize\x00"),
		)
	}
	if l1 := sysctlUint([]byte("hw.l1dcachesize\x00")); l1 != 0 {
		return collectCacheHierarchy(l1,
			[]byte("hw.l2cachesize\x00"),
			[]byte("hw.l3cachesize\x00"),
		)
	}
	return nil
}

func collectCacheHierarchy(l1 uintptr, l2Name, l3Name []byte) []uintptr {
	caches := []uintptr{l1}
	l2 := sysctlUint(l2Name)
	if l2 == 0 {
		return caches
	}
	caches = append(caches, l2)
	if l3 := sysctlUint(l3Name); l3 != 0 {
		caches = append(caches, l3)
	}
	return caches
}

// sysctlUint reads a 32-bit (hw.perflevel0.*cachesize) or 64-bit
// (hw.*cachesize) little-endian integer sysctl into a zeroed 8-byte buffer.
func sysctlUint(name []byte) uintptr {
	var buf [8]byte
	if sysctlbynameBytes(name, buf[:]) < 0 {
		return 0
	}
	v := uint64(buf[0]) |
		uint64(buf[1])<<8 |
		uint64(buf[2])<<16 |
		uint64(buf[3])<<24 |
		uint64(buf[4])<<32 |
		uint64(buf[5])<<40 |
		uint64(buf[6])<<48 |
		uint64(buf[7])<<56
	// Reject non-positive values as well as 32-bit negative sentinels (e.g. -1).
	if int64(v) <= 0 || v == 0xffffffff {
		return 0
	}
	return uintptr(v)
}
