// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//go:build (cgo || darwin) && !osusergo && unix && !android && !aix

package user

import (
	"os"
	"slices"
	"strconv"
	"testing"
	"unsafe"
)

func TestGroupRetry(t *testing.T) {
	u, err := Current()
	if err != nil {
		t.Skipf("Current: %v", err)
	}
	gid, err := strconv.Atoi(u.Gid)
	if err != nil {
		t.Fatalf("invalid gid %q: %v", u.Gid, err)
	}
	userGID := _C_gid_t(gid)
	name := make([]byte, len(u.Username)+1)
	copy(name, u.Username)

	groups, err := os.Getgroups()
	if err != nil {
		t.Skipf("Getgroups: %v", err)
	}
	if len(groups) <= 1 {
		t.Skip("user belongs to a single group")
	}

	// A one-element buffer is too small for this user.
	gids := make([]_C_gid_t, 1)
	n := _C_int(1)
	rv := getGroupList((*_C_char)(unsafe.Pointer(&name[0])), userGID, &gids[0], &n)
	if rv != -1 {
		t.Fatalf("getGroupList with a one-element buffer returned %d, want -1", rv)
	}

	// Some systems leave n unchanged on failure, so retry from a one-element
	// buffer to exercise the growing path.
	n = 1
	if err := groupRetry(u.Username, name, userGID, &gids, &n); err != nil {
		t.Fatalf("groupRetry: %v", err)
	}
	if n <= 0 || int(n) > len(gids) {
		t.Fatalf("groupRetry returned n=%d with buffer of length %d", n, len(gids))
	}
	if !slices.Contains(gids[:n], userGID) {
		t.Errorf("groupRetry result %v does not contain primary gid %d", gids[:n], userGID)
	}
}
