// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package json

import (
	"errors"
	"testing"
)

type jsonKey string

func (k *jsonKey) UnmarshalJSON(b []byte) error {
	*k = jsonKey(b)
	return nil
}

type textAndJSONKey struct{ jsonKey }

func (k *textAndJSONKey) UnmarshalText(b []byte) error {
	k.jsonKey = jsonKey(b)
	return nil
}

type failingJSONKey struct{ textAndJSONKey }

var errMapKey = errors.New("invalid map key")

func (*failingJSONKey) UnmarshalJSON([]byte) error { return errMapKey }

func TestMapKeyUnmarshalJSON(t *testing.T) {
	const input = `{"\u0071":1}`
	var both map[textAndJSONKey]int
	if err := Unmarshal([]byte(input), &both); err != nil || both[textAndJSONKey{`"\u0071"`}] != 1 {
		t.Errorf("key implementing both methods: got %v, %v", both, err)
	}
	var onlyJSON map[jsonKey]int
	if err := Unmarshal([]byte(input), &onlyJSON); err != nil || onlyJSON["q"] != 1 {
		t.Errorf("key implementing only UnmarshalJSON: got %v, %v", onlyJSON, err)
	}
	var failing map[failingJSONKey]int
	if err := Unmarshal([]byte(input), &failing); err != errMapKey {
		t.Errorf("key returning an error from UnmarshalJSON: got %v, want %v", err, errMapKey)
	}
}
