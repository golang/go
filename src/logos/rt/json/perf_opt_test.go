// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package json

import (
	"bytes"
	stdjson "encoding/json"
	"reflect"
	"strings"
	"sync"
	"testing"
)

type walkAnonInner struct {
	Inner walkAnonCycle `json:"inner"`
	Leaf  string        `json:"leaf,omitempty"`
}

type walkAnonCycle struct {
	N int `json:"n"`
	*walkAnonInner
}

func TestWalkRecursiveEmbeddedPointerStruct(t *testing.T) {
	vNil := walkAnonCycle{N: 1}
	checkAnyParity(t, "nil embedded ptr cycle", vNil)

	vNonNil := walkAnonCycle{
		N: 1,
		walkAnonInner: &walkAnonInner{
			Inner: walkAnonCycle{N: 2},
			Leaf:  "ok",
		},
	}
	checkAnyParity(t, "non-nil embedded ptr cycle", vNonNil)

	unnamedInner := reflect.StructOf([]reflect.StructField{
		{Name: "Cycle", Type: reflect.TypeFor[walkAnonCycle](), Tag: `json:"cycle"`},
	})
	outer := reflect.StructOf([]reflect.StructField{
		{Name: "AnonPtr", Type: reflect.PointerTo(unnamedInner), Anonymous: true},
	})
	rv := reflect.New(outer).Elem()
	checkAnyParity(t, "nil unnamed embedded ptr", rv.Interface())

	inVal := reflect.New(unnamedInner)
	inVal.Elem().Field(0).Set(reflect.ValueOf(walkAnonCycle{N: 7}))
	rv.Field(0).Set(inVal)
	checkAnyParity(t, "non-nil unnamed embedded ptr", rv.Interface())
}

func TestWalkConcurrentTypeCache(t *testing.T) {
	type concurrentItem struct {
		ID     int       `json:"id,string"`
		Name   string    `json:"name"`
		Tags   []string  `json:"tags,omitempty"`
		Raw    []byte    `json:"raw"`
		Scores []int     `json:"scores"`
		Text   walkBothT `json:"text"`
	}
	val := concurrentItem{
		ID:     99,
		Name:   "Ada <Lovelace>",
		Raw:    []byte("hello"),
		Scores: []int{1, 2, 3},
		Text:   walkBothT{V: 7},
	}
	want, err := stdjson.Marshal(val)
	if err != nil {
		t.Fatal(err)
	}
	ptrWant, err := stdjson.Marshal(&val)
	if err != nil {
		t.Fatal(err)
	}

	var wg sync.WaitGroup
	for g := range 16 {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for i := range 50 {
				var w Walk
				if (id+i)%2 == 0 {
					got, err := w.AppendAny(nil, val)
					if err != nil || !bytes.Equal(got, want) {
						t.Errorf("value encode mismatch: got %s (%v), want %s", got, err, want)
						return
					}
				} else {
					got, err := w.AppendAny(nil, &val)
					if err != nil || !bytes.Equal(got, ptrWant) {
						t.Errorf("ptr encode mismatch: got %s (%v), want %s", got, err, ptrWant)
						return
					}
				}
			}
		}(g)
	}
	wg.Wait()
}

func TestSWARProbeHandoffBoundaries(t *testing.T) {
	lengths := []int{0, 1, 7, 8, 9, 15, 16, 31, 32, 33, 63, 64, 65, 127, 128, 129, 159, 160, 161, 255, 256, 257, 300}
	specials := []string{`"`, `\`, "\n", "\x00", "\x1f", "<", ">", "&", "\x7f", "é", "日", "\u2028", "\xff", "😀"}
	for _, n := range lengths {
		base := []byte(strings.Repeat("a", n))
		checkEscape(t, string(base))
		checkScanString(t, quotedInput(0, base, `"`), 0)
		checkAppendUnquoted(t, base, 0)

		positions := []int{0, 1, 7, 8, 31, 32, 120, 127, 128, 129, 159, 160, 255, 256, n - 1}
		for _, pos := range positions {
			if pos < 0 || pos >= n {
				continue
			}
			for _, sp := range specials {
				if pos+len(sp) > n {
					continue
				}
				buf := bytes.Clone(base)
				copy(buf[pos:], sp)
				checkEscape(t, string(buf))
				if sp != `"` && sp != `\` {
					checkScanString(t, quotedInput(0, buf, `"`), 0)
					checkAppendUnquoted(t, buf, 0)
				}
			}
		}
	}
}

func TestFusedIntegerBoundaryParity(t *testing.T) {
	boundaryNums := []string{
		"0", "-0", "1", "-1", "9", "-9",
		"10", "-10", "127", "128", "-128", "-129", "255", "256",
		"999999999999999999", "-999999999999999999",
		"9223372036854775807", "9223372036854775808",
		"-9223372036854775808", "-9223372036854775809",
		"9999999999999999999", "-9999999999999999999",
		"10000000000000000000", "18446744073709551615", "18446744073709551616",
		"99999999999999999999", "-99999999999999999999",
		"0.0", "-0.0", "12.34", "-12.34", "1e2", "0e0", "-0e0",
		"01", "-01", "1.", "1e", "1e+", "-",
	}
	checkSingle(t, boundaryNums, Int[int64])
	checkSingle(t, boundaryNums, Int[int8])
	checkSingle(t, boundaryNums, Uint[uint64])
	checkSingle(t, boundaryNums, Uint[uint8])
}
