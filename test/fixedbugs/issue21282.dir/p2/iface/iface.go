// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package iface

import "reflect"

type foo struct{}

func (foo) unexported() {}

func Check() [4]bool {
	type iface interface{ unexported() }

	var v interface{} = foo{}
	t := reflect.TypeOf(v)
	t1 := reflect.TypeOf((*iface)(nil)).Elem()
	t2 := reflect.TypeOf((*interface{ unexported() })(nil)).Elem()

	_, ok1 := v.(iface)
	_, ok2 := v.(interface{ unexported() })
	return [4]bool{t.Implements(t1), t.Implements(t2), ok1, ok2}
}
