// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package main

import (
	"sync"

	"./c"
	"./d"
)

func main() {
	c.Touch()
	var wg sync.WaitGroup
	for range 8 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if p := d.Run(1); p == nil {
				panic("unexpected nil")
			}
		}()
	}
	wg.Wait()
}
