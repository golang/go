// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package fmt_test

import (
	"fmt"
)

// Celsius is a temperature in degrees Celsius.
type Celsius float64

// Format makes Celsius satisfy the Formatter interface.
// It handles %v and %s itself and passes every other verb,
// with its flags, width and precision, to the default
// formatting of float64.
func (c Celsius) Format(f fmt.State, verb rune) {
	switch verb {
	case 'v', 's':
		if f.Flag('+') {
			fmt.Fprintf(f, "%g degrees Celsius", float64(c))
			return
		}
		fmt.Fprintf(f, "%g°C", float64(c))
	default:
		// FormatString rebuilds the directive, such as "%8.2f".
		// Converting to float64 keeps Format from calling itself.
		fmt.Fprintf(f, fmt.FormatString(f, verb), float64(c))
	}
}

func ExampleFormatter() {
	t := Celsius(21.5)
	fmt.Printf("%v\n", t)
	fmt.Printf("%+v\n", t)
	fmt.Printf("%s\n", t)
	fmt.Printf("%.2f\n", t)
	fmt.Printf("%8.1f|\n", t)
	fmt.Printf("%d\n", t)
	// Output:
	// 21.5°C
	// 21.5 degrees Celsius
	// 21.5°C
	// 21.50
	//     21.5|
	// %!d(float64=21.5)
}
