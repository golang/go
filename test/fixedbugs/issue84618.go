// rundir

// Copyright 2027 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Check that a package-scope variable isn't initialized statically from
// another one that an inlined call has already modified. The compiler
// gives up on copying initial values after the first modification that
// it finds in a package, so there is one package for each case.

package ignored
