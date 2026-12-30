// rundir

// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// Ensure transitive importers of a generic function that ranges over an
// inlinable iter.Seq receive the iterator's inline body so DUPOK generic
// instantiations agree on parameter escape analysis.

package ignored
