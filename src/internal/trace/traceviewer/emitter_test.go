// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package traceviewer

import (
	"bytes"
	"encoding/json"
	"testing"
)

func TestViewerDataTraceConsumerNoEvents(t *testing.T) {
	var buf bytes.Buffer
	c := ViewerDataTraceConsumer(&buf, 0, 0)
	c.Flush()
	if !json.Valid(buf.Bytes()) {
		t.Errorf("invalid JSON: %s", buf.Bytes())
	}
}
