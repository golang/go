// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

package ld

import (
	"encoding/json"
	"flag"
)

var flagLogosJSON = flag.Bool("logos.json", false, "emit logos capability diagnostics as JSON lines")

func logosDiagnosticJSON(severity, ruleID, file string, line int, message, note string) (string, error) {
	record, err := json.Marshal(map[string]any{
		"schema_version": "1.0",
		"severity":       severity,
		"rule_id":        ruleID,
		"file":           file,
		"span": map[string]int{
			"start_line": line, "start_col": 0, "end_line": line, "end_col": 0,
			"byte_offset": 0, "byte_len": 0,
		},
		"message":            message,
		"note":               note,
		"provenance":         map[string]any{"origin_expr": "", "origin_line": 0, "inferred_type": ""},
		"autofix_candidates": []any{},
	})
	return string(record), err
}
