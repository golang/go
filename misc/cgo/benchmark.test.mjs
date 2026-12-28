// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

import test from "node:test";
import assert from "node:assert/strict";
import { resolve } from "node:path";
import { parseBenchmarkArgs, shouldFailBenchmarkGate } from "./benchmark.mjs";

test("parseBenchmarkArgs parses default dedicated-host and --shared-host modes", () => {
  assert.deepEqual(parseBenchmarkArgs(["/tmp/cgo-ev"]), {
    directory: resolve("/tmp/cgo-ev"),
    sharedHost: false,
  });
  assert.deepEqual(parseBenchmarkArgs(["--shared-host", "/tmp/cgo-ev"]), {
    directory: resolve("/tmp/cgo-ev"),
    sharedHost: true,
  });
  for (const bad of [[], ["--shared-host"], ["--unknown", "/tmp/x"], ["/tmp/a", "/tmp/b"], ["--shared-host", "--bad"]]) {
    assert.throws(() => parseBenchmarkArgs(bad), /usage: node benchmark\.mjs/);
  }
});

test("shouldFailBenchmarkGate enforces strict promotion gate on controlled hosts and records evidence on shared hosts", () => {
  assert.equal(shouldFailBenchmarkGate("latency-pass", false, false), false);
  assert.equal(shouldFailBenchmarkGate("not-accepted", false, false), true);
  assert.equal(shouldFailBenchmarkGate("latency-pass", true, false), true);
  assert.equal(shouldFailBenchmarkGate("not-accepted", true, false), true);

  assert.equal(shouldFailBenchmarkGate("latency-pass", false, true), false);
  assert.equal(shouldFailBenchmarkGate("not-accepted", false, true), false);
  assert.equal(shouldFailBenchmarkGate("latency-pass", true, true), false);
  assert.equal(shouldFailBenchmarkGate("not-accepted", true, true), false);
});
