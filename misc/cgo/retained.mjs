// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { readFile, readdir, writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { promisify } from "node:util";
import { experiments } from "./common.mjs";

const execFileAsync = promisify(execFile);
const archiveSha256 = "e144f950667cc56d922759d45c69ad32fa476994eec15e2f9bc69ad079046177";
const revision = "8a2c6dbb79292eddd66595e32476bfddd2d26b92";
const phases = { baseline: experiments.off, candidate: experiments.on, integration: experiments.on };

function digest(data) {
  return createHash("sha256").update(data).digest("hex");
}

async function stageArchive(archive, directory) {
  const data = await readFile(archive);
  assert.equal(digest(data), archiveSha256, "archive SHA-256 does not match the trusted digest");
  assert.equal((await readdir(directory)).length, 0, "scratch directory is not empty");
  await writeFile(join(directory, "archive.zip"), data, { flag: "wx", mode: 0o400 });
}

async function member(directory, name) {
  const { stdout } = await execFileAsync("/usr/bin/unzip", ["-p", "archive.zip", "benchmark/" + name], {
    cwd: directory,
    env: { LC_ALL: "C" },
    encoding: "buffer",
    timeout: 30000,
    maxBuffer: 64 * 1024 * 1024,
  });
  return stdout;
}

async function rejectedRows(directory) {
  const summary = JSON.parse((await member(directory, "summary.json")).toString("utf8"));
  assert.equal(summary.status, "not-accepted");
  const rows = [];
  for (const { name, status, iterations, role } of summary.rows) {
    if (status !== "reference-rejected" && status !== "latency-rejected") continue;
    assert.ok(Number.isSafeInteger(iterations) && iterations > 0, name + ": invalid work");
    const frozen = JSON.parse((await member(directory, name + "/frozen-work.json")).toString("utf8"));
    assert.equal(frozen.name, name);
    assert.equal(frozen.role, role);
    assert.equal(frozen.iterations, iterations);
    rows.push({ name, iterations });
  }
  assert.equal(rows.length, 3, "expected three rejected rows");
  return rows;
}

export async function loadCampaign(archive, directory) {
  const scratch = resolve(directory);
  await stageArchive(archive, scratch);
  const { fingerprint, builds: manifest } = JSON.parse((await member(scratch, "builds.json")).toString("utf8"));
  assert.equal(fingerprint.head, revision);
  assert.equal(manifest.candidate.sha256, manifest.integration.sha256);
  assert.notEqual(manifest.baseline.sha256, manifest.candidate.sha256);
  const rows = await rejectedRows(scratch);
  const builds = {};
  for (const [phase, experiment] of Object.entries(phases)) {
    const { env, bytes, sha256 } = manifest[phase];
    assert.equal(env.GOEXPERIMENT, experiment, phase + ": unexpected GOEXPERIMENT");
    assert.equal(env.GOMAXPROCS, "1");
    assert.equal(env.GOFLAGS, "-p=1");
    const data = await member(scratch, phase + "/testlogos.test");
    assert.equal(data.length, bytes, phase + ": executable size differs from builds.json");
    assert.equal(digest(data), sha256, phase + ": executable SHA-256 differs from builds.json");
    const binary = join(scratch, phase + ".test");
    await writeFile(binary, data, { flag: "wx", mode: 0o500 });
    builds[phase] = { binary, sha256, experiment };
  }
  return { run: 52169509514, artifact: 18002155770, revision, archiveSha256, builds, rows };
}
