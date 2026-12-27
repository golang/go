// Copyright 2026 The Go Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { appendFile, mkdir, mkdtemp, readFile, realpath, rm, writeFile } from "node:fs/promises";
import { cpus, loadavg } from "node:os";
import { basename, dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";
import { benchmarkRows } from "./check.mjs";
import { goEnv, root } from "./common.mjs";
import { median } from "./latency.mjs";
import { loadCampaign } from "./retained.mjs";

const execute = promisify(execFile);
const phases = ["baseline", "candidate", "integration"];
const settings = { GOMAXPROCS: "1", GOFLAGS: "-p=1" };

function blocks(kind, orders) {
  return orders.flatMap((order, i) => order.map((phase, j) => ({ kind, block: i + 1, position: j + 1, phase })));
}

export function schedule() {
  const [a, b, c] = phases;
  const rotations = [[a, b, c], [b, c, a], [c, a, b]];
  const orders = [...rotations, [a, c, b], [c, b, a], [b, a, c]];
  return [...blocks("warmup", rotations), ...blocks("measured", [...orders, ...orders])];
}

export function summarizeOrder(samples) {
  const measured = samples.filter((sample) => sample.kind === "measured");
  return phases.flatMap((phase) => [1, 2, 3].map((position) => {
    const cell = measured.filter((s) => s.phase === phase && s.position === position);
    if (cell.length !== 4) throw new Error(`incomplete measurements for ${phase} at position ${position}`);
    return { phase, position, samples: cell.length, medianNs: median(cell.map((s) => s.nanoseconds)),
      medianWallSeconds: median(cell.map((s) => s.wallSeconds)) };
  }));
}

async function allowedCPU() {
  const status = await readFile("/proc/self/status", "utf8");
  const match = /^Cpus_allowed_list:\s*(\d+)$/m.exec(status);
  if (!match) throw new Error("pin the diagnostic to one CPU with taskset -c CPU");
  return Number(match[1]);
}

async function placement() {
  const cpu = await allowedCPU();
  const path = `/sys/devices/system/cpu/cpu${cpu}/topology/thread_siblings_list`;
  let siblings = null;
  try {
    siblings = (await readFile(path, "utf8")).trim();
  } catch (error) {
    if (error.code !== "ENOENT" && error.code !== "EACCES") throw error;
  }
  return { cpu, model: cpus()[cpu]?.model ?? null, siblings };
}

async function digest(binary) {
  return createHash("sha256").update(await readFile(binary)).digest("hex");
}

async function invoke(row, entry, { builds, placement, runsPath }) {
  const { name, iterations } = row;
  const { binary, experiment, sha256 } = builds[entry.phase];
  const args = ["-test.run=^$", `-test.bench=^${name}$`, `-test.benchtime=${iterations}x`, "-test.benchmem"];
  const options = { env: goEnv(experiment, settings), timeout: 120000, killSignal: "SIGKILL" };
  const record = { ...row, ...entry, binary, args, cpu: await allowedCPU(), load: loadavg() };
  try {
    if (record.cpu !== placement.cpu) throw new Error("CPU affinity changed");
    record.binarySha256Before = await digest(binary);
    if (record.binarySha256Before !== sha256) throw new Error("binary changed before invocation");
    record.startedAt = new Date().toISOString();
    const start = performance.now();
    const result = await execute(binary, args, options).catch((error) => error);
    record.wallSeconds = (performance.now() - start) / 1000;
    record.endedAt = new Date().toISOString();
    record.stdout = result.stdout;
    record.stderr = result.stderr;
    record.exitCode = result instanceof Error ? (typeof result.code === "number" ? result.code : null) : 0;
    record.signal = result.signal ?? null;
    record.binarySha256After = await digest(binary);
    if (record.binarySha256After !== sha256) throw new Error("binary changed during invocation");
    if (result instanceof Error) throw result;
    if (new RegExp(`^\\s*${name}-\\d+\\s`, "m").test(result.stdout)) throw new Error("expected GOMAXPROCS=1");
    Object.assign(record, benchmarkRows(result.stdout, name, iterations, 1)[0]);
    return record;
  } catch (error) {
    record.error = error.message;
    throw error;
  } finally {
    await appendFile(runsPath, JSON.stringify(record) + "\n");
  }
}

async function outsideCheckout(path) {
  const directory = await realpath(path);
  if (directory === root || directory.startsWith(root + "/")) throw new Error("use a directory outside the checkout");
  return directory;
}

async function main(argv) {
  const smoke = argv[0] === "--smoke";
  if (smoke) argv.shift();
  if (argv.length !== 2 || argv.some((arg) => !arg || arg.startsWith("-"))) {
    throw new Error("usage: node order-diagnostic.mjs [--smoke] ARCHIVE NEW_EVIDENCE_DIRECTORY");
  }
  const [archive, output] = argv.map((arg) => resolve(arg));
  const directory = join(await outsideCheckout(dirname(output)), basename(output));
  if (!process.env.RUNNER_TEMP) throw new Error("set RUNNER_TEMP to a private directory outside the checkout");
  const temp = await outsideCheckout(process.env.RUNNER_TEMP);
  const placed = await placement();
  await mkdir(directory);
  const scratch = await mkdtemp(join(temp, "cgo-order-"));
  try {
    const campaign = await loadCampaign(archive, scratch);
    const entries = smoke ? blocks("smoke", [phases]) : schedule();
    const label = { unscored: true, mode: smoke ? "smoke" : "full" };
    const inputs = { ...label, archive, ...campaign, ...settings, placement: placed, schedule: entries,
      diagnosticRun: process.env.GITHUB_RUN_ID ?? null, diagnosticHead: process.env.DIAGNOSTIC_HEAD ?? null };
    await writeFile(join(directory, "inputs.json"), JSON.stringify(inputs, null, 2) + "\n");
    for (const { binary, sha256 } of Object.values(campaign.builds)) {
      if (await digest(binary) !== sha256) throw new Error("unexpected binary digest: " + binary);
    }
    const context = { builds: campaign.builds, placement: placed, runsPath: join(directory, "runs.jsonl") };
    const rows = [];
    for (const { name, iterations } of campaign.rows) {
      const row = { name, iterations: smoke ? 1000 : iterations };
      const samples = [];
      for (const entry of entries) {
        samples.push(await invoke(row, entry, context));
      }
      if (!smoke) row.positions = summarizeOrder(samples);
      rows.push(row);
    }
    await writeFile(join(directory, "summary.json"), JSON.stringify({ ...label, rows }, null, 2) + "\n");
  } finally {
    await rm(scratch, { recursive: true, force: true });
  }
  process.stdout.write("CGO_ORDER_DIAGNOSTIC unscored evidence written to " + directory + "\n");
}

if (process.argv[1] && await realpath(process.argv[1]) === fileURLToPath(import.meta.url)) {
  await main(process.argv.slice(2));
}
