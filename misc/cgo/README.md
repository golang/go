# Ordinary cgo validation

The cgo workflow supplements the existing LoGOs workflow. Its focused job runs
first. Full dist and benchmark jobs start only after focused validation passes.
A test-only commit can therefore record an actual expected failure before a
follow-up implementation commit, without starting performance measurements.

## Requirements and coverage

Before mutation probes, CI requires tracked cgo/runtime sources to pass gofmt
without rewriting them, then runs full go vet checks with the experiment off/on.

CI uses the existing pinned Go 1.27.5 bootstrap, pinned Node 26.13.1, and verified
Go 1.27.2/1.27.3 oracles for dist tests. GCC, G++, gccgo, and Clang must exist;
their versions are saved. Missing gccgo is a failure, even though the upstream
test helper would otherwise skip its generator regression.

Both explicit settings disable fast-cgo:

- off: GOEXPERIMENT=nologoscgoopt,nologosfastcgo
- on: GOEXPERIMENT=logoscgoopt,nologosfastcgo

The focused job runs the TestCgoOpt family, TestPointerChecks, and every declared
runtime family under normal, race, and cgocheck2 builds for both settings.
A passing package with no selected test does not establish coverage. Enabled
tests must execute and pass. Declared off-mode skips require an explicit
allowSkippedOff entry.

Each declared plain-Go fixture runs directly with -asan and -msan under both
settings, and with stock Go 1.27.5 as an output oracle. Instrumenting a parent
test does not prove that its subprocesses are instrumented; these commands
instrument the fixture itself.

The full job runs every dist group with ./run.bash --no-rebuild -k. It uses the
runner's available CPUs, the default short mode (GO_TEST_SHORT=1), and
GO_TEST_TIMEOUT_SCALE=6. Its compact environment avoids overflowing
the WebAssembly argument/environment buffer seen with the inherited CI
environment. It sets `LOGOSCACHEBUDGET=off` to avoid serial scans of the
shared disposable build cache. Cache budgeting is tested separately by the
non-short script job. There are no test-name exclusions or ignored failures.
This is the full default-short dist suite, not the separate goparity release
tier or a non-short release run.

## Declared tests, fixtures, and measurements

manifest.json starts with an empty runtimeFamilies list because the return-frame
slice adds no runtime test. A later test-only commit adds its requirements:

    {
      "package": "runtime",
      "prefix": "TestLogosCgoSpan",
      "tests": ["TestLogosCgoSpanObject", "TestLogosCgoSpanGlobals"],
      "allowSkippedOff": false
    }

The prefix selects the family and tests lists the required exact names.
Every selected test must satisfy the result check. A declared family or exact
test that does not execute fails validation.

Add each direct fixture as a fixtures entry with name, repository-relative path,
args, and exact trimmed stdout. Fixtures must be ordinary Go programs under
src/cmd/cgo/internal/testlogos/testdata so the stock oracle can run them.

Every BenchmarkCgoOpt function must have an exact benchmarks entry. role is
target or reference. A reference row is measured and labeled separately; it
does not establish optimization acceptance or a same-contract floor.

## Checkout-only probes

probes.json describes two controls for the return-frame proof: disabling the
new condition and inverting p.noCallbacks. probe.mjs changes only the local
checkout, refreshes installed cmd/cgo, requires TestCgoOptEmission to execute
and fail with the predicted stack-top diagnostic, restores the source and tool,
then requires the unmodified test to pass. A build error, timeout, unrelated
test failure, or surviving mutation is a failed probe.

A checkout-only control is not evidence that CI ran before implementation was
written. Real test-before-implementation evidence must come from the test-only
commit. Later runtime probes use setting=on to enable their runtime condition
and may use rebuild=toolchain to refresh the whole toolchain. The default probe
setting is off; return-frame tests set their own generator experiments.
Source replacement must match exactly once; restoration runs even
when the probe fails.

## Fixed-work benchmark protocol

benchmark.mjs builds baseline, candidate, and integration binaries sequentially
from the same checked-out source. Baseline disables logoscgoopt. Candidate enables
it. Integration independently rebuilds the enabled configuration with -a;
it is a fresh build, not a claim that another merge commit was tested.
All measurements use GOMAXPROCS=1 and one Go build worker.

For each exact benchmark, adaptive two-second pilots select a common iteration
count. Fixed pilots must show at least one second of useful work in every phase
before that count is frozen. Calibration logs are retained. Scored measurements
then run once per phase with hyperfine --warmup 3 --min-runs 10 --export-json.
There is no automatic retry of a noisy or unfavorable scored campaign.

Raw samples determine the median and sample standard deviation. A phase with
standard deviation above 20% of its median is blocked. A timed sample shorter
than one second, or a corroborating Go benchmark row with less than one second
of useful work, also blocks the result. Startup overhead cannot establish the
useful-work requirement.

Each target requires both baseline/candidate and baseline/integration median
ratios to reach 1.05. Every target must pass independently. A successful row does
not accept another row. Each phase also runs the exact Go benchmark with the
same fixed work, -count=10, and -benchmem. Allocation bytes, allocation counts,
binary bytes, binaries, and a separate CPU profile are preserved.

This job checks measurement admission and the latency threshold. On controlled
hosts (`node misc/cgo/benchmark.mjs "$DIR"`), any blocked or unaccepted row
exits nonzero. Shared CI runners pass `--shared-host` under single-CPU `taskset`
affinity so build, calibration, sample-integrity, and clean-tree failures still
fail the job while tenant jitter is recorded in `summary.json` without gating
push status from an unreserved host. Neither mode manufactures a floor or
grants G6 promotion without the remaining evidence required by
logos-doc/IMPLEMENTATION.md.

## Matched latency baseline

`latency.mjs` measures `BenchmarkCgoOptNocallback` in
`cmd/cgo/internal/testlogos`. Each iteration calls
`callSlowNocallback(value & 1023, 1)` and uses the result as the next input.
The Go benchmark stores the final result in a sink. Both builds call the same
C function, `int slow_nocallback(int, int)`, which adds its arguments. It has
`#cgo nocallback`, not `noescape`. The baseline uses
`nologoscgoopt,nologosfastcgo` and the candidate uses
`logoscgoopt,nologosfastcgo`. Both run with `GOMAXPROCS=1`.

The lower bound remains unresolved. A C-only call or a fastcall wrapper would
omit work required by the ordinary cgo ABI: the runtime transition, callback
guard, result-frame store and return, and scheduler and GC coordination. This
scalar workload passes no Go pointer. It neither relaxes ordinary pointer
lifetime rules nor measures the cost of passing a pointer. Run the focused
correctness checks separately. This comparison changes no runtime default,
reference band or promotion criterion.

After building the fork, set `HOME`, `PATH`, `RUNNER_TEMP` and `TASKSET`.
`TASKSET` must name a verified taskset executable inside `RUNNER_TEMP`. Use a
new evidence directory outside the checkout for each invocation. The smoke
command builds both binaries and checks one 1,000-call row from each on an
allowed CPU. It skips calibration and source fingerprinting and never scores
the timings.

    node --test misc/cgo/latency.test.mjs
    node misc/cgo/latency.mjs --smoke "$RUNNER_TEMP/cgo-evidence/smoke-01"

For evidence, use a clean checkout and reserve a physical core on a controlled
Linux host. Keep other work off its SMT siblings. Affinity alone does not
reserve the core. Set `CPU` to one allowed logical CPU on that core and record
the isolation and frequency policy with the results. Do not set a threshold
from a shared host.

    node misc/cgo/latency.mjs --cpu "$CPU" "$RUNNER_TEMP/cgo-evidence/latency-01"

Two-second pilots select a shared call count. Fixed pilots must reach one
second of useful work on both builds. The command freezes that count, runs
three warmup pairs and then ten timed pairs by default. `--warmups` and
`--pairs` can increase these counts. The first build alternates between
pairs. A timed row below one second blocks the campaign. Start a fresh one
with a new count rather than replacing samples or pairing across campaigns.

`builds.json` records the source and toolchain fingerprint, binary hashes,
sizes, experiment settings and CPU topology. `runs.jsonl` keeps each row,
including warmups and outliers, with its order and command log path.
`summary.json` reports the timed distributions, sample SD / median, signed
pairs and verdict. Latency is the Go benchmark's `ns/op`, excluding process
startup. Useful seconds equal the frozen count times `ns/op` divided by 1e9.
Each difference is **baseline minus candidate** in ns/op. Positive means
the enabled build took less time.

A sample SD above 20% of either build's median gives `noise-blocked`, an
inconclusive result. The command then runs `perf stat` separately for CPU
time, migrations, context switches and cycles. Check the diagnostic logs
and the before/after frequency, thermal and cgroup counters. Missing counters
are null, not zero. A failed diagnostic cannot establish the cause of noise.

To report a direction, all pairs must agree. Both the median difference and
the entire two-sided 95% paired t interval for the mean must lie beyond the
larger build SD on that side of zero. The interval uses `pairs - 1` degrees
of freedom, conservatively capped at 30. Otherwise the result is
`inconclusive-difference-within-noise`. This is a matched reference
measurement, not the separate hyperfine promotion gate.

## Unscored cgo order diagnostic

The [retained campaign](https://github.com/gosuda/LoGOs/actions/runs/52169509514/job/161331374163)
rejected Nocallback, LateContract and SpanLookup. Its candidate and
integration binaries have identical bytes. The diagnostic compares their
timings by position in the run order. It does not retry or rescore the gate.

On same-repository PRs that change the diagnostic, `cgo-order.yml` downloads
artifact `18002155770`. The loader checks the ZIP digest before extraction.
Keep the original ZIP for local use after the GitHub artifact expires.
Missing or changed inputs stop the run. There is no rebuild.

For each rejected row, Depot runs three warmup blocks and 12 measured
blocks at the original iteration count. Each block runs the baseline,
candidate and integration once, in sequence. Every six measured blocks
cover all six orders. Pinning to one logical CPU does not reserve its core.

`inputs.json` records the work, hashes, schedule and CPU placement.
`runs.jsonl` retains each invocation. `summary.json` reports medians by
phase and position without the warmups.

To check the three binaries on Linux amd64 without measuring a campaign,
set `RUNNER_TEMP` to a private directory outside the checkout. Use a new
output directory. Smoke mode runs 1,000 calls per phase and row.

    gh api repos/gosuda/LoGOs/actions/artifacts/18002155770/zip > "$RUNNER_TEMP/cgo-order.zip"
    cpu=$(awk '/^Cpus_allowed_list:/ {split($2, ids, /[,-]/); print ids[1]; exit}' /proc/self/status)
    taskset -c "$cpu" node misc/cgo/order-diagnostic.mjs --smoke \
      "$RUNNER_TEMP/cgo-order.zip" "$RUNNER_TEMP/cgo-order-smoke"

## Reproduction

After building the fork, set HOME, PATH, RUNNER_TEMP, and UPROOT1274 to the stock
Go 1.27.5 root. Set HYPERFINE to the verified hyperfine binary for measurements.
Use an evidence directory outside the checkout:

    node --test misc/cgo/*.test.mjs
    node misc/cgo/probe.mjs "$RUNNER_TEMP/cgo-evidence/probes"
    node misc/cgo/verify.mjs "$RUNNER_TEMP/cgo-evidence/focused"
    node misc/cgo/benchmark.mjs "$RUNNER_TEMP/cgo-evidence/benchmark"

Every executed command records its arguments, compact environment, status,
stdout, and stderr. CI uploads evidence even when validation fails. Full dist
records its complete combined output and the source/compiler fingerprint.

The command runner executes a program with an argument array and explicitly
disables shell execution. Configured executable paths are literal paths; spaces,
quotes, substitutions, and other shell metacharacters in paths or arguments do
not become shell code. The boundary test exercises those values and fails if
shell execution is enabled. Hyperfine receives individually quoted benchmark
arguments for its own command parser.

## Isolate warm cgo relinks on Linux

Put the toolchain under test first on PATH. Run this diagnostic from the
repository root with a native GCC driver. Set `-cc` to one executable to
use a different driver. Multi-word compiler prefixes are out of scope.

    go run misc/cgo/relink/main.go -n 12 > relink.csv

The runner builds the fixture and dependencies once in a private cache,
then invokes cmd/link directly on the same archives. Each executable must
print 42. A warmup round is discarded. Six measured rounds cover every
ordering of internal, external and traced external linking.

Compare the two uninstrumented modes for wall time. Only the traced
mode records compiler invocations. It identifies flag probes by
`trivial.c` and the final link by `go.o`. Other commands have their
own count and time. The driver subtotals exclude wrapper startup and
can overlap. They cannot be subtracted from an uninstrumented time.
This diagnostic has no pass threshold and does not measure Go-to-C
call latency, source compilation or binding generation.
