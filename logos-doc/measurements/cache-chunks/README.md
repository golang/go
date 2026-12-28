# How much payload is shared between different build outputs?

This offline experiment compares two ways to split files after removing
identical whole outputs. It does not install a cache provider, write cache
entries or estimate physical disk usage.

## Reproduce

Run from the repository root with the compiler under test first on PATH.
Use immutable copies of ordinary files, outside any live cache. Keep the
same package paths and build flags across revisions. Save snapshots from
two builds in separate directories. Set `work` to their parent directory
before running the commands.

```sh
: "${work:?set work to the snapshot directory}"
d=logos-doc/measurements/cache-chunks
go test -count=1 "$d/main.go" "$d/main_test.go"
go build -o "$work/measure" "$d/main.go"
"$work/measure" "$work"/before/*.a
"$work/measure" "$work"/after/*.a
"$work/measure" "$work"/before/*.a "$work"/after/*.a
```

To collect one snapshot,
set `side` to `before` or `after` and run the following in that build's
checkout with its freshly built compiler.

```sh
: "${work:?set work to the snapshot directory}" "${side:?set side to before or after}"
mkdir -p "$work/$side"
for pkg in go/constant go/types cmd/compile/internal/types2 cmd/compile/internal/ssa
do
    go build -o "$work/$side/${pkg##*/}.a" "$pkg" || exit 1
done
go build -o "$work/$side/compiler" cmd/compile
```

Measure the executables separately. Use a single-revision run as a
negative control. Repeating identical paths or copying identical outputs
must not inflate the baseline.

## Read the JSON

- `Files` and `WholeBytes` count each SHA-256 file digest once.
  `EligibleBytes` includes only files strictly larger than 2 MiB.
- Gear chooses a boundary when the high 16 bits of its rolling state
  are zero. Chunks have a 16 KiB minimum except at EOF and a 256 KiB cap.
  Only the boundary depends on Gear. Chunk identity uses SHA-256.
- `FixedWidth` is the smallest constant width that produces at most as
  many references as Gear across eligible files, including tails. Some
  file sizes prevent an exact match. Compare the actual reference counts.
- In each model, `EstimatedBytes` adds unchanged small files, unique
  eligible chunk bytes and 36 bytes per reference (a digest and length).
  Subtract this from `WholeBytes` for the modeled savings. A negative
  value means the references cost more than the duplicated data.

This model omits index allocation, filesystem blocks, decoding, temporary
copies, retained full paths and restore time. A production trial needs
real edit histories, cache admission and eviction, and CPU and warm p95
latency measurements at equal retention.

## Pilot

Stock Go 1.27.3 on linux/amd64 with only go/constant overlaid from
[385b573d](https://github.com/gosuda/LoGOs/commit/385b573d3abf70496444a2daec9fbecc9ed4efed)
and [the length patch](https://github.com/gosuda/LoGOs/pull/853). Each
build used the four packages above and cmd/compile. All values are
logical bytes. The fixed and Gear reference counts matched in each row.

| Snapshot | Whole | Fixed | Gear | References per model |
| --- | ---: | ---: | ---: | ---: |
| Four original archives | 59,524,112 | 59,547,656 | 59,547,656 | 654 |
| Four changed archives | 59,519,328 | 59,542,728 | 59,542,728 | 650 |
| Both archive sets | 119,043,440 | 118,818,263 | 69,840,898 | 1,304 |
| Two compiler binaries | 74,167,607 | 72,153,573 | 68,312,942 | 906 |

The joint archive result is dominated by two adjacent versions of
large packages. With one version there was no payload sharing at this
granularity. Neither result predicts a typical LoGOs cache. If the
build already reuses an unchanged archive, there is no second copy
from which to recover bytes.

[BuildBuddy's Bazel experiment](https://www.buildbuddy.io/blog/content-defined-chunking/)
motivates measuring large outputs. [Gregoriadis et al.](https://arxiv.org/abs/2610.13704)
explain why the actual chunk sizes matter. The pilot uses a simple Gear
model with its own parameters.

## Measure Linux file allocation

Use the optional test below to compare independent whole files with a
layout that stores each unique chunk in its own file. Supply immutable
copies only. The test creates temporary files under `TMPDIR`. Put that
directory on the filesystem under test and leave room for the baseline
and both layouts. The test deletes its temporary trees on completion.

```sh
: "${work:?set work to the snapshot directory}"
d=logos-doc/measurements/cache-chunks
mkdir -p "$work/tmp"
go test -c -o "$work/blocks" "$d/main.go" "$d/main_test.go" "$d/layout_linux_test.go"
TMPDIR="$work/tmp" "$work/blocks" -test.v -test.run '^TestSnapshotBlocks$' -- "$work"/before/*.a
TMPDIR="$work/tmp" "$work/blocks" -test.v -test.run '^TestSnapshotBlocks$' -- "$work"/before/*.a "$work"/after/*.a
```

Without paths, the test uses a small file, a large file with repeated
chunks and a duplicate input. It checks the logical estimate and reads
each eligible output back through its manifest to verify the file digest.

Each output row reports bytes. `logical` uses the existing estimate.
The other columns sum `st_blocks * 512` after a file sync.

- `whole` counts one complete file per distinct output.
- `loose` counts unique chunk files and one manifest per eligible output.
  Small files stay whole.
- `retained` adds a complete copy of each eligible output to `loose`.
  This models clients that still require every original path.

### Linux pilot

Go 1.27.3 linux/amd64, 4 KiB filesystem blocks. The inputs were the
compiler, linker and cache package test binary from three independent
before/after experiments against [dfce8d6fa3](https://github.com/gosuda/LoGOs/commit/dfce8d6fa31328a4c3d2fe53bce5b382269c0d6e).
The overlays were [small CSE](https://github.com/gosuda/LoGOs/pull/898),
[external driver probes](https://github.com/gosuda/LoGOs/pull/892) and
[admission accounting](https://github.com/gosuda/LoGOs/pull/897).
The cache test binary included the same regression tests on both sides.
These are selected binaries, not a sample of a user's live cache.

| Files | Whole | Fixed loose | Gear loose | Gear retained |
| --- | ---: | ---: | ---: | ---: |
| Three baseline binaries | 55,099,392 | 55,386,112 | 56,385,536 | 111,484,928 |
| Three pairs | 110,223,360 | 109,985,792 | 103,190,528 | 213,413,888 |

With one version, Gear used 2.33% more allocated space than whole files.
With both versions, it saved 6.38% if no original was retained. Its
logical estimate for the six files was 100,815,711 bytes. Keeping all
originals used 93.62% more space than the whole-file baseline. Measure
actual retention before adopting this layout.

These totals exclude directory blocks, external indexes, filesystem
metadata outside the files and restore latency. Shared extents can also
make allocated blocks differ from physical device usage. For comparison,
[EngFlow's LLVM study](https://blog.engflow.com/2026/07/15/reduce-llvm-build-artifact-storage-costs-by-50-with-content-defined-chunking/)
measured remote storage growth. [LLVM's on-disk CAS](https://llvm.org/doxygen/OnDiskGraphDB_8cpp_source.html)
can pool smaller records. Neither layout is simulated here.
