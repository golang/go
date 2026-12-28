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
