# HTTP/2 server Date header: benchmark results

Compares the HTTP/2 server `Date` header generation in
`src/net/http/internal/http2/server.go`:

- **base**: `time.Now().UTC().Format(TimeFormat)` on every response
  (merge base with master, `d00c67f297`).
- **head**: `cachedDate()` (branch `optimize-http2-date`, `87232a30cc`), which
  formats at most once per second and shares the string via `atomic.Pointer`.

Environment: Apple M4 (10 cores), darwin/arm64, toolchain built from this tree
(`make.bash`), `-count 10 -benchtime 1s`, compared with `benchstat`.

Reproduce:

```sh
bench/http2-date/bench.sh        # optional args: count; env: BASE, BENCHTIME
```

Raw output is written to `bench/http2-date/out/` (git-ignored).

## Micro benchmark: `BenchmarkDate`

Both implementations measured in the same binary
(`src/net/http/internal/http2/cached_date_test.go`).

| Case     | Format (old) | Cached (new) | Change  |
|----------|-------------:|-------------:|--------:|
| serial   | 96.20 ns/op  | 28.77 ns/op  | -70%    |
| parallel | 23.25 ns/op  | 7.54 ns/op   | -68%    |
| B/op     | 32           | 0            | -100%   |
| allocs/op| 1            | 0            | -100%   |

The remaining ~29 ns in the cached path is mostly `time.Now()` itself.

## End-to-end: `net/http` `BenchmarkClientServer*/h2`

Real HTTP/2 over TLS on loopback (client + server in the same process),
base vs head:

```
                              │     base     │                head                 │
                              │    sec/op    │    sec/op     vs base               │
ClientServer/h2-10              88.91µ ±  0%   86.91µ ±  1%  -2.24% (p=0.000 n=10)
ClientServerParallel/4/h2-10    26.55µ ±  3%   26.11µ ±  3%       ~ (p=0.247 n=10)
ClientServerParallel/64/h2-10   32.45µ ± 21%   31.66µ ± 13%       ~ (p=0.165 n=10)
geomean                         42.47µ         41.57µ        -2.11%

                              │      base      │                 head                 │
                              │      B/op      │     B/op       vs base               │
ClientServer/h2-10               7.029Ki ±  0%   6.995Ki ±  0%  -0.49% (p=0.000 n=10)
ClientServerParallel/4/h2-10     7.394Ki ±  0%   7.335Ki ±  0%  -0.79% (p=0.000 n=10)
ClientServerParallel/64/h2-10   10.089Ki ± 23%   9.618Ki ± 22%       ~ (p=0.247 n=10)
geomean                          8.064Ki         7.902Ki        -2.00%

                              │    base     │                head                │
                              │  allocs/op  │  allocs/op   vs base               │
ClientServer/h2-10              63.00 ±  0%   62.00 ±  0%  -1.59% (p=0.000 n=10)
ClientServerParallel/4/h2-10    63.00 ±  0%   62.00 ±  0%  -1.59% (p=0.000 n=10)
ClientServerParallel/64/h2-10   83.50 ± 20%   79.50 ± 18%       ~ (p=0.118 n=10)
geomean                         69.20         67.36        -2.67%
```

## Conclusion

- Date generation itself is ~3.3x faster and allocation-free.
- End-to-end, each HTTP/2 response saves exactly one allocation (63 → 62) and
  sequential latency improves by 2.2% (statistically significant). The parallel
  cases trend the same way but stay within noise, since TLS, the client and
  loopback I/O dominate the per-request cost in this benchmark.
