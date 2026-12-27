# <a name="logos"></a><picture><source media="(max-width: 560px)" srcset="logos-doc/readme-banner-mobile.webp"><img alt="LoGOs" src="logos-doc/readme-banner.webp"></picture>

**A better Go compiler. A modern take on Go.**

Build your existing Go projects without changing a line of code, or adopt the LoGOs language one module at a time.

[![CI](https://github.com/gosuda/LoGOs/actions/workflows/ci.yml/badge.svg)](https://github.com/gosuda/LoGOs/actions/workflows/ci.yml) [![Latest release](https://img.shields.io/github/v/release/gosuda/LoGOs)](https://github.com/gosuda/LoGOs/releases/latest) [![License: BSD-3-Clause](https://img.shields.io/badge/license-BSD--3--Clause-blue.svg?style=flat)](LICENSE)

**[Download the SDK](#prebuilt-sdk)** · [Quick start](#quick-start) · [Language specification](logos-doc/SPEC.md) · [Ask a question](https://github.com/gosuda/LoGOs/discussions)

LoGOs is a fork of [Go 1.27.5](VERSION). The SDK includes both `go` and `logos`.

- **Go projects:** Try `go test -O=3 ./...` with the SDK's `go` command. Run `logos lint ./...` for checks that apply to both languages.
- **LoGOs projects:** Keep `.lgo` files in their own module and import Go packages as usual. The compiler requires [structured concurrency](#structured-concurrency), and `logos lint` runs the [full set of checks](#compiler-lints-and-zero-alloc-checks).
- **Back to Go:** [Run `logos eject`](#eject-to-standard-go) to generate a standard Go module without changing the original files.

In a `.lgo` file, `?` returns the error if `strconv.Atoi` fails. Otherwise, `n` gets the parsed integer.

```go
package main

import (
	"fmt"
	"strconv"
)

func double(s string) (int, error) {
	n := strconv.Atoi(s)?
	return 2 * n, nil
}

func main() { fmt.Println(double("21")) } // 42 <nil>
```

Contents: [Install](#install) | [Quick start](#quick-start) | [Features](#features) | [Usage](#usage) | [Commands and options](#commands-and-options) | [Configuration](#configuration) | [Development](#development) | [License](#license)

## Install

### Prebuilt SDK

Choose the LoGOs v0.2.0 archive for your operating system and processor. The SDK includes Go. Choose x86-64 (`amd64`) for Intel or AMD processors and ARM64 for Apple silicon or other 64-bit Arm processors.

- [Linux x86-64 (.tar.gz)](https://github.com/gosuda/LoGOs/releases/download/v0.2.0/logos-0.2.0-linux-amd64.tar.gz)
- [Linux ARM64 (.tar.gz)](https://github.com/gosuda/LoGOs/releases/download/v0.2.0/logos-0.2.0-linux-arm64.tar.gz)
- [macOS x86-64 (.tar.gz)](https://github.com/gosuda/LoGOs/releases/download/v0.2.0/logos-0.2.0-darwin-amd64.tar.gz)
- [macOS ARM64 (.tar.gz)](https://github.com/gosuda/LoGOs/releases/download/v0.2.0/logos-0.2.0-darwin-arm64.tar.gz)
- [Windows x86-64 (.zip)](https://github.com/gosuda/LoGOs/releases/download/v0.2.0/logos-0.2.0-windows-amd64.zip)
- [Windows ARM64 (.zip)](https://github.com/gosuda/LoGOs/releases/download/v0.2.0/logos-0.2.0-windows-arm64.zip)

Download [SHA256SUMS for v0.2.0](https://github.com/gosuda/LoGOs/releases/download/v0.2.0/SHA256SUMS) and check the archive before extracting it. If the checksum differs, stop and download both files again from the same release.

The same release also has binary-only archives `logos-go-0.2.0-<os>-<arch>` (built by Go) and `logos-bootstrap-0.2.0-<os>-<arch>` (built by LoGOs itself at -O=3), `.tar.gz` or `.zip` on Windows, holding only `logos` and LICENSE; they need `GOROOT` set to an extracted SDK of the same version.

For the [latest release](https://github.com/gosuda/LoGOs/releases/latest), choose a `logos-0.` SDK archive, not **Source code**. The [v0.2.0 release notes](https://github.com/gosuda/LoGOs/releases/tag/v0.2.0) list Linux x86-64 as smoke-tested. The other SDK builds were cross-compiled and inspected.

**Linux x86-64:** open Bash in the folder with both downloads. The commands use `awk`, `sha256sum`, and `tar`. They install into a new directory and set `PATH` only for this shell.

```sh
archive=logos-0.2.0-linux-amd64.tar.gz
sdk="$HOME/sdk/LoGOs-0.2.0"
awk -v file="$archive" '$2 == file' SHA256SUMS | sha256sum -c - &&
  mkdir -p "$HOME/sdk" &&
  mkdir "$sdk" &&
  tar -xzf "$archive" -C "$sdk" --strip-components=1 &&
  unset GOROOT &&
  export PATH="$sdk/bin:$PATH" GOTOOLCHAIN=local &&
  logos version
```

**Other platforms:** extract the entire SDK into a new directory. Put its `bin` directory first on `PATH`, unset any `GOROOT` pointing elsewhere, and set `GOTOOLCHAIN=local` for this shell.

`logos version` reports the SDK's Go version, for example `logos version go1.27.5 linux/amd64`. If the shell cannot find `logos`, check that the SDK's `bin` directory comes first on `PATH`. Continue to [Quick start](#quick-start).

### Build from source

To work on the toolchain or try changes since the latest release, use Git, Bash, and upstream Go 1.27.5:

```sh
mkdir -p "$HOME/sdk"
git clone --depth 1 https://github.com/gosuda/LoGOs.git "$HOME/sdk/LoGOs"
cd "$HOME/sdk/LoGOs"
unset GOROOT GOTOOLCHAIN
upstream_go=$(command -v go)
bootstrap_root=$(env -u GOROOT GOTOOLCHAIN=local "$upstream_go" env GOROOT)
(cd src && GOROOT_BOOTSTRAP="$bootstrap_root" ./make.bash)
export GOROOT="$PWD"
export PATH="$GOROOT/bin:$PATH"
export GOTOOLCHAIN=local
logos version
```

- CI builds LoGOs with upstream Go 1.27.5.
- If `go` is missing or points to LoGOs, skip the assignments to `upstream_go` and `bootstrap_root`. Set `bootstrap_root` to the absolute path of your upstream Go installation instead.
- `./make.bash` installs `bin/go` and `bin/logos` inside the checkout. Export `GOROOT`, `PATH`, and `GOTOOLCHAIN=local` in each shell that uses them.

<details>
<summary>Install locations, module caches, and upgrades</summary>

- `logos install` writes binaries into `GOBIN`, or into the `bin` directory of `logos env GOPATH`. That default `GOPATH` is `~/LoGOs` while plain `go` keeps `~/go`. Add `~/LoGOs/bin` to `PATH` to run installed tools, and note that an earlier `~/go/bin` entry on `PATH` shadows a same-named binary in `~/LoGOs/bin`.
- `logos` shares Go's user env file, so a saved `GOPATH`, `GOMODCACHE`, or `GOBIN` applies to both commands. By default, `go mod download` and `logos mod download` fill separate caches; run `logos mod download` before offline builds. If `~/LoGOs` is the running toolchain root, `logos` sets no default `GOPATH`, matching Go's rule for `~/go`.
- [README.go.md](README.go.md) is the retained upstream Go README; it does not document a LoGOs binary installer.

> Upgrade note: an older checkout at `~/LoGOs` sits at the default `GOPATH` of a new toolchain installed elsewhere. `logos install` then writes to `~/LoGOs/bin`, and `logos mod download` and `logos clean -modcache` use `~/LoGOs/pkg/mod`. Move the old checkout out of `~/LoGOs`, or set `GOPATH` (or `GOBIN` and `GOMODCACHE`), before installing or cleaning.

</details>

## Quick start

[Install the SDK](#install) and use the same shell so `go` and `logos` both come from the SDK. The shell examples use Bash.

**Existing Go project:** run these commands in the directory containing `go.mod`. You can keep your `.go` files unchanged.

```sh
go test -O=3 ./...
logos lint ./...
```

`go test` reports the result for each package. If `logos lint` exits without output, it found no issues. See [compiler lints](#compiler-lints-and-zero-alloc-checks) for diagnostic settings.

**New LoGOs project:** the Bash example creates a temporary module outside the SDK, parses `"21"`, and doubles the result.

If you don't use Bash, save the [opening example](#logos) as `main.lgo` in an empty directory. In that directory, run `logos mod init example.com/hello` and then `logos run .` instead of the block below.

```sh
hello=$(mktemp -d) && cd "$hello"
logos mod init example.com/hello
cat > main.lgo <<'EOF'
package main

import (
	"fmt"
	"strconv"
)

func double(s string) (int, error) {
	n := strconv.Atoi(s)?
	return 2 * n, nil
}

func main() {
	fmt.Println(double("21"))
}
EOF
logos run .
```

Output:

```text
42 <nil>
```

The result is `42`. The second value, `<nil>`, means the conversion returned no error.

To install and run the program from `GOBIN` in Bash:

```sh
logos install .
"$(logos env GOBIN)/hello"
```

Output:

```text
42 <nil>
```

Next steps:

- See [Features](#features) or read the [order service example](test/logos/example/order_service.lgo).
- Convert this module to plain Go in [Eject to standard Go](#eject-to-standard-go).
- Read the full rules in the [language specification](logos-doc/SPEC.md).

## Features

### Error propagation and cleanup

`?` unwraps every non-error result from a call whose last result is `error`. When that error is non-nil, the enclosing function returns zero values plus the error.

```go
package main

import (
	"fmt"
	"strconv"
)

func parsePair(raw string) (sum int, err error) {
	n := strconv.Atoi(raw)?
	defer cleanup()?
	return n + n, nil
}

func cleanup() error { return nil }

func main() {
	fmt.Println(parsePair("21"))
}
```

Output:

```text
42 <nil>
```

`defer f()?` joins a cleanup error into the return error. `errdefer f()` runs only when the function returns a non-nil error, panics, or exits via `runtime.Goexit`. Deferred calls run last in, first out, and `scope defer` runs cleanup at block exit, including each loop iteration.

### Non-nil pointers and options

`*T` declared in `.lgo` is non-nil. Pointers coming from imported Go packages can be nil, so the compiler requires a `nil` check before you dereference them. `T?` marks an optional value and supports optional chaining (`?.`) and default coalescing (`??`). `&expr` gives a non-addressable value a fresh pointer on each evaluation.

### Closed unions and property interfaces

A closed union is an interface with a finite member list. A type switch expression without `default` must handle every member and `nil`.

```go
package main

import "fmt"

type Value interface {
	int | string
}

func tag(v Value) string {
	return switch v.(type) {
	case int => "int"
	case string => "str"
	case nil => "nil"
	}
}

func main() {
	var v Value = 7
	fmt.Println(tag(v))
	var z Value
	fmt.Println(tag(z))
}
```

Output:

```text
int
nil
```

A property interface declares field-style contracts, and a struct satisfies one through an explicit `: I` declaration:

```go
package main

import "fmt"

type Creature interface {
	const Name string
	HP int
}

type Monster struct : Creature {
	Name string
	HP   int
}

func main() {
	m := &Monster{Name: "orc", HP: 7}
	m.HP += 5
	fmt.Println(m.Name, m.HP)
}
```

Output:

```text
orc 12
```

A read-write property requires a pointer. Go importers see generated getter and setter methods, while `.lgo` code reads and writes `m.HP` directly.

### Structured concurrency

`go group` keeps child goroutines inside one block, joins them before the block exits, cancels siblings after the first error or panic, and caps concurrency with `limit`.

```go
package main

import (
	"context"
	"fmt"

	"logos/sync"
)

func run(ctx context.Context) error {
	var c sync.Locked[int]
	go group (ctx, limit = 8) {
		for _, x := range []int{10, 20, 30} {
			go {
				c.WithLock(s => { *s += x })
			}
		}
	}
	var res int
	c.WithLock(s => { res = *s })
	fmt.Println("sum:", res)
	return nil
}

func main() {
	if err := run(context.Background()); err != nil {
		panic(err)
	}
}
```

Output:

```text
sum: 60
```

`logos/sync.Locked[T]` pairs a value with its mutex and exposes it through `WithLock`. `Hot[T]` atomically publishes read-mostly values. A bare `go` statement in `.lgo` outside a group is a compile error.

### Compile-time evaluation and static data

`const if`, `const for`, and `const switch T` move type and field decisions into compilation. `const for` unrolls over a struct's fields in declaration order:

```go
package main

import (
	"comptime"
	"fmt"
)

type Src struct{ X int }
type Dst struct{ X int }

func copyFields[D, S any](dst *D, src *S) {
	const for _, f := range comptime.Fields[D]() {
		dst.[f] = src.[f]
	}
}

func main() {
	var d Dst
	copyFields(&d, &Src{X: 7})
	fmt.Println(d.X)
}
```

Output:

```text
7
```

`const switch T` picks the first matching case, and a case can list multiple types. Exact cases match by type identity, while a `~` case matches an underlying basic type, slice, or map (so `~[]string` matches `type Names []string`, not `[]Name` for `type Name string`). Interface cases expose interface methods, `default` matches any type at its position, and execution continues after the switch if nothing matches.

In a generic function, `const switch T` can match `case ~[]E:` at run time when `T` and `E` are type parameters. For a compile-time match such as `const switch Names`, use concrete element and key types on both sides.

- A `const` view reads a slice, pointer, map, or composite without permitting writes through that name. `logos/rt.Freeze` deep-copies a value and returns a protected view so later writes to the source cannot alter it.
- `const` composites and `const` maps live in read-only storage, lowering map lookups to a switch or constant-time perfect-hash table with no run-time map allocation.
- Static JSON and binary methods generate marshalers for eligible `.lgo` structs with no call-site rewrite.

### Tuples, chains, and fixed-array math

Capture multiple function results as a named tuple, store or pass it, destructure it, or read its fields by name:

```go
package main

import "fmt"

func resolve(service string) (host string, port int) {
	return "api.example.com", 443
}

func main() {
	api := resolve("api")
	fmt.Println(api.host, api.port)
	host, port := api
	fmt.Println(host, port)
}
```

Output:

```text
api.example.com 443
api.example.com 443
```

Fixed-size numeric arrays support element-wise `+`, `-`, `*`, `/`, `&`, `|`, and `^`, plus `.sum()`, `.min()`, `.max()`, and `.dot()`:

```go
package main

import "fmt"

func main() {
	a := [4]float64{1, 2, 3, 4}
	b := [4]float64{5, 6, 7, 8}
	fmt.Println(a + b, a.dot(b))
}
```

Output:

```text
[6 8 10 12] 70
```

Array operators work on power-of-two arrays up to 64 bytes. With `GOEXPERIMENT=simd`, supported shapes lower through `simd/archsimd` behind a CPU feature check; otherwise the compiler emits unrolled scalar code with the same numeric result.

| Feature | What it does |
| --- | --- |
| Target-typed lambdas and fused chains | Write `x => x + 1` and chain `.filter()`, `.map()`, `.take()`, and `.drop()` into one fused loop. |
| String interpolation | `$"user {name}: {count}"` evaluates supported values once, left to right. |
| Struct defaults and spread | `type Cfg struct { Port int = 8080 }` fills omitted fields in `.lgo` literals; `S{A: 1, ..src()}` copies matching fields. |
| `yield` generators | Write `iter.Seq` and `iter.Seq2` generators without returning a closure literal. |
| Optimization levels | `-O=0` to `-O=3` and `-O=s` apply to Go and LoGOs packages; `-O=3` adds bounded scalar analysis. |
| Automatic vectorization | Vectorizes eligible integer loops under `GOEXPERIMENT=simd` on supported targets while keeping scalar semantics. |
| WASM profile | Activates for `GOOS=js GOARCH=wasm` and `GOOS=wasip1 GOARCH=wasm` under `logos` and writes `<name>.loader.mjs` by default. |
| `logos/*` standard packages | Ships `logos/sync`, `logos/arena`, `logos/io`, `logos/json`, `logos/binary`, `logos/expect`, `logos/proc`, and Linux `amd64`/`arm64` `logos/linux` (owned file descriptors and `waitid` child waits). |

See [test/logos/example/order_service.lgo](test/logos/example/order_service.lgo) for a complete end-to-end program combining these forms.

## Usage

Use `logos` on a LoGOs or Go module the same way you use `go` on a Go module: `logos mod init`, `logos build`, `logos run`, `logos test`, `logos list`, and `logos get` match their Go counterparts.

### Plain Go modules without LoGOs syntax

You can use this toolchain on standard `.go` projects without writing any `.lgo` files:

```sh
go build -O=3 ./...
logos build ./...
logos lint ./...
```

- Plain `go` keeps upstream Go language semantics and reads no `logos.toml`. Opt into compiler and runtime improvements with flags (`-O=0` to `-O=3`, `-O=s`, `--wasm-features`) and `GOEXPERIMENT` (`logosarena`, `logosstack`, `simd`, `logosfastcgo`).
- `logos` builds Go modules with Go language semantics (no `.lgo` type rules and no default build lints beyond author `//logos:zeroalloc` directives). It still applies `logos.toml` `[build]` settings (except `cgo`), `[capabilities]` audits, and language-neutral rules under `logos lint`.
- When cgo is enabled, `CC` is unset, and the default C compiler is missing, both `go` and `logos` automatically invoke `zig cc` for the target `GOOS`/`GOARCH` when `zig` is on `PATH`.
- `logos context <pkg>#<symbol>` and `logos lsp` work on plain `.go` packages as well as `.lgo` packages.

### Module and Go interop rules

- Every module and every package holds one language only, either `.lgo` files or `.go` files. A `go.work` workspace can combine Go modules and LoGOs modules.
- A `.lgo` package can import any Go package, and a `.go` package can import any `.lgo` package under `logos`.
- Plain `go` ignores `.lgo` files when loading packages. `go version`, `go env`, `go bug`, and `go telemetry` always keep upstream text; `go fmt` formats `.go` files and ignores `.lgo` files without relaunching; `go help` keeps upstream text except when its topic is a LoGOs-only subcommand. The standard library and explicit source-file arguments never trigger a relaunch.
- Invoked as `go`, the binary relaunches once as `logos` before toolchain selection when any of these conditions hold:
  - You pass a LoGOs-only subcommand, or pass `-pedantic` or `-json-diagnostics` alongside a LoGOs marker or directory.
  - `logos.toml` sits next to `go.mod` in the active module or workspace (honoring `-overlay` on the command line or in `GOFLAGS`).
  - The working directory, a named directory, `all`, `./...`, or a package pattern maps onto a main-module directory holding LoGOs sources and no `.go` files (skipping flag arguments and `go.mod` `ignore` paths, and counting `vendor` only when named).
  - During package loading, an import has no Go provider and resolves to one LoGOs-only candidate directory (or one module root for a `...` pattern).
- In `logos` mode, the command never switches to a stock Go toolchain. Child processes started by `logos run` or `logos test` receive the effective `-O` level in `LOGOS_OPT_LEVEL`, resolved from the `-O` flag, then `LOGOS_OPT_LEVEL`, then the main module's `logos.toml`.

### Eject to standard Go

`logos eject` converts every `.lgo` file into a `.go` file with comments preserved, copies LoGOs dependency modules under `_logos_deps`, and places the shared support module under `_logos_deps/rt` as `github.com/gosuda/loGos/rt`. The output builds with upstream Go 1.27.5 or newer.

From the [quick start](#quick-start) module, write the result to a new directory:

```sh
output=$(mktemp -d) && logos eject -o "$output" && printf '%s\n' "$output"
```

In a shell with upstream Go on `PATH` and no LoGOs `GOROOT`, change to the printed directory and run:

```sh
go run .
```

Output:

```text
42 <nil>
```

`DIR` must not exist or must be empty. Ejection leaves source files unchanged and skips `DIR` if you nest it inside the module, though placing `DIR` outside the module keeps your working tree clean.

### Compiler lints and zero-alloc checks

```sh
logos lint ./...
logos lint --pedantic --json-diagnostics ./...
```

`logos lint` checks packages in the main module only. It runs all rules on `.lgo` packages and language-neutral rules on `.go` packages, then stops before code generation. `--pedantic` raises the pedantic group from `allow` to `warn`, and `--json-diagnostics` prints one JSON object per diagnostic on stderr.

A `//logos:allow(<rule>)` comment above a statement or declaration silences a `deny` or `warn` rule, and cannot silence a `forbid` rule in `.lgo` source.

A `//logos:zeroalloc` comment directly above a function declaration fails compilation with `[perf::zeroalloc_violation]` if the function, its function literals, inlined code, `make(chan T)`, or a function it calls allocates on the heap. Use `//logos:zeroalloc local` to restrict the check to the function, its literals, and inlined bodies. The check ignores run-time growth fallbacks such as `append` past capacity or map growth.

### Concurrency monitor and Go migration

Run a program or test suite under the concurrency monitor to detect lock-order inversions, stalled group children, goroutine leaks, long lock holds, and unbounded groups:

```sh
logos conc test ./...
logos conc run -stall 2s -hold 50ms .
```

Use `-shake [seed]` to perturb schedules, `--fix` to rewrite provable stalled channel receives in `.lgo` files, or `--ai-patch` to print patch briefs without modifying files.

Preview Go-to-LoGOs migration rewrites with `logos next`:

```sh
logos next
logos next --fix | git apply
logos next --ai-patch
```

`logos next` prints a unified diff without editing files. `--fix` validates a staged build and prints a patch for `git apply` without modifying module files. `--ai-patch` writes and prints `next_tasks.json` without renaming `.go` sources.

### Agent skills

Install the official skill plugin for your coding agent.

Claude Code (downloads the full repository):

```sh
claude plugin marketplace add gosuda/LoGOs
claude plugin install logos@logos
```

Codex (sparse fetch of the plugin and catalog):

```sh
codex plugin marketplace add gosuda/LoGOs --sparse plugins/logos --sparse .claude-plugin
codex plugin add logos@logos
```

Antigravity (from the root of this checkout):

```sh
agy plugin install ./plugins/logos
```

Copy [the project instructions template](plugins/logos/templates/AGENTS.md) into `AGENTS.md` in your LoGOs repository, or merge it if an `AGENTS.md` already exists.

| Skill | Use it to |
| --- | --- |
| `logos` | Write, build, test, and eject LoGOs code. |
| `logos-from-go` | Migrate a Go module or package to LoGOs. |
| `logos-review` | Check `.lgo` code or diffs against compiler rules. |
| `logos-concurrency` | Diagnose running groups and locks with `logos conc`. |
| `logos-performance` | Measure and tune build or execution time. |
| `building-logos-first-from-go` | Build the initial toolchain using upstream Go. |
| `bootstrapping-logos` | Rebuild `logos` with LoGOs itself at `-O=3`. |
| `dogfooding-logos` | Install and test the bootstrapped `logos` binary. |
| `updating-logos-baseline-go-version` | Update the upstream Go baseline version. |

## Commands and options

| Command | Purpose |
| --- | --- |
| `logos build [-O=0..3\|s] [--pedantic] [--json-diagnostics] [-wasm-loader=bool] [--emit-go=DIR]` | Compile packages with optimization, lint, WASM loader, or eject flags. |
| `logos bind [-target android\|ios\|c\|cpp\|rust\|python\|nodejs] [-format aar\|jni-source\|xcframework\|swift-package\|shared\|static\|addon\|source] -o out package` | Generate Kotlin or Swift mobile bindings and native C, C++20, Rust, Python, or Node.js bindings and libraries for a package. |
| `logos conc run\|test [-stall d] [-hold d] [-shake [seed]] [--json-diagnostics] [--fix \| --ai-patch]` | Monitor a running program or tests for concurrency faults. |
| `logos context <pkg>#<symbol>` | Print one declaration and one level of signatures without bodies. |
| `logos eject [-o DIR]` | Write a standalone standard Go copy of the main module to `DIR`. |
| `logos lint [build flags] [--pedantic] [--json-diagnostics] [packages]` | Run compiler lints and escape analysis without emitting binaries. |
| `logos lsp` | Run the Language Server Protocol proxy over stdio through `gopls`. |
| `logos next [--fix \| --ai-patch]` | Preview Go-to-LoGOs rewrites or emit migration tasks. |
| `logos bug` | Opens a report URL containing environment details. To share only selected diagnostics, use the [issue chooser](https://github.com/gosuda/LoGOs/issues/new/choose) instead. |

Each generated iOS binding embeds one Go runtime archive. Do not link two separately generated iOS bindings into one app because their runtime symbols conflict; place APIs that must coexist behind one facade package and bind that facade until combined multi-package builds are supported.

Run `logos help <command>` for full flag details on any command.

## Configuration

Place `logos.toml` next to `go.mod` in the main module. Plain `go` ignores `logos.toml`. When the file is absent, `logos` applies defaults for every key; unknown tables or keys fail with `logos.toml:<line>:<col>`.

```toml
[project]
strict_files = [".lgo"]

[build]
cgo = "forbid"
opt_level = "O2"
target_cpu = "deterministic"
arena = true

[capabilities]
transitive_reflect = "warn"
transitive_exec = "deny"
transitive_net = "deny"
transitive_unsafe = "allow"

[lints]
correctness = "forbid"
concurrency = "forbid"
slop = "deny"
complexity = "deny"
```

- `[project]`: `strict_files` selects enabled LoGOs source extensions (default: all four).
- `[build]`: `cgo` (`"forbid"` default in `.lgo` modules, `"restricted"` with `cgo_allowlist`, or `"allow"`), `opt_level` (`"O2"` default, overridden by `-O` or `LOGOS_OPT_LEVEL`), `target_cpu` (`"deterministic"` setting `GOAMD64=v3` and `GOARM64=v8.2`, `"baseline"`, or `"native"`), and `arena` (`true` default, which turns on `GOEXPERIMENT=logosarena`).
- `[capabilities]`: severities (`"deny"`, `"warn"`, `"allow"`) and `*_allowlist` globs for `transitive_reflect`, `transitive_exec`, `transitive_net`, and `transitive_unsafe` (covering `unsafe`, assembly files, and precompiled objects).
- `[lints]` and `[lints.thresholds]`: severities (`"forbid"`, `"deny"`, `"warn"`, `"allow"`) across all nine rule groups (`correctness`, `concurrency`, `slop`, `complexity`, `perf`, `style`, `suspicious`, `portability`, `pedantic`) and five numeric limits (`max_nesting_depth = 3`, `max_cognitive_complexity = 15`, `max_function_lines = 60`, `max_function_params = 4`, `max_ctfe_steps = 100000`).

See the full documentation in the repository:

- [Language specification](logos-doc/SPEC.md): normative contract for all language forms, `logos.toml`, and ejection.
- [Implementation plan and milestone map](logos-doc/IMPLEMENTATION.md): shipped slices, gates, and build-plan details.
- [Build and compiler proposals](logos-doc/BUILD-PROPOSALS.md): proposed changes and the checks that distinguish them from existing behavior.
- [AGENTS.md](AGENTS.md): repository commands, test entry points, and fork workflow.
- [Upstream Go README](README.go.md): retained README for the upstream Go base.

## Development

Build the toolchain from a [source checkout](#build-from-source), then run focused checks from the repository root:

```sh
export GOROOT="$PWD"
export PATH="$GOROOT/bin:$PATH"
export GOTOOLCHAIN=local
(cd src && go test -count=1 cmd/internal/testdir -run 'Test/logos/')
(cd src && go test -count=1 -short cmd/compile/internal/types2 -run TestLogos)
(cd src && go test -count=1 cmd/go -run 'Script/^logos_')
```

Run `(cd src && ./run.bash --no-rebuild)` for the full regression gate.

### Contributing

Read [Contributing to LoGOs](CONTRIBUTING.md) for the pull request workflow. [Report a bug](https://github.com/gosuda/LoGOs/issues/new/choose), [ask a question](https://github.com/gosuda/LoGOs/discussions), or [report a security issue privately](SECURITY.md).

## License

LoGOs additions and toolchain modifications use the BSD-3-Clause license, matching the standard Go source. See [LICENSE](LICENSE) for the full text.

The banner adapts the Go gopher by [Renee French](https://reneefrench.blogspot.com/), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

[![Built with Depot](https://depot.dev/badges/built-with-depot.svg)](https://depot.dev?utm_source=gosuda)
