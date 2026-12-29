# Compile-Time Reflection Metadata & Automatic Reflection Binary Optimization

Normative specification addendum for virtual `package "comptime"` type metadata
intrinsics, `const if` kind predicates, `logos.toml` `[build] reflect_opt`,
`logos lint` (`perf::static_reflect`), and `logos next` (`reflect-comptime`),
extending `SPEC.md` Section 7 (`T-205`, virtual `package "comptime"`), Section
10 (`logos.toml`), Section 11 (`logos eject`), and `IMPLEMENTATION.md` Table T.

## 1. Virtual `package "comptime"` Extensions (`T-205`)

### 1.1 Type Metadata & Relational Constant Intrinsics

In `.lgo` files importing `"comptime"`, the following zero-argument generic
functions evaluate at compile time to untyped Go constants matching `reflect`
runtime metadata without retaining runtime `reflect` descriptors or linking
`package reflect`:

| Intrinsic | Constant Kind | Semantics |
| --- | --- | --- |
| `comptime.TypeName[T]()` | untyped `string` | Mirrors `reflect.TypeFor[T]().Name()` (`""` for unnamed composite types; unqualified identifier or instantiated name for defined types). Rejects unspellable dynamic local types inside generic functions (`[comptime::unspellable_type]`). |
| `comptime.TypeString[T]()` | untyped `string` | Mirrors `reflect.TypeFor[T]().String()` (package-name qualified at top level, full import-path qualified inside generic type arguments). Rejects types whose runtime display string cannot be determined statically (`[comptime::unspellable_type]`). |
| `comptime.PkgPath[T]()` | untyped `string` | Mirrors `reflect.TypeFor[T]().PkgPath()` (defining package import path for defined types, `"unsafe"` for `unsafe.Pointer`, `"logos/rt"` for boxed options, `""` for predeclared and unnamed composite types). |
| `comptime.KindString[T]()` | untyped `string` | Mirrors `reflect.TypeFor[T]().Kind().String()` (`"ptr"` for pointers and bare pointer options, `"struct"` for structs, tuples, and boxed options, `"uint8"` for `byte`, `"int32"` for `rune`, `"unsafe.Pointer"` for `unsafe.Pointer`, etc.). |
| `comptime.Comparable[T]()` | untyped `bool` | Mirrors `reflect.TypeFor[T]().Comparable()` across basic, pointer, channel, interface, array, struct, option, and tuple types. |
| `comptime.NumField[T]()` | untyped `int` | Mirrors `reflect.TypeFor[T]().NumField()` on struct (and tuple) underlying types; rejects non-struct concrete types with `[comptime::not_struct]`. |
| `comptime.Bits[T]()` | untyped `int` | Mirrors `reflect.TypeFor[T]().Bits()` on integer, floating-point, and complex underlying types; rejects non-numeric concrete types with `[comptime::not_numeric]`. |
| `comptime.Implements[T, I]()` | untyped `bool` | Mirrors `reflect.TypeFor[T]().Implements(reflect.TypeFor[I]())`; rejects non-interface second type arguments `I` with `[comptime::not_interface]`. |
| `comptime.AssignableTo[T, U]()` | untyped `bool` | Mirrors `reflect.TypeFor[T]().AssignableTo(reflect.TypeFor[U]())` (including channel direction assignability, struct tag identity, and interface implementation). |
| `comptime.ConvertibleTo[T, U]()` | untyped `bool` | Mirrors `reflect.TypeFor[T]().ConvertibleTo(reflect.TypeFor[U]())` (including numeric/string/slice/array conversions, tag-ignoring struct/pointer conversions, and interface implementation). |

**Option type arguments (`T?`)**:
- Every 1-type-argument and 2-type-argument `comptime` generic call and type form (`TypeName`, `TypeString`, `PkgPath`, `KindString`, `Comparable`, `NumField`, `Bits`, `Implements`, `AssignableTo`, `ConvertibleTo`, `SizeOf`, `AlignOf`, `HasPointers`, `HasUnexported`, `Len`, `Elem`, `IsStruct`, `IsArray`, `IsInterface`, `IsPointer`, `IsSlice`, `IsMap`, `IsChan`, `IsFunc`, `IsBasic`, `TypeOf`, and `Fields`) resolves postfix LoGOs option syntax (`T?`) via `syntax.LogosTypeArguments` before unpacking type arguments.

**Positions and `logos eject` lowering**:
- Concrete type arguments evaluate eagerly in any expression or `const`
  initializer and lower directly to Go constant literals during `logos eject`.
- Type-parameterized (`T`) and `const for` field-bound (`f.Type`) arguments
  defer inside comptime generic functions/methods (using dependent `Unknown`
  constants during generic declaration checks so arithmetic/division checks run
  at specialization), `const if` conditions, and `const for` bodies, folding to
  concrete constant literals in each expanded instantiation and unrolled
  iteration so zero `comptime.*` references survive `logos eject`.

### 1.2 `const if` Type-Kind Predicates

In `const if` condition expressions, virtual `package "comptime"` provides six
additional type-kind predicates alongside `IsStruct`, `IsArray`, and
`IsInterface`:

- `comptime.IsPointer[T]() bool`: true iff `T`'s underlying type (peeling
  `const` / readonly views) is a pointer type (`*U`).
- `comptime.IsSlice[T]() bool`: true iff `T`'s underlying type is a slice type
  (`[]U`).
- `comptime.IsMap[T]() bool`: true iff `T`'s underlying type is a map type
  (`map[K]V`).
- `comptime.IsChan[T]() bool`: true iff `T`'s underlying type is a channel type
  (`chan U`, `<-chan U`, or `chan<- U`).
- `comptime.IsFunc[T]() bool`: true iff `T`'s underlying type is a function
  signature (`func(...) ...`).
- `comptime.IsBasic[T]() bool`: true iff `T`'s underlying type is a predeclared
  basic scalar/string/`unsafe.Pointer` type (`bool`, integer, float, complex,
  `string`, or `unsafe.Pointer`).

Each predicate folds to an untyped boolean constant for concrete `T` and defers
per instantiation for type parameters and `const for` field types. Use outside
a `const if` condition fails with `[comptime::runtime_use]`.

## 2. Automatic Reflection Optimization (`[build] reflect_opt`)

### 2.1 Configuration & Activation Tiers

`logos.toml` accepts an optional boolean key `reflect_opt` in `[build]`:

```toml
[build]
reflect_opt = true # optional; defaults to true at O2, O3, and Os
```

- **Default (`reflect_opt` omitted)**: Enabled automatically under the `logos`
  driver at `-O=2` (the default `logos` tier), `-O=3`, and `-O=s`; disabled at
  `-O=1`, `-O=0`, and for all invocations of the plain `go` driver.
- **Explicit opt-in (`reflect_opt = true`)**: Enables optimization at `-O=1`,
  `-O=2`, `-O=3`, and `-O=s` under `logos` (remains disabled at `-O=0` for
  debugging fidelity and under plain `go`).
- **Explicit opt-out (`reflect_opt = false`)**: Disables compiler and linker
  reflection optimization at all optimization tiers.
- **Toolchain flags**: When active, `cmd/go` passes `-d=logosreflectopt=1` to
  `cmd/compile` (`>0` enables, `<=0` disables) on first-party / main-module
  packages (keeping `std` cache-shared and non-main-module transitive
  dependencies auditable under `[capabilities] transitive_reflect`) and
  `-logos.reflectopt` to `cmd/link`.

### 2.2 Transparent Compile-Time Lowering (`cmd/compile`) & Linker Pruning (`cmd/link`)

- **Compile-time folding**:
  - Folds static `reflect.TypeFor[T]()`, `reflect.TypeOf(concrete)`, and static
    composite type constructors (`PointerTo`, `PtrTo`, `SliceOf`, `ArrayOf`,
    `MapOf`, `ChanOf`), including `AssignableTo`, `ConvertibleTo`, `Implements`,
    `ChanDir`, and `OverflowInt`/`OverflowUint`/`OverflowFloat`.
  - Resolves `Type.Field(constIdx)`, `Type.FieldByIndex(constIntSlice)`, and
    `Type.FieldByName(constName)` (preserving BFS embedding and same-depth
    ambiguity annihilation), tracks `StructField` and `StructTag` locals, and
    folds `StructField` selectors/index queries plus 1-value `StructTag.Get` and
    2-value `f, ok := t.FieldByName(...)` and `val, ok := tag.Lookup(...)`.
  - Tracks provably non-nil fixed-address `reflect.ValueOf(&x).Elem()` and
    `reflect.Indirect(reflect.ValueOf(&x))` values, folds `CanAddr`/`CanSet`
    accurately, lowers `SetBool`/`SetInt`/`SetUint`/`SetFloat`/`SetComplex`/
    `SetString`/`SetZero`/`Set` directly to native assignments before escape
    analysis, and folds `reflect.New`/`Zero`/`ValueOf(...).Interface().(T)` and
    value-comparable blank-free `reflect.DeepEqual(a, b) -> a == b`.
- **Indexed method narrowing**: Resolves `reflect.Value.Method(constIdx)` and
  `reflect.Type.Method(constIdx)` on statically known receivers to
  `R_USENAMEDMETHOD` relocations instead of setting `AttrReflectMethod`.
- **Linker reflection deadcode (`-logos.reflectopt`)**:
  - Defers `R_METHODOFF` signature flooding unless a method-signature inspector
    is reachable.
  - Splits child `UsedInIface` propagation into two tiers: pointer-element-only
    propagation when only `internal/reflectlite` interface assignment/boxing is
    reachable (`errors.As`), and full composite child propagation only when
    `package reflect` interface-boxing or method-invocation helpers are
    reachable—eliminating dead nested struct/slice/map/func methods in
    `errors`/`sort`/`context` and scalar-only `reflect` binaries.
  - Omits `.typelink` entries when no typelink consumer (`PointerTo`, `SliceOf`,
    `MapOf`, `ChanOf`, `FuncOf`, `ArrayOf`, `StructOf`, `reflect.typelinks`) is
    reachable in static single-binary builds.

## 3. Source Migration & Linting (`logos lint` & `logos next`)

- **`perf::static_reflect` (`logos lint`)**: `LintOnly` warning rule on `.lgo`
  packages reporting static `reflect.TypeFor[T]()`, `reflect.TypeOf(pureExpr)`,
  `reflect.ValueOf(pureExpr).Type()`, and chained `.Elem()`/`.Key()`/`PointerTo`/
  `PtrTo`/`SliceOf` queries (including `.Kind().String()`, `.Bits()`,
  `.FieldAlign()`, `.Implements(u)`, `.AssignableTo(u)`, and
  `.ConvertibleTo(u)`) replaceable by `comptime.*`, spelling instantiated
  generics, channels, function signatures, `any`, and `unsafe.Pointer`, and
  emitting atomic import autofixes.
- **`reflect-comptime` (`logos next`)**: Rewrites eligible static `reflect`
  queries during `.go -> .lgo` migration (dropping `"reflect"` when all
  references are migrated, even across multi-reference queries) and emits
  `ai-patch` tasks when dynamic or non-rewritable `reflect` calls remain.
