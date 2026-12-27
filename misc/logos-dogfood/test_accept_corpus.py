# pyright: strict
"""Negative controls for corpus completeness and exact failed-load acceptance."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import unittest
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import pytest
from accept_corpus import CELLS, LOAD_MESSAGE, LOAD_PATH, accept, objects
from hypothesis import given
from hypothesis import strategies as st
from run import (
    Assessment,
    Case,
    Run,
    decode,
    environment,
    execute,
    file_hash,
    obj,
    strings,
    toolchain_identity,
)
from test_run import installed_driver


def manifest_cases() -> tuple[Case, ...]:
    rows = objects(decode(Path(__file__).with_name("corpus.json").read_text()))
    selected = {str(row["id"]): Case.parse(row) for row in rows}
    return selected["fixture-semantics"], replace(
        selected["decorder"], logos_policy="", logos_policy_sha256=""
    )


def run_record(root: Path, label: str, stdout: str, stderr: str, code: int) -> Run:
    out = root / f"{label}.stdout"
    err = root / f"{label}.stderr"
    out.write_text(stdout)
    err.write_text(stderr)
    return Run(
        ("/tool", "run"),
        str(root),
        {"GOMAXPROCS": "2"},
        code,
        False,
        "",
        0.01,
        str(out),
        str(err),
        file_hash(out),
        file_hash(err),
    )


def complete_report(root: Path, candidate: Path | None = None) -> dict[str, object]:
    rows: list[dict[str, object]] = []
    counts: dict[str, int] = {}
    drivers = {
        "oracle": installed_driver(root / "stock"),
        "go": candidate or installed_driver(root / "fork"),
        "logos": installed_driver(root / "fork", "logos"),
        "gglint": installed_driver(root / "lint", "gglint"),
    }
    tools = {name: str(path.resolve()) for name, path in drivers.items()}
    versions = {
        name: {
            "text": "go version go1.27.5 dogfood-fake",
            "toolchain": toolchain_identity(
                path.resolve(), {}, root, root / "tools" / f"{name}-identity"
            ),
            "run": asdict(
                run_record(
                    root, f"version-{name}", "go version go1.27.5 dogfood-fake\n", "", 0
                )
            ),
        }
        for name, path in drivers.items()
        if name != "gglint"
    }
    config_dir = root / "config"
    config_dir.mkdir(exist_ok=True)
    for case in manifest_cases():
        entries: list[dict[str, object]] = []
        for stage, mode in CELLS:
            stdout = stderr = ""
            code = 0
            lint = stage in ("gglint", "logos-lint")
            if case.id == "decorder":
                code = 1
                status = (
                    "load-failed"
                    if lint
                    else ("upstream-failed" if stage == "oracle" else "uncompared")
                )
                reason = (
                    "typecheck findings prevent complete analysis"
                    if stage == "gglint"
                    else "ordinary compiler errors prevent complete analysis"
                    if lint
                    else "oracle was not run or did not pass; inspect candidate exit status"
                    if stage != "oracle"
                    else ""
                )
                assessment = Assessment(status, reason, diagnostics=int(lint))
                if stage == "gglint":
                    stdout = json.dumps(
                        {
                            "mode": mode,
                            "findings": [
                                {
                                    "rule": "typecheck",
                                    "path": "/modules/" + LOAD_PATH,
                                    "line": 64,
                                    "column": 9,
                                    "message": LOAD_MESSAGE,
                                }
                            ],
                        }
                    )
                    stderr = "gglint: config config.toml\n"
                elif lint:
                    stderr = (
                        Path(__file__)
                        .with_name("testdata")
                        .joinpath("compiler-error.jsonl")
                        .read_text()
                    )
                else:
                    stderr = (
                        "# golang.org/x/tools/internal/tokeninternal\n/modules/"
                        + LOAD_PATH
                        + ":64:9: "
                        + LOAD_MESSAGE
                        + "\n"
                    )
            elif lint:
                assessment = Assessment(
                    "clean", normalized_sha256=hashlib.sha256(b"").hexdigest()
                )
                if stage == "gglint":
                    stdout = json.dumps({"mode": mode, "findings": []})
            else:
                assessment = Assessment("pass")
            command = run_record(
                root, f"{case.id}-{stage}-{mode}", stdout, stderr, code
            )
            tool = "logos" if stage == "logos-lint" else stage
            driver = "oracle" if stage == "gglint" else tool
            config = config_dir / f"{case.id}.toml"
            config.write_text("[run]\ntests = true\nbuild_tags = []\n")
            argv = (
                (
                    tools[tool],
                    "run",
                    "-config",
                    str(config),
                    "-mode",
                    mode,
                    "-format",
                    "json",
                    *case.patterns,
                )
                if stage == "gglint"
                else (tools[tool], "lint", "--json-diagnostics", *case.patterns)
                if stage == "logos-lint"
                else (tools[tool], "build", *case.patterns)
            )
            env = {
                "PATH": f"{Path(tools[driver]).parent}:/usr/bin",
                "GOCACHE": str(root / "cache" / driver),
                "GOOS": "linux",
                **(
                    {"GOARCH": "arm64", "GOARM64": "v8.0"}
                    if case.id == "decorder"
                    else {"GOARCH": "amd64", "GOAMD64": "v1"}
                ),
                "GOEXPERIMENT": "",
                "CGO_ENABLED": str(case.cgo),
                "GOFLAGS": "-mod=readonly -buildvcs=false -p=2",
                "GOMAXPROCS": "2",
                "GOTOOLCHAIN": "local",
                "GOWORK": "off",
                "GOENV": "off",
                "GOPROXY": "off",
                "GOSUMDB": "off",
                "GOTELEMETRY": "off",
            }
            command = replace(
                command, command=argv, environment=env, cwd=str(root / "work" / case.id)
            )
            inputs: dict[str, object] = {"effective_source_digest": case.sum}
            entry: dict[str, object] = {
                "stage": stage,
                "mode": mode,
                "effective_goexperiment": "",
                "inputs": inputs,
                "run": asdict(command),
                "assessment": asdict(assessment),
            }
            if case.id != "decorder" and lint:
                repeated = run_record(
                    root, f"{case.id}-{stage}-{mode}-repeat", stdout, stderr, code
                )
                repeated = replace(
                    repeated,
                    command=argv,
                    environment=env,
                    cwd=str(root / "work" / case.id),
                )
                entry.update(
                    repeat=asdict(repeated),
                    repeat_assessment=asdict(assessment),
                    repeat_inputs=inputs.copy(),
                )
            entries.append(entry)
            counts[assessment.status] = counts.get(assessment.status, 0) + 1
        rows.append(
            {
                "case": asdict(case),
                "status": "finished",
                "source_digest": case.sum,
                "stages": entries,
            }
        )
    # JSON serialization mirrors the public evidence format, including tuple arrays.
    return obj(
        decode(
            json.dumps(
                {
                    "schema_version": 1,
                    "complete": True,
                    "stages": ["oracle", "go", "logos", "logos-lint", "gglint"],
                    "modes": ["basic", "standard", "strict"],
                    "operation_override": "build",
                    "case_count": 2,
                    "jobs": 2,
                    "tools": {
                        name: {"path": path, "sha256": file_hash(Path(path))}
                        for name, path in tools.items()
                    },
                    "versions": versions,
                    "cases": rows,
                    "counts": counts,
                }
            )
        )
    )


def cell(
    report: dict[str, object], case_id: str, stage: str, mode: str = ""
) -> dict[str, object]:
    for row in objects(report["cases"]):
        if obj(row["case"])["id"] == case_id:
            return next(
                entry
                for entry in objects(row["stages"])
                if (entry["stage"], entry["mode"]) == (stage, mode)
            )
    raise AssertionError("fixture cell missing")


CGO_OVERRIDES = {
    "CC": "clang",
    "CXX": "clang++",
    "FC": "flang",
    "PKG_CONFIG": "/tools/pkg-config",
    "CGO_CFLAGS": "-O3",
    "CGO_CPPFLAGS": "-DOTHER",
    "CGO_CXXFLAGS": "-O3",
    "CGO_FFLAGS": "-O3",
    "CGO_LDFLAGS": "-lm",
}


class EffectiveTargetTests(TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_distinct_case_targets_and_driver_caches(self) -> None:
        result = accept(complete_report(self.root), manifest_cases(), self.root)
        self.assertIs(result["accepted"], True)

    def test_target_drift_identifies_field_and_cell(self) -> None:
        report = complete_report(self.root)
        for field, value in {
            "GOOS": "freebsd",
            "GOARCH": "arm64",
            "GOAMD64": "v3",
            "GOEXPERIMENT": "none",
            "CGO_ENABLED": "1",
            "CC": "clang",
            "CXX": "clang++",
            "CGO_CFLAGS": "-O3",
            "CGO_CPPFLAGS": "-DOTHER",
            "CGO_CXXFLAGS": "-O3",
            "CGO_LDFLAGS": "-lm",
            "GOARM64": "v8.1",
        }.items():
            case = "decorder" if field == "GOARM64" else "fixture-semantics"
            entry = cell(report, case, "go")
            env = obj(obj(entry["run"])["environment"])
            with self.subTest(field=field), patch.dict(env, {field: value}):
                with self.assertRaises(ValueError) as caught:
                    accept(report, manifest_cases(), self.root)
                message = str(caught.exception)
                self.assertIn(field, message)
                self.assertIn(case, message)
                self.assertRegex(message, r"\bgo\b")

    def test_active_target_evidence(self) -> None:
        report = complete_report(self.root)
        fixture, control = manifest_cases()
        cases = (replace(fixture, cgo=1), control)
        row = objects(report["cases"])[0]
        obj(row["case"])["cgo"] = 1
        attempts = {
            "/".join(
                filter(
                    None, (fixture.id, str(entry["stage"]), str(entry["mode"]), attempt)
                )
            ): obj(obj(entry[attempt])["environment"])
            for entry in objects(row["stages"])
            for attempt in ("run", "repeat")
            if attempt in entry
        }
        with patch.dict(
            os.environ,
            {"GOOS": "linux", "GOARCH": "amd64", **CGO_OVERRIDES},
            clear=True,
        ):
            profile = environment(
                cases[0], Path(sys.executable), self.root, self.root / "cache", 2
            )
        for env in attempts.values():
            env["CGO_ENABLED"] = "1"
            for key in CGO_OVERRIDES:
                env[key] = profile[key]
        self.assertIs(accept(report, cases, self.root)["accepted"], True)
        changes = {
            "GOOS": "freebsd",
            "GOARCH": "s390x",
            "GOAMD64": "v3",
            "GOEXPERIMENT": "none",
            "CGO_ENABLED": "0",
            **CGO_OVERRIDES,
        }
        for key, value in changes.items():
            if key not in CGO_OVERRIDES:
                with (
                    self.subTest(key=key, defect="absent everywhere"),
                    ExitStack() as stack,
                ):
                    for env in attempts.values():
                        stack.enter_context(patch.dict(env))
                        del env[key]
                    with self.assertRaisesRegex(
                        ValueError, f"{fixture.id}/oracle/run: .*{key}"
                    ):
                        accept(report, cases, self.root)
            for label, env in attempts.items():
                for defect in ("absent", "changed"):
                    with (
                        self.subTest(key=key, cell=label, defect=defect),
                        patch.dict(env),
                    ):
                        if defect == "absent":
                            del env[key]
                        else:
                            env[key] = (
                                f"{value}-changed" if key in CGO_OVERRIDES else value
                            )
                        with self.assertRaises(ValueError) as caught:
                            accept(report, cases, self.root)
                        self.assertIn(label, str(caught.exception))
                        self.assertIn(key, str(caught.exception))

    def test_active_tuning_evidence(self) -> None:
        report = complete_report(self.root)
        cases = manifest_cases()
        entries = objects(objects(report["cases"])[1]["stages"])
        for arch, key, level, changed in (
            ("386", "GO386", "sse2", "softfloat"),
            ("arm", "GOARM", "7", "6"),
            ("arm64", "GOARM64", "v8.0", "v8.1"),
            ("mips", "GOMIPS", "hardfloat", "softfloat"),
            ("mips64", "GOMIPS64", "hardfloat", "softfloat"),
            ("ppc64", "GOPPC64", "power8", "power9"),
            ("riscv64", "GORISCV64", "rva20u64", "rva22u64"),
            ("wasm", "GOWASM", "", "satconv"),
        ):
            with self.subTest(arch=arch), ExitStack() as stack:
                for entry in entries:
                    env = obj(obj(entry["run"])["environment"])
                    stack.enter_context(patch.dict(env))
                    del env["GOARM64"]
                    env.update(GOOS="js" if arch == "wasm" else "linux", GOARCH=arch)
                    env[key] = level
                    if arch == "wasm" and entry["stage"] in ("logos", "logos-lint"):
                        entry["effective_goexperiment"] = "logosarena,preemptibleloops"
                self.assertIs(accept(report, cases, self.root)["accepted"], True)
                candidate = obj(
                    obj(cell(report, "decorder", "go")["run"])["environment"]
                )
                del candidate[key]
                with self.assertRaisesRegex(ValueError, f"decorder/go/run: .*{key}"):
                    accept(report, cases, self.root)
                candidate[key] = changed
                with self.assertRaisesRegex(ValueError, f"decorder/go/run: .*{key}"):
                    accept(report, cases, self.root)

    def test_repeat_target_drift(self) -> None:
        report = complete_report(self.root)
        entry = cell(report, "fixture-semantics", "gglint", "strict")
        obj(obj(entry["repeat"])["environment"])["GOAMD64"] = "v2"
        with self.assertRaises(ValueError) as caught:
            accept(report, manifest_cases(), self.root)
        for detail in ("fixture-semantics", "gglint", "strict", "repeat", "GOAMD64"):
            self.assertIn(detail, str(caught.exception))

    def test_logos_experiment_is_explicit_and_bounded(self) -> None:
        report = complete_report(self.root)
        logos_entry = cell(report, "fixture-semantics", "logos")
        logos = obj(obj(logos_entry["run"])["environment"])
        with (
            patch.dict(logos, {"GOEXPERIMENT": "logosarena"}),
            self.assertRaises(ValueError),
        ):
            accept(report, manifest_cases(), self.root)
        with patch.dict(logos_entry, {"effective_goexperiment": "logosarena"}):
            self.assertIs(accept(report, manifest_cases(), self.root)["accepted"], True)
        lint_entry = cell(report, "fixture-semantics", "logos-lint")
        self.assertIn("repeat", lint_entry)
        with patch.dict(lint_entry, {"effective_goexperiment": "logosarena"}):
            self.assertIs(accept(report, manifest_cases(), self.root)["accepted"], True)
        with (
            patch.dict(lint_entry, {"effective_goexperiment": "none"}),
            self.assertRaises(ValueError),
        ):
            accept(report, manifest_cases(), self.root)
        with (
            patch.dict(logos_entry, {"effective_goexperiment": "none"}),
            self.assertRaises(ValueError),
        ):
            accept(report, manifest_cases(), self.root)
        lint = obj(obj(lint_entry["run"])["environment"])
        with (
            patch.dict(lint, {"GOEXPERIMENT": "logosarena"}),
            self.assertRaises(ValueError),
        ):
            accept(report, manifest_cases(), self.root)
        go_entry = cell(report, "fixture-semantics", "go")
        go = obj(obj(go_entry["run"])["environment"])
        with (
            patch.dict(go, {"GOEXPERIMENT": "logosarena"}),
            self.assertRaises(ValueError),
        ):
            accept(report, manifest_cases(), self.root)
        with (
            patch.dict(go_entry, {"effective_goexperiment": "logosarena"}),
            self.assertRaises(ValueError),
        ):
            accept(report, manifest_cases(), self.root)

    def test_wasm_effective_experiment_includes_driver_default(self) -> None:
        report = complete_report(self.root)
        stage_entries = [
            entry
            for row in objects(report["cases"])
            for entry in objects(row["stages"])
        ]
        for entry in stage_entries:
            attempts = [obj(entry["run"])]
            if "repeat" in entry:
                attempts.append(obj(entry["repeat"]))
            for attempt in attempts:
                environment = obj(attempt["environment"])
                environment["GOARCH"] = "wasm"
                environment["GOWASM"] = ""
                environment.pop("GOAMD64", None)
                environment.pop("GOARM64", None)
        with self.assertRaisesRegex(ValueError, "GOEXPERIMENT"):
            accept(report, manifest_cases(), self.root)
        for entry in stage_entries:
            if entry["stage"] in ("logos", "logos-lint"):
                entry["effective_goexperiment"] = "logosarena,preemptibleloops"
        self.assertIs(accept(report, manifest_cases(), self.root)["accepted"], True)
        logos_entry = cell(report, "fixture-semantics", "logos")
        with (
            patch.dict(logos_entry, {"effective_goexperiment": "logosarena"}),
            self.assertRaisesRegex(ValueError, "GOEXPERIMENT"),
        ):
            accept(report, manifest_cases(), self.root)

    def test_default_target_is_explicit(self) -> None:
        oracle: dict[str, object] = {
            "GOOS": "solaris",
            "GOARCH": "arm",
            "GOARM": "6",
            "GOEXPERIMENT": "",
        }
        with patch.dict(os.environ, clear=True):
            profile = environment(
                manifest_cases()[0],
                Path(sys.executable),
                self.root,
                self.root / "cache",
                2,
                oracle,
            )
            default = environment(
                manifest_cases()[0],
                Path(sys.executable),
                self.root,
                self.root / "cache",
                2,
            )
        self.assertEqual(profile["GOOS"], oracle["GOOS"])
        self.assertEqual(profile["GOARCH"], oracle["GOARCH"])
        self.assertEqual(profile["GOARM"], oracle["GOARM"])
        self.assertNotIn("GOOS", default)
        self.assertNotIn("GOARCH", default)

    def test_child_target_matches_evidence(self) -> None:
        overrides = {
            "GOOS": "linux",
            "GOARCH": "arm64",
            "GOARM64": "v8.1",
            "GOEXPERIMENT": "none",
            "GOAMD64": "v4",
            "CGO_ENABLED": "0",
            "GOFLAGS": "-race",
            "GOENV": "/other/goenv",
            "CGO_CFLAGS_ALLOW": ".*",
            **CGO_OVERRIDES,
        }
        command = (
            sys.executable,
            "-I",
            "-c",
            "import json, os, sys; print(json.dumps({k: os.getenv(k) for k in sys.argv[1:]}))",
            *overrides,
        )
        with patch.dict(os.environ, overrides, DOGFOOD_UNRELATED="not evidence"):
            profile = environment(
                replace(manifest_cases()[0], cgo=1),
                Path(sys.executable),
                self.root,
                self.root / "cache",
                2,
            )
            explicit = {"GOOS": "linux", "GOARCH": "arm64", "GOARM64": "v8.0"}
            for label, env in (
                ("bare", {}),
                ("profile", profile),
                ("explicit", explicit),
            ):
                with self.subTest(label=label):
                    run = execute(command, self.root, env, self.root / label, 5)
                    self.assertEqual(run.returncode, 0, run.error)
                    child = obj(decode(Path(run.stdout).read_text(encoding="utf-8")))
                    self.assertNotIn("DOGFOOD_UNRELATED", run.environment)
                    for field in overrides:
                        self.assertEqual(
                            child[field], run.environment.get(field), field
                        )
                    if label == "bare":
                        self.assertNotEqual(child["GOARM64"], "v8.1")
                    elif label == "explicit":
                        for key, value in explicit.items():
                            self.assertEqual(child[key], value, key)
                    else:
                        self.assertEqual(child["CGO_ENABLED"], "1")
                        self.assertEqual(child["GOEXPERIMENT"], "")
                        self.assertEqual(child["GOENV"], "off")
                        self.assertIsNone(child["GOAMD64"])
                        self.assertIsNone(child["CGO_CFLAGS_ALLOW"])
                        for key, value in CGO_OVERRIDES.items():
                            self.assertEqual(child[key], value, key)
                        self.assertTrue(child["GOOS"])
                        self.assertTrue(child["GOARCH"])
                        if child["GOARCH"] == "arm64":
                            self.assertTrue(child["GOARM64"])


def rewrite_log(command: dict[str, object], name: str, text: str) -> None:
    path = Path(str(command[name]))
    path.write_text(text)
    command[name + "_sha256"] = file_hash(path)


class SavedReferenceTests(unittest.TestCase):
    def test_saved_reference(self) -> None:
        for defect in (
            "independent",
            "same",
            "alias",
            "wrapper",
            "missing",
            "compile",
            "link",
        ):
            with (
                self.subTest(defect=defect),
                tempfile.TemporaryDirectory() as directory,
            ):
                root = Path(directory).resolve()
                stock = installed_driver(root / "stock")
                candidate: Path | None = None
                if defect == "same":
                    candidate = stock
                elif defect == "alias":
                    candidate = root / "alias"
                    candidate.symlink_to(stock)
                elif defect == "wrapper":
                    candidate = installed_driver(root / "stock", "wrapper")
                report = complete_report(root, candidate)
                if defect == "independent":
                    result = accept(report, manifest_cases(), root)
                    self.assertTrue(result["accepted"])
                    self.assertEqual(result["incomplete_analysis_cases"], ["decorder"])
                    continue
                if defect == "missing":
                    del report["versions"]
                elif defect in ("compile", "link"):
                    (root / "stock" / "pkg" / "tool" / defect).write_bytes(b"replaced")
                with self.assertRaises(ValueError):
                    accept(report, manifest_cases(), root)


class IndependentLogTests(unittest.TestCase):
    def test_log_aliases_are_rejected(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        cases = manifest_cases()
        report = complete_report(root)
        self.assertTrue(accept(report, cases, root)["accepted"])
        native = cell(report, "fixture-semantics", "logos-lint")
        basic = cell(report, "fixture-semantics", "gglint", "basic")
        strict = cell(report, "fixture-semantics", "gglint", "strict")
        oracle = cell(report, "fixture-semantics", "oracle")
        control = cell(report, "decorder", "oracle")
        for alias, source, target, stream in (
            ("native-repeat", native["run"], native["repeat"], "stdout"),
            ("basic-repeat", basic["run"], basic["repeat"], "stdout"),
            ("symlink", basic["run"], basic["repeat"], "stdout"),
            ("hardlink", basic["run"], basic["repeat"], "stdout"),
            ("streams", native["run"], native["run"], "stderr"),
            ("modes", basic["run"], strict["run"], "stderr"),
            ("stages", native["run"], oracle["run"], "stdout"),
            ("cases", native["run"], control["run"], "stdout"),
        ):
            with (
                self.subTest(alias=alias),
                patch.dict(obj(target)),
                ExitStack() as restore,
            ):
                source_stream = "stdout" if alias == "streams" else stream
                original = Path(str(obj(source)[source_stream]))
                command = obj(target)
                duplicate = Path(str(command[stream]))
                self.assertEqual(file_hash(original), command[stream + "_sha256"])
                backup = root / "saved-log"
                duplicate.rename(backup)
                restore.callback(backup.replace, duplicate)
                if alias == "symlink":
                    duplicate.symlink_to(original)
                elif alias == "hardlink":
                    duplicate.hardlink_to(original)
                else:
                    command[stream] = str(original)
                with self.assertRaises(ValueError):
                    accept(report, cases, root)

    def test_probe_streams_are_independent(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = complete_report(root)
            cases = manifest_cases()
            versions = obj(report["versions"])
            oracle_version = obj(versions["oracle"])
            version = obj(oracle_version["run"])
            identity = obj(obj(oracle_version["toolchain"])["run"])
            host = asdict(run_record(root, "go-env", '{"GOOS":"linux"}\n', "", 0))
            report["go_environment"] = {"run": host, "text": '{"GOOS":"linux"}\n'}
            stage = obj(cell(report, "fixture-semantics", "oracle")["run"])
            for label, probe in (
                ("version", version),
                ("toolchain", identity),
                ("go_environment", host),
            ):
                for stream in ("stdout", "stderr"):
                    with self.subTest(probe=label, stream=stream):
                        path = Path(str(probe[stream]))
                        rewrite_log(stage, stream, path.read_text())
                        self.assertTrue(accept(report, cases, root)["accepted"])
                        with (
                            patch.dict(stage, {stream: str(path)}),
                            self.assertRaisesRegex(ValueError, "reused log file"),
                        ):
                            accept(report, cases, root)
                        message = (
                            "invalid toolchain probe"
                            if (label, stream) == ("toolchain", "stdout")
                            else "log hash differs"
                        )
                        with (
                            patch.dict(probe, {stream + "_sha256": "0" * 64}),
                            self.assertRaisesRegex(ValueError, message),
                        ):
                            accept(report, cases, root)

    def test_saved_policy_cannot_share_a_stage_log(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = complete_report(root)
            positive, control = manifest_cases()
            source = root / "reviewed.toml"
            source.write_text(
                '[capabilities]\ntransitive_net_allowlist = ["net/http"]\n'
            )
            saved = root / "inputs" / control.id / "logos.toml"
            saved.parent.mkdir(parents=True)
            saved.write_bytes(source.read_bytes())
            digest = file_hash(source)
            control = replace(
                control, logos_policy=source.name, logos_policy_sha256=digest
            )
            row = objects(report["cases"])[1]
            obj(row["case"]).update(
                logos_policy=source.name, logos_policy_sha256=digest
            )
            policy = {
                "source_path": str(source),
                "saved_path": str(saved),
                "sha256": digest,
            }
            row["logos_policy"] = policy
            for stage in ("logos", "logos-lint"):
                entry = cell(report, control.id, stage)
                entry["effective_goexperiment"] = "logosarena"
                entry["inputs"] = {
                    "effective_source_digest": "h1:" + "A" * 43 + "=",
                    "policy_sha256": digest,
                }
            oracle = obj(cell(report, positive.id, "oracle")["run"])
            rewrite_log(oracle, "stdout", source.read_text())
            cases = (positive, control)
            self.assertTrue(accept(report, cases, root)["accepted"])
            original = Path(str(oracle["stdout"]))
            with (
                patch.dict(policy, saved_path=str(original)),
                self.assertRaisesRegex(ValueError, "reused log file"),
            ):
                accept(report, cases, root)
            saved.unlink()
            saved.hardlink_to(original)
            with self.assertRaisesRegex(ValueError, "reused log file"):
                accept(report, cases, root)


def test_complete_evidence_keeps_failed_load_separate(tmp_path: Path) -> None:
    result = accept(complete_report(tmp_path), manifest_cases(), tmp_path)
    assert result["accepted"] is True
    assert result["primary_cells"] == 14
    assert result["accepted_positive_cases"] == 1
    assert result["incomplete_analysis_cases"] == ["decorder"]
    assert result["known_failed_load_cells"] == 7


@pytest.mark.parametrize(
    "defect",
    [
        "incomplete",
        "missing-case",
        "missing-strict",
        "duplicate-basic",
        "forged-counts",
        "changed-pin",
    ],
)
def test_incomplete_or_changed_campaign_is_rejected(
    tmp_path: Path, defect: str
) -> None:
    report = complete_report(tmp_path)
    rows = objects(report["cases"])
    if defect == "incomplete":
        report["complete"] = False
    elif defect == "missing-case":
        report["cases"] = [rows[0]]
    elif defect == "forged-counts":
        report["counts"] = {"pass": 14}
    elif defect == "changed-pin":
        obj(rows[1]["case"])["version"] = "v99.0.0"
    else:
        entries = list(objects(rows[0]["stages"]))
        if defect == "missing-strict":
            entries.pop()
        else:
            entries[-1] = entries[-3]
        rows[0]["stages"] = entries
    with pytest.raises(ValueError):
        accept(report, manifest_cases(), tmp_path)


@pytest.mark.parametrize(
    "defect",
    [
        "timeout",
        "signal",
        "error",
        "tamper",
        "outside-log",
        "empty-error",
        "wrong-error",
        "extra-error",
        "stderr-error",
        "missing-repeat",
        "changed-repeat",
        "changed-input",
        "policy-on-oracle",
    ],
)
def test_raw_evidence_defects_are_rejected(tmp_path: Path, defect: str) -> None:
    report = complete_report(tmp_path)
    control = cell(report, "decorder", "gglint", "strict")
    command = obj(control["run"])
    if defect == "timeout":
        command["timed_out"] = True
    elif defect == "signal":
        command["returncode"] = -9
    elif defect == "error":
        command["error"] = "executable missing"
    elif defect == "tamper":
        Path(str(command["stdout"])).write_text("replaced after measurement")
    elif defect == "outside-log":
        command["stdout"] = __file__
        command["stdout_sha256"] = file_hash(Path(__file__))
    elif defect in ("empty-error", "wrong-error", "extra-error"):
        document = obj(decode(Path(str(command["stdout"])).read_text()))
        findings = list(objects(document["findings"]))
        if defect == "empty-error":
            findings.clear()
        elif defect == "wrong-error":
            findings[0]["message"] = "cannot load unrelated package"
        else:
            findings.append({**findings[0], "message": "internal compiler error"})
        document["findings"] = findings
        rewrite_log(command, "stdout", json.dumps(document))
    elif defect == "stderr-error":
        rewrite_log(
            command,
            "stderr",
            "gglint: config config.toml\nvet failed for another reason\n",
        )
    elif defect in ("missing-repeat", "changed-repeat", "changed-input"):
        positive = cell(report, "fixture-semantics", "gglint", "standard")
        if defect == "missing-repeat":
            del positive["repeat"]
        elif defect == "changed-repeat":
            obj(positive["repeat"])["environment"] = {"GOMAXPROCS": "1"}
        else:
            obj(positive["repeat_inputs"])["effective_source_digest"] = (
                "h1:" + "A" * 43 + "="
            )
    else:
        obj(cell(report, "fixture-semantics", "oracle")["inputs"])["policy_sha256"] = (
            "0" * 64
        )
    with pytest.raises((ValueError, TypeError)):
        accept(report, manifest_cases(), tmp_path)


@given(
    extra=st.text(min_size=1).filter(
        lambda value: any(
            line.strip() and not line.startswith("gglint: config ")
            for line in value.splitlines()
        )
    )
)
def test_arbitrary_tool_stderr_cannot_hide_behind_known_type_error(extra: str) -> None:
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as directory:
        root = Path(directory)
        report = complete_report(root)
        command = obj(cell(report, "decorder", "gglint", "basic")["run"])
        rewrite_log(command, "stderr", "gglint: config config.toml\n" + extra + "\n")
        with pytest.raises(ValueError):
            accept(report, manifest_cases(), root)


@pytest.mark.parametrize("stage", ["oracle", "go", "logos", "logos-lint"])
def test_unrelated_native_error_cannot_join_expected_failure(
    tmp_path: Path, stage: str
) -> None:
    report = complete_report(tmp_path)
    command = obj(cell(report, "decorder", stage)["run"])
    original = Path(str(command["stderr"])).read_text()
    rewrite_log(
        command, "stderr", original + "other.go:8:2: unexpected compiler failure\n"
    )
    with pytest.raises(ValueError):
        accept(report, manifest_cases(), tmp_path)


@pytest.mark.parametrize(
    "defect",
    ["driver", "pattern", "cgo", "tags", "mode", "tests", "path", "experiments", "cwd"],
)
def test_coverage_labels_cannot_replace_actual_invocations(
    tmp_path: Path, defect: str
) -> None:
    report = complete_report(tmp_path)
    stage, mode = (
        ("gglint", "basic")
        if defect in ("mode", "tags", "tests", "path")
        else ("oracle", "")
    )
    entry = cell(report, "fixture-semantics", stage, mode)
    command = obj(entry["run"])
    if defect == "driver":
        command["command"] = ["/different/compiler", "build", "."]
    elif defect == "pattern":
        command["command"] = [strings(command["command"])[0], "build", "fmt"]
    elif defect == "cgo":
        obj(command["environment"])["CGO_ENABLED"] = "1"
    elif defect in ("tags", "tests"):
        config = tmp_path / "config" / "fixture-semantics.toml"
        config.write_text(
            "[run]\ntests = false\nbuild_tags = []\n"
            if defect == "tests"
            else '[run]\ntests = true\nbuild_tags = ["purego"]\n'
        )
    elif defect == "mode":
        command["command"] = [
            item.replace("basic", "strict") for item in strings(command["command"])
        ]
    elif defect == "path":
        obj(command["environment"])["PATH"] = "/different/go/bin:/usr/bin"
    elif defect == "experiments":
        obj(command["environment"])["GOEXPERIMENT"] = "none"
    else:
        command["cwd"] = str(tmp_path / "unverified-source")
    if "repeat" in entry:
        obj(entry["repeat"])["command"] = command["command"]
        obj(entry["repeat"])["environment"] = command["environment"]
        obj(entry["repeat"])["cwd"] = command["cwd"]
    with pytest.raises(ValueError):
        accept(report, manifest_cases(), tmp_path)


def test_gglint_path_must_name_stock_go_bin_not_launcher_dir(tmp_path: Path) -> None:
    report = complete_report(tmp_path)
    oracle_path = Path(str(obj(obj(report["tools"])["oracle"])["path"]))
    launcher = tmp_path / "launcher" / "go1.27.5"
    launcher.parent.mkdir(parents=True, exist_ok=True)
    launcher.write_bytes(oracle_path.read_bytes())
    launcher.chmod(0o755)
    launcher_resolved = launcher.resolve()
    oracle_tool = obj(obj(report["tools"])["oracle"])
    oracle_tool["path"] = str(launcher_resolved)
    oracle_tool["sha256"] = file_hash(launcher_resolved)
    obj(obj(report["versions"])["oracle"])["toolchain"] = toolchain_identity(
        launcher_resolved,
        {},
        tmp_path,
        tmp_path / "tools" / "oracle-launcher-identity",
    )
    for row in objects(report["cases"]):
        for entry in objects(row["stages"]):
            if entry["stage"] != "oracle":
                continue
            command = obj(entry["run"])
            command["command"] = [
                str(launcher_resolved),
                *strings(command["command"])[1:],
            ]
            environment = obj(command["environment"])
            environment["PATH"] = f"{launcher_resolved.parent}:/usr/bin"
    accept(report, manifest_cases(), tmp_path)
    entry = cell(report, "fixture-semantics", "gglint", "basic")
    path = f"{launcher_resolved.parent}:/usr/bin"
    obj(obj(entry["run"])["environment"])["PATH"] = path
    obj(obj(entry["repeat"])["environment"])["PATH"] = path
    with pytest.raises(ValueError, match="toolchain PATH differs"):
        accept(report, manifest_cases(), tmp_path)
