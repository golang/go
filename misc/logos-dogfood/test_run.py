# pyright: strict
"""Checks that replay evidence cannot turn an incomplete analysis into success."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

try:
    import fcntl
except ImportError:
    fcntl = None

from run import (
    ORACLE_ENV_KEYS,
    Assessment,
    Case,
    Run,
    Source,
    arena_enabled,
    assess_build,
    assess_lint,
    canonical,
    compare_repeats,
    execute,
    file_hash,
    oracle_query,
    prepare_source,
    target_profile,
    tree_hash,
    verify_policy,
    verify_source,
    with_arena,
    with_wasm_preemptible,
    within,
)


class EvidenceTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def run_record(self, code: int, stdout: str = "", stderr: str = "") -> Run:
        out = self.root / "stdout"
        err = self.root / "stderr"
        out.write_text(stdout)
        err.write_text(stderr)
        return Run(
            ("tool",),
            str(self.root),
            {},
            code,
            False,
            "",
            0.1,
            str(out),
            str(err),
            file_hash(out),
            file_hash(err),
        )

    @staticmethod
    def diagnostic(
        rule: str = "correctness::example", severity: str = "deny"
    ) -> dict[str, object]:
        return {
            "schema_version": "1.0",
            "rule_id": rule,
            "severity": severity,
            "message": "example finding",
            "file": "sample.go",
            "span": {
                "start_line": 1,
                "start_col": 1,
                "end_line": 1,
                "end_col": 2,
                "byte_offset": 0,
                "byte_len": 1,
            },
            "provenance": {"origin_expr": "", "origin_line": 0, "inferred_type": ""},
            "autofix_candidates": [
                {"description": "remove", "replacement": ""},
                {"description": "insert", "replacement": "x", "insert_before_line": 1},
            ],
        }

    @staticmethod
    def finding(rule: str = "printf") -> dict[str, object]:
        return {
            "rule": rule,
            "path": "sample.go",
            "line": 1,
            "column": 1,
            "message": "example finding",
        }

    def test_lint_requires_complete_v1_diagnostics(self) -> None:
        valid = self.diagnostic(severity="warn")
        valid["extension"] = {"future": True}
        line = json.dumps(valid)
        result = assess_lint(self.run_record(0, stderr=line), "logos-lint")
        self.assertEqual((result.status, result.diagnostics), ("findings", 1))

        point = json.loads(line)
        point["span"].update(end_col=1, byte_len=0)
        point["autofix_candidates"] = []
        run = self.run_record(0, stderr=json.dumps(point))
        self.assertEqual(assess_lint(run, "logos-lint").status, "findings")

        for section in ("", "span", "provenance", "autofix_candidates"):
            record = json.loads(line)
            fields = record[section] if section else record
            if section == "autofix_candidates":
                fields = fields[1]
            for key, value in list(fields.items()):
                if key == "extension":
                    continue
                changes: list[object] = [True, "1"] if type(value) is int else [None]
                if key != "insert_before_line":
                    changes.append("missing")
                if key == "rule_id":
                    changes.extend(("example", "::name", "group::", "a::b::c"))
                elif key == "autofix_candidates":
                    changes.append([value[0], None])
                for change in changes:
                    with self.subTest(section=section, key=key, change=change):
                        if change == "missing":
                            del fields[key]
                        else:
                            fields[key] = change
                        run = self.run_record(0, stderr=json.dumps(record))
                        self.assertEqual(
                            assess_lint(run, "logos-lint").status, "invalid-report"
                        )
                    fields[key] = value

    def test_nonzero_empty_lint_is_failure(self) -> None:
        run = self.run_record(1)
        self.assertEqual(assess_lint(run, "logos-lint").status, "invalid-report")

    def test_zero_empty_lint_is_clean(self) -> None:
        self.assertEqual(assess_lint(self.run_record(0), "logos-lint").status, "clean")

    def test_native_compiler_error_is_a_failed_load(self) -> None:
        error = (
            Path(__file__).parent / "testdata" / "compiler-error.jsonl"
        ).read_text()
        stderr = json.dumps(self.diagnostic(severity="warn")) + "\n" + error
        result = assess_lint(self.run_record(1, stderr=stderr), "logos-lint")
        self.assertEqual((result.status, result.diagnostics), ("load-failed", 2))
        self.assertEqual(
            assess_lint(self.run_record(0, stderr=stderr), "logos-lint").status,
            "invalid-report",
        )

    def test_failed_load_cannot_mask_malformed_lint(self) -> None:
        error = (
            Path(__file__).parent / "testdata" / "compiler-error.jsonl"
        ).read_text()
        warning = self.diagnostic(severity="warn")
        warning["span"] = {}
        run = self.run_record(1, stderr=error.rstrip() + "\n" + json.dumps(warning))
        self.assertEqual(assess_lint(run, "logos-lint").status, "invalid-report")

    def test_malformed_untagged_diagnostic_is_not_a_compiler_error(self) -> None:
        error = (
            Path(__file__).parent / "testdata" / "compiler-error.jsonl"
        ).read_text()
        changes: tuple[tuple[str, object], ...] = (
            ("span", {}),
            ("provenance", {}),
            (
                "provenance",
                {"origin_expr": "", "origin_line": False, "inferred_type": ""},
            ),
            ("autofix_candidates", None),
            ("severity", "warn"),
            ("message", ""),
        )
        for field, value in changes:
            record: dict[str, object] = json.loads(error)
            record[field] = value
            with self.subTest(field=field):
                result = assess_lint(
                    self.run_record(1, stderr=json.dumps(record)), "logos-lint"
                )
                self.assertEqual(result.status, "invalid-report")
        empty_rule = json.dumps(self.diagnostic(rule=""))
        self.assertEqual(
            assess_lint(self.run_record(1, stderr=empty_rule), "logos-lint").status,
            "invalid-report",
        )

    def test_deny_diagnostic_explains_failure(self) -> None:
        run = self.run_record(1, stderr=json.dumps(self.diagnostic()))
        result = assess_lint(run, "logos-lint")
        self.assertEqual((result.status, result.diagnostics), ("findings", 1))

    def test_warning_does_not_explain_exit_one(self) -> None:
        warning = json.dumps(self.diagnostic(severity="warn"))
        self.assertEqual(
            assess_lint(self.run_record(0, stderr=warning), "logos-lint").status,
            "findings",
        )
        self.assertEqual(
            assess_lint(self.run_record(1, stderr=warning), "logos-lint").status,
            "invalid-report",
        )

    def test_plain_errors_are_not_hidden_by_one_valid_record(self) -> None:
        stderr = (
            json.dumps(self.diagnostic()) + "\n# broken\ninvalid C compiler input\n"
        )
        self.assertEqual(
            assess_lint(self.run_record(1, stderr=stderr), "logos-lint").status,
            "invalid-report",
        )

    def test_package_banners_require_following_diagnostics(self) -> None:
        diagnostic = json.dumps(self.diagnostic())
        valid = (
            "# example.com/module\n"
            + diagnostic
            + "\n# example.com/other [example.com/other.test]\n"
            + diagnostic
        )
        self.assertEqual(
            assess_lint(self.run_record(1, stderr=valid), "logos-lint").status,
            "findings",
        )
        trailing = diagnostic + "\n# example.com/missing\n"
        self.assertEqual(
            assess_lint(self.run_record(1, stderr=trailing), "logos-lint").status,
            "invalid-report",
        )
        consecutive = "# example.com/missing\n# example.com/other\n" + diagnostic
        self.assertEqual(
            assess_lint(self.run_record(1, stderr=consecutive), "logos-lint").status,
            "invalid-report",
        )

    def test_compiler_record_without_rule_is_not_a_lint_finding(self) -> None:
        run = self.run_record(1, stderr=json.dumps(self.diagnostic(rule="")))
        self.assertEqual(assess_lint(run, "logos-lint").status, "invalid-report")

    def test_invalid_utf8_is_an_invalid_report(self) -> None:
        run = self.run_record(0)
        Path(run.stderr).write_bytes(b"\xff")
        self.assertEqual(assess_lint(run, "logos-lint").status, "invalid-report")

    def test_gglint_counts_must_match_exit_status(self) -> None:
        empty = json.dumps({"mode": "standard", "findings": []})
        populated = json.dumps({"mode": "standard", "findings": [self.finding()]})
        self.assertEqual(
            assess_lint(self.run_record(1, empty), "gglint", "standard").status,
            "invalid-report",
        )
        self.assertEqual(
            assess_lint(self.run_record(0, populated), "gglint", "standard").status,
            "invalid-report",
        )
        self.assertEqual(
            assess_lint(self.run_record(1, populated), "gglint", "standard").status,
            "findings",
        )

    def test_gglint_typecheck_is_incomplete_analysis(self) -> None:
        document = json.dumps(
            {"mode": "strict", "findings": [self.finding("typecheck")]}
        )
        self.assertEqual(
            assess_lint(self.run_record(1, document), "gglint", "strict").status,
            "load-failed",
        )

    def test_gglint_mode_mismatch_is_not_success(self) -> None:
        document = json.dumps({"mode": "basic", "findings": []})
        self.assertEqual(
            assess_lint(self.run_record(0, document), "gglint", "strict").status,
            "invalid-report",
        )

    def test_gglint_duplicate_findings_violate_report_contract(self) -> None:
        document = json.dumps(
            {"mode": "basic", "findings": [self.finding(), self.finding()]}
        )
        self.assertEqual(
            assess_lint(self.run_record(1, document), "gglint", "basic").status,
            "invalid-report",
        )

    def test_repeat_ignores_order_but_preserves_duplicates(self) -> None:
        first = self.diagnostic("a")
        second = self.diagnostic("b")
        self.assertEqual(canonical([first, second], ""), canonical([second, first], ""))
        self.assertNotEqual(canonical([first], ""), canonical([first, first], ""))

    def test_repeat_change_fails(self) -> None:
        run = self.run_record(1)
        first = Assessment("findings", diagnostics=1, normalized_sha256="one")
        second = Assessment("findings", diagnostics=2, normalized_sha256="two")
        self.assertEqual(
            compare_repeats(first, second, run, run).status, "nondeterministic"
        )
        self.assertEqual(
            compare_repeats(first, Assessment("timeout"), run, run).status, "timeout"
        )

    def test_candidate_requires_successful_oracle(self) -> None:
        run = self.run_record(1)
        self.assertEqual(assess_build(run, "oracle", None).status, "upstream-failed")
        self.assertEqual(
            assess_build(run, "go", Assessment("pass")).status, "candidate-failed"
        )
        self.assertEqual(assess_build(run, "go", None).status, "uncompared")
        self.assertEqual(
            assess_build(replace(run, returncode=0), "go", None).status, "uncompared"
        )

    def test_oracle_panic_does_not_blame_candidate(self) -> None:
        run = self.run_record(1, stderr="panic: upstream test failed\n")
        self.assertEqual(assess_build(run, "oracle", None).status, "upstream-failed")

    def test_dependency_failure_is_blocked(self) -> None:
        run = self.run_record(1, stderr="module lookup disabled by GOPROXY=off\n")
        self.assertEqual(assess_build(run, "oracle", None).status, "blocked")

    def test_empty_package_pattern_is_not_a_compile_pass(self) -> None:
        for error in (
            'go: warning: "./..." matched no packages',
            "no Go files in /example",
            "no non-test Go files in /example",
        ):
            with self.subTest(error=error):
                run = self.run_record(0, stderr=error + "\n")
                self.assertEqual(
                    assess_build(run, "oracle", None).status, "load-failed"
                )

    def test_quoted_source_message_is_not_a_crash(self) -> None:
        record = self.diagnostic()
        record["message"] = (
            'error result of errors.New("internal compiler error") is dropped'
        )
        run = self.run_record(1, stderr=json.dumps(record))
        self.assertEqual(assess_lint(run, "logos-lint").status, "findings")

    def test_timeout_keeps_partial_output_and_is_not_success(self) -> None:
        run = execute(
            (
                sys.executable,
                "-c",
                "import time; print('started', flush=True); time.sleep(10)",
            ),
            self.root,
            {},
            self.root / "deadline",
            0.25,
        )
        self.assertTrue(run.timed_out)
        self.assertIn("started", Path(run.stdout).read_text())
        self.assertEqual(assess_lint(run, "logos-lint").status, "timeout")

    @unittest.skipUnless(fcntl is not None, "process-group lock probe requires POSIX")
    def test_interrupt_terminates_descendants_and_reaps_command(self) -> None:
        locks = tuple(self.root / f"process-{index}.lock" for index in range(3))
        child = ""
        for index in reversed(range(3)):
            spawn = (
                f"subprocess.Popen([sys.executable, '-c', {child!r}])\n"
                if child
                else "print('tree-ready', flush=True)\n"
            )
            child = (
                "import fcntl, subprocess, sys, time\n"
                f"lock = open({str(locks[index])!r}, 'w')\n"
                "fcntl.flock(lock, fcntl.LOCK_EX)\n"
                f"{spawn}time.sleep(30)\n"
            )
        processes: list[subprocess.Popen[bytes]] = []
        original_wait = subprocess.Popen[bytes].wait
        log = self.root / "interrupted"

        def cleanup() -> None:
            for process in processes:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                original_wait(process, timeout=5)

        self.addCleanup(cleanup)

        def interrupt_wait(
            process: subprocess.Popen[bytes], timeout: float | None = None
        ) -> int:
            if processes:
                return original_wait(process, timeout=timeout)
            processes.append(process)
            deadline = time.monotonic() + 5
            while "tree-ready" not in log.with_suffix(".stdout").read_text():
                if time.monotonic() >= deadline:
                    self.fail("grandchild did not start before interruption")
                time.sleep(0.01)
            raise KeyboardInterrupt

        with (
            patch.object(subprocess.Popen, "wait", interrupt_wait),
            self.assertRaises(KeyboardInterrupt),
        ):
            execute((sys.executable, "-c", child), self.root, {}, log, 10)
        self.assertIsNotNone(
            processes[0].returncode, "interrupted command was not reaped"
        )
        self.assertIn("tree-ready", log.with_suffix(".stdout").read_text())
        assert fcntl is not None
        for lock in locks:
            with lock.open("rb") as stream:
                deadline = time.monotonic() + 2
                while True:
                    try:
                        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        if time.monotonic() >= deadline:
                            self.fail(f"descendant still holds {lock.name}")
                        time.sleep(0.01)

    def test_changed_source_changes_hash(self) -> None:
        source = self.root / "source.go"
        source.write_text("package source\n")
        initial = tree_hash(self.root, ("source.go",), "example.com/source@v1.0.0")
        source.write_text("package modified\n")
        self.assertNotEqual(
            initial, tree_hash(self.root, ("source.go",), "example.com/source@v1.0.0")
        )

    def test_source_path_cannot_escape(self) -> None:
        with self.assertRaises(ValueError):
            within(self.root, "../outside")

    def test_module_without_origin_requires_undeclared_revision_and_valid_sum(
        self,
    ) -> None:
        module = "example.com/source"
        version = "v1.0.0"
        source = self.root / f"{module}@{version}"
        source.mkdir(parents=True)
        (source / "go.mod").write_text(f"module {module}\n")
        digest = tree_hash(source, ("go.mod",), f"{module}@{version}")
        metadata = self.root / "cache" / "download" / module / "@v"
        metadata.mkdir(parents=True)
        (metadata / f"{version}.info").write_text(json.dumps({"Version": version}))
        case = Case(
            "source",
            "module",
            f"{module}@{version}",
            module,
            "https://example.com/source",
            "",
            version,
            digest,
            "reference",
            "go-only",
            0,
            (),
            ("./...",),
            "test",
        )
        self.assertEqual(
            verify_source(case, self.root, self.root, self.root).digest, digest
        )
        with self.assertRaises(TypeError):
            verify_source(
                replace(case, revision="a" * 40), self.root, self.root, self.root
            )
        (source / "go.mod").write_text("module example.com/changed\n")
        with self.assertRaises(ValueError):
            verify_source(case, self.root, self.root, self.root)

    def test_package_patterns_cannot_inject_flags(self) -> None:
        manifest: dict[str, object] = {
            "id": "source",
            "source_kind": "git",
            "source": "source",
            "module": "example.com/source",
            "upstream": "https://example.com/source",
            "revision": "a" * 40,
            "cohort": "reference",
            "backend": "go-only",
            "cgo": 0,
            "operation": "test",
            "patterns": ["-exec=unwanted"],
        }
        with self.assertRaises(ValueError):
            Case.parse(manifest)


class PolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.policy_file = self.root / "policies" / "source.toml"
        self.policy_file.parent.mkdir()
        self.policy_file.write_text(
            '[capabilities]\ntransitive_unsafe_allowlist = ["example.com/dependency"]\n'
        )
        self.manifest: dict[str, object] = {
            "id": "source",
            "source_kind": "git",
            "source": "source",
            "module": "example.com/source",
            "upstream": "https://example.com/source",
            "revision": "a" * 40,
            "cohort": "reference",
            "backend": "go-only",
            "cgo": 0,
            "operation": "test",
            "logos_policy": "policies/source.toml",
            "logos_policy_sha256": file_hash(self.policy_file),
        }
        self.case = Case.parse(self.manifest)
        policy = verify_policy(self.case, self.root)
        assert policy is not None
        self.policy = policy
        source = self.root / "source"
        source.mkdir()
        (source / "go.mod").write_text("module example.com/source\n")
        files = ("go.mod",)
        self.source = Source(source, files, tree_hash(source, files))
        self.work = self.root / "work"

    def test_policy_fields_require_a_valid_pair(self) -> None:
        changes: tuple[dict[str, object], ...] = (
            {"logos_policy": ""},
            {"logos_policy_sha256": ""},
            {"logos_policy_sha256": "z" * 64},
            {"logos_policy_sha256": "a" * 63},
            {"logos_policy": 1},
        )
        for change in changes:
            with (
                self.subTest(change=change),
                self.assertRaises((ValueError, TypeError)),
            ):
                Case.parse({**self.manifest, **change})

    def test_policy_paths_reject_traversal_and_symlinks(self) -> None:
        for name in ("../source.toml", str(self.policy_file)):
            with self.subTest(name=name), self.assertRaises(ValueError):
                Case.parse({**self.manifest, "logos_policy": name})
        (self.root / "linked.toml").symlink_to(self.policy_file)
        (self.root / "linked").symlink_to(
            self.policy_file.parent, target_is_directory=True
        )
        for name in ("linked.toml", "linked/source.toml"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                verify_policy(replace(self.case, logos_policy=name), self.root)

    def test_policy_tampering_is_rejected(self) -> None:
        self.policy_file.write_text(self.policy_file.read_text() + "# changed\n")
        with self.assertRaisesRegex(ValueError, "pinned SHA-256"):
            verify_policy(self.case, self.root)

    def test_policy_cannot_weaken_defaults_or_grant_globs(self) -> None:
        for text in (
            '[capabilities]\ntransitive_unsafe = "allow"\n',
            '[capabilities]\ntransitive_exec = "allow"\n',
            '[capabilities]\ntransitive_unsafe_allowlist = ["example.com/**"]\n',
            '[capabilities]\ntransitive_exec_allowlist = ["example.com/**"]\n',
            '[capabilities]\ntransitive_unsafe_allowlist = ["example.com/../dependency"]\n',
            '[capabilities]\ntransitive_unsafe_allowlist = ["example.com/dep", "example.com/dep"]\n',
            '[capabilities]\nreflect_allowlist = ["example.com/dependency"]\n',
            '[lints]\nstyle = "allow"\n',
            "[capabilities]\ntransitive_unsafe_allowlist = []\n",
        ):
            self.policy_file.write_text(text)
            case = replace(self.case, logos_policy_sha256=file_hash(self.policy_file))
            with self.subTest(text=text), self.assertRaises(ValueError):
                verify_policy(case, self.root)

    def test_policy_accepts_reviewed_execution_grants(self) -> None:
        self.policy_file.write_text(
            '[capabilities]\ntransitive_exec_allowlist = ["example.com/driver"]\n'
        )
        case = replace(self.case, logos_policy_sha256=file_hash(self.policy_file))
        policy = verify_policy(case, self.root)
        assert policy is not None
        self.assertEqual(policy.content, self.policy_file.read_bytes())

    def test_policy_is_isolated_to_logos_stages(self) -> None:
        for stage in ("oracle", "go", "logos", "logos-lint", "gglint"):
            inputs = prepare_source(self.source, self.work, stage, self.policy)
            applied = stage in ("logos", "logos-lint")
            self.assertEqual((self.work / "logos.toml").exists(), applied)
            if applied:
                self.assertEqual(inputs["policy_sha256"], self.policy.sha256)
                self.assertNotEqual(
                    inputs["effective_source_digest"], self.source.digest
                )
            else:
                self.assertNotIn("policy_sha256", inputs)
                self.assertEqual(inputs["effective_source_digest"], self.source.digest)
            self.assertFalse((self.source.path / "logos.toml").exists())
            self.assertEqual(
                tree_hash(self.source.path, self.source.files), self.source.digest
            )

    def test_repeat_restores_pristine_source_and_exact_policy(self) -> None:
        first = prepare_source(self.source, self.work, "logos-lint", self.policy)
        (self.work / "go.mod").write_text("module modified\n")
        (self.work / "logos.toml").write_text("changed\n")
        repeated = prepare_source(self.source, self.work, "logos-lint", self.policy)
        self.assertEqual(first, repeated)
        self.assertEqual((self.work / "logos.toml").read_bytes(), self.policy.content)
        self.assertEqual(
            (self.work / "go.mod").read_bytes(),
            (self.source.path / "go.mod").read_bytes(),
        )

    def test_policy_never_overwrites_upstream_configuration(self) -> None:
        original = b"# upstream policy\n"
        (self.source.path / "logos.toml").write_bytes(original)
        files = (*self.source.files, "logos.toml")
        source = replace(
            self.source, files=files, digest=tree_hash(self.source.path, files)
        )
        with self.assertRaisesRegex(ValueError, "overwrite"):
            prepare_source(source, self.work, "logos", self.policy)
        self.assertEqual((self.source.path / "logos.toml").read_bytes(), original)
        self.assertEqual((self.work / "logos.toml").read_bytes(), original)


class TargetProfileTests(unittest.TestCase):
    def case(self) -> Case:
        return Case.parse(
            {
                "id": "source",
                "source_kind": "git",
                "source": "source",
                "module": "example.com/source",
                "upstream": "https://example.com/source",
                "revision": "a" * 40,
                "cohort": "reference",
                "backend": "go-only",
                "cgo": 1,
                "operation": "test",
            }
        )

    def test_oracle_target_replaces_host_guesses(self) -> None:
        oracle = {
            "GOOS": "solaris",
            "GOARCH": "arm",
            "GOARM": "6",
            "GOEXPERIMENT": "jsonv2",
            "CC": "gcc",
        }
        with patch.dict(os.environ, {}, clear=True):
            profile = target_profile(self.case(), oracle)
        self.assertEqual(profile["GOOS"], oracle["GOOS"])
        self.assertEqual(profile["GOARCH"], oracle["GOARCH"])
        self.assertEqual(profile["GOARM"], oracle["GOARM"])
        self.assertEqual(profile["GOEXPERIMENT"], oracle["GOEXPERIMENT"])
        self.assertNotIn("CC", profile)
        self.assertNotIn("CXX", profile)

    def test_explicit_overrides_win(self) -> None:
        oracle = {
            "GOOS": "linux",
            "GOARCH": "arm64",
            "GOARM64": "v8.0",
            "CC": "gcc",
        }
        env = {
            "GOOS": "freebsd",
            "GOARCH": "amd64",
            "GOAMD64": "v3",
            "CC": "clang",
        }
        with patch.dict(os.environ, env, clear=True):
            profile = target_profile(self.case(), oracle)
        self.assertEqual(profile["GOOS"], "freebsd")
        self.assertEqual(profile["GOARCH"], "amd64")
        self.assertEqual(profile["GOAMD64"], "v3")
        self.assertEqual(profile["CC"], "clang")
        self.assertNotIn("GOARM64", profile)

    def test_blank_overrides_keep_oracle_defaults(self) -> None:
        oracle = {
            "GOOS": "linux",
            "GOARCH": "amd64",
            "GOAMD64": "v3",
            "CC": "gcc",
            "CXX": "g++",
            "CGO_CPPFLAGS": "",
        }
        env = {
            "GOARCH": "",
            "GOAMD64": "",
            "CC": "",
            "CXX": "",
            "CGO_CPPFLAGS": "",
            "GOOS": "linux",
        }
        with patch.dict(os.environ, env, clear=True):
            profile = target_profile(self.case(), oracle)
        self.assertEqual(profile["GOARCH"], "amd64")
        self.assertEqual(profile["GOAMD64"], "v3")
        self.assertEqual(profile["CC"], "gcc")
        self.assertEqual(profile["CXX"], "g++")
        self.assertEqual(profile["CGO_CPPFLAGS"], "")
        self.assertEqual(profile["GOOS"], "linux")
        self.assertNotIn("GOARM64", profile)

    def test_blank_amd64_uses_oracle_tuning_or_default(self) -> None:
        oracle = {
            "GOARCH": "amd64",
        }
        env = {
            "GOARCH": "amd64",
            "GOAMD64": "",
        }
        with patch.dict(os.environ, env, clear=True):
            profile = target_profile(self.case(), oracle)
        self.assertEqual(profile["GOAMD64"], "v1")
        env = {
            "GOAMD64": "",
        }
        with patch.dict(os.environ, env, clear=True):
            profile = target_profile(self.case(), oracle)
        self.assertEqual(profile["GOAMD64"], "v1")

    def test_blank_wasm_keeps_empty_default(self) -> None:
        oracle = {
            "GOARCH": "wasm",
        }
        env = {
            "GOARCH": "wasm",
            "GOWASM": "",
        }
        with patch.dict(os.environ, env, clear=True):
            profile = target_profile(self.case(), oracle)
        self.assertEqual(profile["GOWASM"], "")

    def test_no_guess_without_oracle_or_env(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            profile = target_profile(self.case(), {})
        self.assertNotIn("GOOS", profile)
        self.assertNotIn("GOARCH", profile)
        self.assertNotIn("CC", profile)
        self.assertEqual(profile["GOEXPERIMENT"], "")
        self.assertEqual(profile["CGO_ENABLED"], "1")

    def test_with_arena(self) -> None:
        self.assertEqual(with_arena(""), "logosarena")
        self.assertEqual(with_arena("jsonv2"), "jsonv2,logosarena")
        self.assertEqual(with_arena("nologosarena"), "logosarena")
        self.assertEqual(
            with_arena("jsonv2,nologosarena"), "jsonv2,logosarena"
        )
        self.assertEqual(with_arena("jsonv2,logosarena"), "jsonv2,logosarena")

    def test_with_wasm_preemptible(self) -> None:
        wasm = {"GOARCH": "wasm"}
        self.assertEqual(
            with_wasm_preemptible("logosarena", wasm),
            "logosarena,preemptibleloops",
        )
        self.assertEqual(
            with_wasm_preemptible("nopreemptibleloops,logosarena", wasm),
            "nopreemptibleloops,logosarena",
        )
        self.assertEqual(with_wasm_preemptible("none", wasm), "none")
        self.assertEqual(
            with_wasm_preemptible("logosarena", {"GOARCH": "amd64"}),
            "logosarena",
        )

    def test_arena_enabled(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            config = Path(temporary) / "logos.toml"
            self.assertTrue(arena_enabled(Path(temporary)))
            config.write_text("[build]\narena = false\n")
            self.assertFalse(arena_enabled(Path(temporary)))


class OracleQueryTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.log = self.root / "probe-environment.log"

    def make_binary(self, text: str) -> Path:
        binary = self.root / "fake-go"
        binary.write_text(f"#!/bin/sh\n{text}\n")
        binary.chmod(0o755)
        return binary

    def test_probe_environment_is_pinned(self) -> None:
        expected = {
            "GOENV": "off",
            "GOTOOLCHAIN": "local",
            "GOWORK": "off",
            "GOPROXY": "off",
            "GOSUMDB": "off",
            "GOTELEMETRY": "off",
        }
        script = (
            f"exec {sys.executable} - \"$@\" <<'PY'\n"
            "import json, os, sys\n"
            f"log = {str(self.log)!r}\n"
            "pinned = ('GOENV', 'GOTOOLCHAIN', 'GOWORK', 'GOPROXY', "
            "'GOSUMDB', 'GOTELEMETRY')\n"
            "with open(log, 'w', encoding='utf-8') as stream:\n"
            "    for name in pinned:\n"
            "        if name in os.environ:\n"
            "            stream.write(name + '=' + os.environ[name] + '\\n')\n"
            "values = dict(os.environ)\n"
            "values.update({\n"
            "    'GOVERSION': 'go1.27.5',\n"
            "    'GOOS': values.get('GOOS', 'linux'),\n"
            "    'GOARCH': values.get('GOARCH', 'amd64'),\n"
            "    'GOAMD64': values.get('GOAMD64', 'v1'),\n"
            "    'GOARM': values.get('GOARM', '0'),\n"
            "    'GOARM64': values.get('GOARM64', 'v8.0'),\n"
            "    'GOWASM': values.get('GOWASM', '0'),\n"
            "    'GOROOT': values.get('GOROOT', '/nonexistent/goroot'),\n"
            "    'GOTOOLDIR': values.get('GOTOOLDIR', '/nonexistent/tools'),\n"
            "    'GOEXPERIMENT': values.get('GOEXPERIMENT', ''),\n"
            "    'CGO_ENABLED': values.get('CGO_ENABLED', '0'),\n"
            "})\n"
            "args = sys.argv[1:]\n"
            "keys = []\n"
            "if args[:2] == ['env', '-json']:\n"
            "    keys = [arg for arg in args[2:] if not arg.startswith('-')]\n"
            "if args[:1] == ['version']:\n"
            "    print('go version ' + values['GOVERSION'])\n"
            "elif keys:\n"
            "    print(json.dumps({key: values.get(key, '') for key in keys}))\n"
            "else:\n"
            "    print(json.dumps(values))\n"
            "PY"
        )
        binary = self.make_binary(script)
        polluted = {name: "polluted" for name in expected}
        with patch.dict(os.environ, polluted):
            run, values = oracle_query(binary, self.root, self.log)
        self.assertEqual(run.returncode, 0)
        self.assertEqual(values["GOVERSION"], "go1.27.5")
        self.assertEqual(
            self.log.read_text(),
            "".join(f"{name}={value}\n" for name, value in expected.items()),
        )

    def test_query_uses_replay_cache(self) -> None:
        values = {key: "" for key in ORACLE_ENV_KEYS}
        values.update(
            {
                "GOVERSION": "go1.27.5",
                "GOOS": "linux",
                "GOARCH": "amd64",
                "GOEXPERIMENT": "",
            }
        )
        script = (
            f"echo \"$GOCACHE\" > {self.log}\n"
            f"cat <<'JSON'\n{json.dumps(values)}\nJSON"
        )
        binary = self.make_binary(script)
        cache = self.root / "replay-cache"
        with patch.dict(os.environ, {"GOCACHE": "off"}):
            run, _ = oracle_query(binary, self.root, self.root / "query-log", cache)
        self.assertEqual(run.returncode, 0)
        self.assertTrue(cache.is_dir())
        self.assertEqual(self.log.read_text(), str(cache) + "\n")

    def test_query_failure_raises(self) -> None:
        binary = self.make_binary("echo 'query failed' >&2; exit 3")
        with self.assertRaises(ValueError):
            oracle_query(binary, self.root, self.log)

    def test_query_invalid_output_raises(self) -> None:
        binary = self.make_binary("echo 'not json'")
        with self.assertRaises(ValueError):
            oracle_query(binary, self.root, self.log)

    def test_query_incomplete_raises(self) -> None:
        binary = self.make_binary("echo '{}'")
        with self.assertRaises(ValueError):
            oracle_query(binary, self.root, self.log)


FAKE_GO = """\
#!/usr/bin/env python3
import json
import os
import signal
import sys
from pathlib import Path


def claim(gate: Path) -> Path | None:
    for slot in sorted(gate.glob("slot-*")):
        try:
            os.close(os.open(slot / "claimed", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            continue
        return slot
    return None


def rendezvous(gate: Path, cache: Path) -> None:
    signal.alarm(120)
    slot = claim(gate)
    if slot is None:
        sys.exit(3)
    ready = os.open(slot / "ready", os.O_WRONLY | os.O_NONBLOCK)
    try:
        os.write(ready, f"{os.getpid()} {cache}\\n".encode())
    finally:
        os.close(ready)
    release = os.open(slot / "release", os.O_RDONLY)
    try:
        os.read(release, 1)
    finally:
        os.close(release)


args = sys.argv[1:]
if args[:1] == ["version"]:
    print("go version go1.27.5 dogfood-fake")
elif args[:2] == ["env", "-json"]:
    values = {
        "GOROOT": "/nonexistent/goroot",
        "GOTOOLDIR": "/nonexistent/goroot/pkg/tool",
        "GOOS": "linux",
        "GOARCH": "amd64",
        "GOVERSION": "go1.27.5",
    }
    print(json.dumps({key: values.get(key, "") for key in args[2:]}))
elif args[:1] == ["run"]:
    trace = Path(os.environ["GOCACHE"]) / "lint-runs"
    with trace.open("a") as log:
        log.write("x")
    mode = args[args.index("-mode") + 1]
    print(json.dumps({"mode": mode, "findings": []}), " " * trace.stat().st_size)
elif args[:2] == ["lint", "--json-diagnostics"]:
    first = Path(__file__).with_name("primary.jsonl")
    repeat = first.with_name("repeat.jsonl")
    print(first.read_text() if first.exists() else repeat.read_text(), file=sys.stderr)
    first.unlink(missing_ok=True)
elif args and args[0] in ("build", "test"):
    cache = Path(os.environ["GOCACHE"])
    cache.mkdir(parents=True, exist_ok=True)
    gate = os.environ.get("GO_GATE_DIR")
    if gate is not None:
        rendezvous(Path(gate), cache)
    marker = cache / "compiled.marker"
    hit = marker.exists()
    marker.write_text("compiled\\n")
    with (cache / "invocations.log").open("a") as log:
        log.write(("hit" if hit else "miss") + "\\n")
    trace = Path(os.environ["GOMODCACHE"]) / "cache-trace.log"
    with trace.open("a") as log:
        log.write(
            os.getcwd()
            + " "
            + os.environ["GOCACHE"]
            + " "
            + ("hit" if hit else "miss")
            + "\\n"
        )
    probe = Path(os.environ["GOMODCACHE"]) / "experiments.log"
    with probe.open("a") as fh:
        fh.write(os.environ.get("GOEXPERIMENT", "") + "\\n")
    sys.exit(int(os.environ.get("FAKE_GO_FAIL", "0")))
else:
    sys.exit(2)
"""


def installed_driver(root: Path, name: str = "go") -> Path:
    binary = root / "bin" / name
    tools = root / "pkg" / "tool"
    binary.parent.mkdir(parents=True, exist_ok=True)
    tools.mkdir(parents=True, exist_ok=True)
    binary.write_text(
        FAKE_GO.replace("/nonexistent/goroot", str(root)) + f"\n# {name}\n",
        encoding="utf-8",
    )
    binary.chmod(0o755)
    for tool in ("compile", "link", "asm", "cgo"):
        (tools / tool).write_text(f"{root}:{tool}", encoding="utf-8")
        (tools / tool).chmod(0o755)
    return binary


GATE_TIMEOUT = 60


class Rendezvous:
    """FIFO gate: each fake build announces its pid and cache, then parks until released."""

    def __init__(self, directory: Path, slots: int) -> None:
        self.directory = directory
        self.fds: list[tuple[int, int]] = []
        for index in range(slots):
            slot = directory / f"slot-{index}"
            slot.mkdir(parents=True)
            os.mkfifo(slot / "ready")
            os.mkfifo(slot / "release")
            ready = os.open(slot / "ready", os.O_RDONLY | os.O_NONBLOCK)
            release = os.open(slot / "release", os.O_RDWR | os.O_NONBLOCK)
            self.fds.append((ready, release))

    @property
    def env(self) -> dict[str, str]:
        return {"GO_GATE_DIR": str(self.directory)}

    def await_ready(self, index: int) -> tuple[int, Path]:
        import select

        ready, _ = self.fds[index]
        readable, _, _ = select.select([ready], [], [], GATE_TIMEOUT)
        if not readable:
            raise TimeoutError(f"build {index} did not reach the gate")
        pid, _, cache = os.read(ready, 4096).decode().partition(" ")
        return int(pid), Path(cache.strip())

    def release(self, index: int) -> None:
        _, release = self.fds[index]
        os.write(release, b"g")

    def close(self) -> None:
        for ready, release in self.fds:
            os.close(ready)
            os.close(release)


@unittest.skipUnless(os.name == "posix", "replay subprocesses require POSIX exec")
class ReplayCacheTests(unittest.TestCase):
    """Implicit caches belong to one run; explicit roots and evidence persist."""

    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.tmp = self.root / "tmp"
        self.tmp.mkdir()
        fixture = self.root / "fixture"
        source = fixture / "source"
        source.mkdir(parents=True)
        (source / "go.mod").write_text("module example.com/replay\n")
        (source / "main.go").write_text("package replay\n")
        modules = fixture / "modules"
        modules.mkdir()
        (modules / "sentinel.txt").write_text("module cache sentinel\n")
        digest = tree_hash(source, ("go.mod", "main.go"))
        entry = {
            "source_kind": "local",
            "source": "source",
            "module": "example.com/replay",
            "upstream": "https://example.com/replay",
            "cohort": "reference",
            "backend": "go-only",
            "cgo": 0,
            "operation": "build",
            "sum": digest,
        }
        (fixture / "manifest.json").write_text(
            json.dumps([{"id": "alpha", **entry}, {"id": "beta", **entry}])
        )
        self.fixture = fixture
        self.go = self.root / "fake-go"
        self.go.write_text(FAKE_GO)
        self.go.chmod(0o755)
        prior = self.root / "prior-evidence"
        prior.mkdir()
        (prior / "sentinel.txt").write_text("prior evidence sentinel\n")

    def environment(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        return {**os.environ, "TMPDIR": str(self.tmp), **(extra or {})}

    def command(self, out: Path, *extra: str) -> list[str]:
        return [
            sys.executable,
            str(Path(__file__).with_name("run.py")),
            "--manifest",
            str(self.fixture / "manifest.json"),
            "--go-oracle",
            str(self.go),
            "--go-candidate",
            str(self.go),
            "--source-root",
            str(self.root),
            "--module-cache",
            str(self.fixture / "modules"),
            "--stage",
            "oracle",
            "--out",
            str(out),
            *extra,
        ]

    def replay(
        self, out: Path, *extra: str, env: dict[str, str] | None = None
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            self.command(out, *extra),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
            env=self.environment(env),
        )

    def spawn(
        self, out: Path, env: dict[str, str] | None = None
    ) -> subprocess.Popen[str]:
        return subprocess.Popen(
            self.command(out),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=self.environment(env),
        )

    def trace(self) -> list[tuple[str, str, str]]:
        lines = (self.fixture / "modules" / "cache-trace.log").read_text().splitlines()
        rows: list[tuple[str, str, str]] = []
        for line in lines:
            work, _, outcome = line.rpartition(" ")
            cwd, _, gocache = work.rpartition(" ")
            rows.append((cwd, gocache, outcome))
        return rows

    def assert_released(self, caches: set[Path]) -> None:
        self.assertEqual(list(self.tmp.iterdir()), [])
        for cache in caches:
            self.assertFalse(cache.exists())

    def test_independent_reference_preflight(self) -> None:
        self.go = installed_driver(self.root / "stock")
        candidate = installed_driver(self.root / "fork")
        logos = installed_driver(self.root / "fork", "logos")
        alias = self.root / "alias"
        alias.symlink_to(self.go)
        wrapper = installed_driver(self.root / "stock", "wrapper")
        no_compile = installed_driver(self.root / "no-compile")
        no_link = installed_driver(self.root / "no-link")
        (no_compile.parent.parent / "pkg" / "tool" / "compile").unlink()
        (no_link.parent.parent / "pkg" / "tool" / "link").unlink()
        for label, driver in (
            ("same", self.go),
            ("alias", alias),
            ("wrapper", wrapper),
            ("missing-compile", no_compile),
            ("missing-link", no_link),
            ("independent", candidate),
        ):
            with self.subTest(driver=label):
                (self.fixture / "modules" / "cache-trace.log").unlink(missing_ok=True)
                result = self.replay(
                    self.root / f"{label}-result",
                    "--stage",
                    "go",
                    "--go-candidate",
                    str(driver),
                    "--stage",
                    "logos",
                    "--logos",
                    str(logos),
                )
                if label == "independent":
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(len(self.trace()), 6)
                else:
                    self.assertNotEqual(result.returncode, 0, result.stdout)
                    self.assertFalse(
                        (self.fixture / "modules" / "cache-trace.log").exists(),
                        "build started before reference validation",
                    )

    def test_external_oracle_launcher_preflight(self) -> None:
        stock = installed_driver(self.root / "stock")
        launcher = self.root / "launcher" / "go1.27.5"
        launcher.parent.mkdir(parents=True, exist_ok=True)
        launcher.write_bytes(stock.read_bytes())
        launcher.chmod(0o755)
        self.go = launcher
        candidate = installed_driver(self.root / "fork")
        logos = installed_driver(self.root / "fork", "logos")
        out = self.root / "launcher-result"
        result = self.replay(
            out,
            "--stage",
            "go",
            "--go-candidate",
            str(candidate),
            "--stage",
            "logos",
            "--logos",
            str(logos),
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(self.trace()), 6)
        report = json.loads((out / "report.json").read_text())
        self.assertEqual(report["reference"], "verified")
        self.assertEqual(
            report["tools"]["oracle"]["path"], str(launcher.resolve())
        )

    def test_external_oracle_launcher_gglint_uses_stock_go(self) -> None:
        stock = installed_driver(self.root / "stock")
        launcher = self.root / "launcher" / "go1.27.5"
        launcher.parent.mkdir(parents=True, exist_ok=True)
        launcher.write_bytes(stock.read_bytes())
        launcher.chmod(0o755)
        self.go = launcher
        candidate = installed_driver(self.root / "fork")
        gglint_log = self.root / "gglint-paths.log"
        gglint = self.root / "fake-gglint"
        gglint.write_text(
            "#!/usr/bin/env python3\n"
            "import json\n"
            "import os\n"
            "import shutil\n"
            "import sys\n"
            "from pathlib import Path\n"
            f"STOCK_GO = Path({str(stock.resolve())!r})\n"
            f"LOG = Path({str(gglint_log)!r})\n"
            "args = sys.argv[1:]\n"
            "if args[:1] == ['version'] or '--version' in args or '-version' in args:\n"
            "    print('fake gglint version 0.0.0')\n"
            "elif args[:1] == ['run']:\n"
            "    with LOG.open('a') as log:\n"
            "        log.write(os.environ.get('PATH', '') + '\\n')\n"
            "    found = shutil.which('go')\n"
            "    if found is None or Path(found).resolve() != STOCK_GO:\n"
            "        sys.exit(2)\n"
            "    mode = 'basic'\n"
            "    for index, arg in enumerate(args):\n"
            "        if arg in ('--mode', '-mode') and len(args) > index + 1:\n"
            "            mode = args[index + 1]\n"
            "        elif arg.startswith('--mode='):\n"
            "            mode = arg.split('=', 1)[1]\n"
            "        elif arg.startswith('-mode='):\n"
            "            mode = arg.split('=', 1)[1]\n"
            "        elif arg in ('basic', 'standard', 'strict'):\n"
            "            mode = arg\n"
            "    print(json.dumps({'mode': mode, 'findings': []}))\n"
            "else:\n"
            "    sys.exit(2)\n"
        )
        gglint.chmod(0o755)
        out = self.root / "gglint-result"
        result = self.replay(
            out,
            "--stage",
            "go",
            "--go-candidate",
            str(candidate),
            "--mode",
            "basic",
            "--stage",
            "gglint",
            "--gglint",
            str(gglint),
            env={
                "PATH": f"{candidate.parent}{os.pathsep}{os.environ['PATH']}"
            },
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads((out / "report.json").read_text())
        self.assertEqual(report["reference"], "verified")
        recorded = gglint_log.read_text().splitlines()
        self.assertTrue(recorded)
        for recorded_path in recorded:
            self.assertEqual(
                recorded_path.split(os.pathsep)[0],
                str(stock.parent.resolve()),
            )

    def test_single_driver_unverified(self) -> None:
        out = self.root / "single"
        result = self.replay(out)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads((out / "report.json").read_text())
        self.assertEqual(report["counts"], {"pass": 2})
        self.assertIn('"unverified"', json.dumps(report))

    def test_mode_logs_survive_replay(self) -> None:
        self.go = installed_driver(self.root / "stock")
        for duplicate in (False, True):
            with self.subTest(duplicate=duplicate):
                out = self.root / ("duplicate" if duplicate else "distinct")
                result = self.replay(
                    out,
                    "--gglint",
                    str(self.go),
                    "--stage",
                    "gglint",
                    "--mode",
                    "basic",
                    "--mode",
                    "strict",
                    *(("--mode", "basic") if duplicate else ()),
                )
                if duplicate and result.returncode:
                    self.assertIn("mode", result.stderr.lower())
                    self.assertFalse(out.exists())
                    continue
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assert_mode_evidence(out)

    def assert_mode_evidence(self, out: Path) -> None:
        report = json.loads((out / "report.json").read_text())
        runs = [report["go_environment"]["run"]]
        for version in report["versions"].values():
            runs.append(version["run"])
            if "toolchain" in version:
                runs.append(version["toolchain"]["run"])
        self.assertEqual(len(report["cases"]), 2)
        for row in report["cases"]:
            for entry in row["stages"]:
                runs.append(entry["run"])
                if entry["stage"] == "gglint":
                    runs.append(entry["repeat"])
        self.assert_log_files(runs)
        self.assertEqual(report["modes"], ["basic", "strict"])
        for row in report["cases"]:
            self.assertEqual(
                [(entry["stage"], entry["mode"]) for entry in row["stages"]],
                [("oracle", ""), ("gglint", "basic"), ("gglint", "strict")],
            )

    def assert_log_files(self, runs: list[dict[str, str]]) -> None:
        identities: set[tuple[int, int]] = set()
        for run in runs:
            for stream in ("stdout", "stderr"):
                path = Path(run[stream])
                info = path.stat()
                identity = (info.st_dev, info.st_ino)
                with self.subTest(path=path):
                    self.assertEqual(file_hash(path), run[stream + "_sha256"])
                    self.assertNotIn(identity, identities)
                identities.add(identity)

    def test_invalid_lint_evidence_fails_primary_and_repeat_jobs(self) -> None:
        self.go = installed_driver(self.root / "stock")
        logos = installed_driver(self.root / "fork", "logos")
        warning = EvidenceTests.diagnostic(severity="warn")
        valid = json.dumps(warning)
        del warning["provenance"]
        invalid = json.dumps(warning)
        for phase, first, second in (
            ("primary", invalid, invalid),
            ("repeat", valid, invalid),
            ("valid", valid, valid),
        ):
            with self.subTest(phase=phase):
                logos.with_name("primary.jsonl").write_text(first)
                logos.with_name("repeat.jsonl").write_text(second)
                out = self.root / phase
                job = self.replay(
                    out,
                    "--only",
                    "alpha",
                    "--stage",
                    "logos-lint",
                    "--logos",
                    str(logos),
                )
                report = json.loads((out / "report.json").read_text())
                stage = report["cases"][0]["stages"][-1]
                expected = "findings" if phase == "valid" else "invalid-report"
                self.assertEqual(stage["stage"], "logos-lint")
                self.assertEqual(stage["assessment"]["status"], expected)
                if phase != "primary":
                    self.assertEqual(stage["repeat_assessment"]["status"], expected)
                self.assertEqual(
                    job.returncode, 0 if phase == "valid" else 1, job.stderr
                )
                self.assertEqual(report["counts"], {"pass": 1, expected: 1})

    def test_implicit_cache_reused_within_run_then_released(self) -> None:
        out = self.root / "evidence"
        gate = Rendezvous(self.root / "gate", 2)
        process = self.spawn(out, gate.env)
        self.addCleanup(process.kill)
        try:
            for index in range(2):
                _, cache = gate.await_ready(index)
                self.assertTrue(cache.is_dir())
                gate.release(index)
            _, stderr = process.communicate(timeout=120)
        finally:
            gate.close()
        self.assertEqual(process.returncode, 0, stderr)
        report = json.loads((out / "report.json").read_text())
        self.assertTrue(report["complete"])
        self.assertFalse((out / "cache").exists())
        rows = self.trace()
        self.assertEqual(len(rows), 2)
        caches = {Path(gocache) for _, gocache, _ in rows}
        self.assertEqual(len(caches), 1)
        self.assertTrue(next(iter(caches)).is_relative_to(self.tmp))
        self.assertTrue(all(cwd.startswith(str(out / "work")) for cwd, _, _ in rows))
        self.assertEqual([outcome for _, _, outcome in rows], ["miss", "hit"])
        self.assert_released(caches)

    def test_failed_run_releases_implicit_cache_and_preserves_evidence(self) -> None:
        out = self.root / "evidence"
        result = self.replay(out, env={"FAKE_GO_FAIL": "1"})
        self.assertEqual(result.returncode, 1, result.stderr)
        report = json.loads((out / "report.json").read_text())
        self.assertTrue(report["complete"])
        self.assertEqual(report["counts"]["upstream-failed"], 2)
        self.assertFalse((out / "cache").exists())
        self.assert_released({Path(gocache) for _, gocache, _ in self.trace()})
        self.assertTrue((self.root / "prior-evidence" / "sentinel.txt").exists())
        self.assertTrue((self.fixture / "modules" / "sentinel.txt").exists())

    def test_launch_environment_keeps_base_experiment(self) -> None:
        out = self.root / "evidence"
        result = self.replay(out)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads((out / "report.json").read_text())
        self.assertTrue(report["complete"])
        experiments = (
            self.fixture / "modules" / "experiments.log"
        ).read_text().splitlines()
        self.assertEqual(experiments, ["", ""])

    def test_launch_environment_keeps_base_experiment_for_logos_stage(self) -> None:
        self.go = installed_driver(self.root / "stock")
        logos = installed_driver(self.root / "fork", "logos")
        out = self.root / "evidence"
        result = self.replay(out, "--stage", "logos", "--logos", str(logos))
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads((out / "report.json").read_text())
        self.assertTrue(report["complete"])
        experiments = (
            self.fixture / "modules" / "experiments.log"
        ).read_text().splitlines()
        self.assertEqual(experiments, ["", "", "", ""])
        effective = [
            entry["effective_goexperiment"]
            for case in report["cases"]
            for entry in case["stages"]
        ]
        self.assertEqual(effective, ["", "logosarena", "", "logosarena"])

    def test_interrupt_releases_implicit_cache(self) -> None:
        out = self.root / "evidence"
        gate = Rendezvous(self.root / "gate", 1)
        process = self.spawn(out, gate.env)
        self.addCleanup(process.kill)
        try:
            pid, cache = gate.await_ready(0)
            self.assertTrue(cache.is_dir())
            process.send_signal(signal.SIGINT)
            process.communicate(timeout=60)
        finally:
            gate.close()
        self.assertNotEqual(process.returncode, 0)
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)
        self.assertFalse((out / "cache").exists())
        self.assertTrue((out / "report.json").exists())
        self.assert_released({cache})
        self.assertTrue((self.root / "prior-evidence" / "sentinel.txt").exists())

    def test_sigterm_releases_implicit_cache_and_reaps_child(self) -> None:
        out = self.root / "evidence-sigterm"
        gate = Rendezvous(self.root / "gate-sigterm", 1)
        process = self.spawn(out, gate.env)
        self.addCleanup(process.kill)
        try:
            pid, cache = gate.await_ready(0)
            self.assertTrue(cache.is_dir())
            process.send_signal(signal.SIGTERM)
            process.communicate(timeout=60)
        finally:
            gate.close()
        self.assertEqual(process.returncode, 128 + int(signal.SIGTERM))
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)
        self.assertFalse((out / "cache").exists())
        self.assertFalse((out / "work").exists())
        self.assertTrue((out / "report.json").exists())
        self.assert_released({cache})
        self.assertTrue((self.root / "prior-evidence" / "sentinel.txt").exists())

    def test_concurrent_replays_use_separate_temporary_caches(self) -> None:
        outs = [self.root / "evidence-1", self.root / "evidence-2"]
        gates = [Rendezvous(self.root / f"gate-{index}", 2) for index in range(2)]
        processes = [self.spawn(out, gate.env) for out, gate in zip(outs, gates)]
        for process in processes:
            self.addCleanup(process.kill)
        try:
            for index in range(2):
                for gate in gates:
                    gate.await_ready(index)
                for gate in gates:
                    gate.release(index)
            outputs = [process.communicate(timeout=120) for process in processes]
        finally:
            for gate in gates:
                gate.close()
        self.assertTrue(all(process.returncode == 0 for process in processes), outputs)
        rows = self.trace()
        self.assert_released({Path(gocache) for _, gocache, _ in rows})
        per_out: dict[str, list[tuple[str, str]]] = {}
        for cwd, gocache, outcome in rows:
            owner = next(out for out in outs if cwd.startswith(str(out / "work")))
            per_out.setdefault(str(owner), []).append((gocache, outcome))
        self.assertEqual(len(per_out), 2)
        caches = {gocache for runs in per_out.values() for gocache, _ in runs}
        self.assertEqual(len(caches), 2)
        for runs in per_out.values():
            self.assertEqual(len({gocache for gocache, _ in runs}), 1)
            self.assertEqual(sorted(outcome for _, outcome in runs), ["hit", "miss"])
        self.assertTrue((self.root / "prior-evidence" / "sentinel.txt").exists())

    def test_explicit_cache_root_persists_across_runs(self) -> None:
        cache_root = self.root / "explicit-cache"
        cache_root.mkdir()
        sentinel = cache_root / "sentinel.txt"
        sentinel.write_text("explicit cache sentinel\n")
        for name in ("evidence-1", "evidence-2"):
            result = self.replay(self.root / name, "--cache-root", str(cache_root))
            self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(sentinel.read_text(), "explicit cache sentinel\n")
        self.assertTrue((cache_root / "oracle").is_dir())
        invocations = (cache_root / "oracle" / "invocations.log").read_text().split()
        self.assertEqual(invocations, ["miss", "hit", "hit", "hit"])
        self.assertTrue((self.root / "prior-evidence" / "sentinel.txt").exists())
        self.assertTrue((self.fixture / "modules" / "sentinel.txt").exists())


if __name__ == "__main__":
    unittest.main()
