"""Local release-executor probes. A built checkout is needed only for the positive case."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import TypedDict
from unittest import mock

import sdk_archive

ROOT = Path(__file__).resolve().parents[3]


class Command(TypedDict):
    cwd: str
    stdout: str
    stderr: str
    exit_code: int
    argv: list[str]


class Receipt(TypedDict):
    revision: str
    host: str
    target: str
    archive: str
    status: str
    failure: str
    sha256: str
    mode: str
    cold: dict[str, str]
    warm: dict[str, str]
    commands: dict[str, Command]


class SDKArchiveTests(unittest.TestCase):
    def setUp(self) -> None:
        sandbox = tempfile.TemporaryDirectory()
        self.addCleanup(sandbox.cleanup)
        self.work = Path(sandbox.name)
        self.evidence = self.work / 'logos-release-sdk/evidence'
        if 'TESTED_REVISION' in os.environ:
            self.revision = os.environ['TESTED_REVISION']
        else:
            self.revision = subprocess.check_output(
                ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True
            ).strip()
        self.env = dict(os.environ, GITHUB_WORKSPACE=str(ROOT), RUNNER_TEMP=str(self.work),
                        TESTED_REVISION=self.revision, GITHUB_JOB='sdk', GOENV='off',
                        GOPROXY='off', GOTOOLCHAIN='local')
        self.candidate = Path(self.env.pop('GOROOT', str(ROOT))).resolve()
        if 'UPROOT1274' in self.env:
            upstream = Path(self.env['UPROOT1274']).resolve()
            self.env['PATH'] = os.pathsep.join((str(upstream / 'bin'), self.env['PATH']))
            self.stock = upstream / 'bin/go'
        else:
            stock = shutil.which('go')
            if stock is None:
                self.fail('set UPROOT1274 or put upstream Go on PATH')
            self.stock = Path(stock).resolve()
        system, arch, root = subprocess.check_output(
            [self.stock, 'env', 'GOHOSTOS', 'GOHOSTARCH', 'GOROOT'], env=self.env, text=True
        ).splitlines()
        self.target = f'{system}/{arch}'
        self.tools = Path('pkg/tool') / f'{system}_{arch}'
        self.upstream = Path(root).resolve()
        if 'UPROOT1274' in self.env:
            self.assertEqual(self.upstream, Path(self.env['UPROOT1274']).resolve())
        self.assertNotEqual(self.upstream, self.candidate)
        self.assertEqual(self.stock.resolve(), (self.upstream / 'bin/go').resolve())
        self.archive = self.work / f'logos-0.1.0-{system}-{arch}.tar.gz'
        self.sums = self.work / 'SHA256SUMS'

    def without_compiler(self) -> str:
        members = {f'bin/{driver}': self.upstream / 'bin/go' for driver in ('go', 'logos')}
        for tool in ('asm', 'link'):
            members[str(self.tools / tool)] = self.upstream / self.tools / tool
        return self.package(members)

    def package(self, members: dict[str, Path]) -> str:
        with tarfile.open(self.archive, 'w:gz', compresslevel=1, dereference=True) as sdk:
            for name, path in members.items():
                sdk.add(path, arcname=f'logos/{name}')
        with self.archive.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        self.sums.write_text(f'{digest}  {self.archive.name}\n', encoding='ascii')
        return digest

    def qualify(self, expected: str) -> Receipt:
        result = subprocess.run(
            ['bash', ROOT / '.github/scripts/release-acceptance.sh', 'sdk',
             self.archive, self.sums, self.target], cwd=self.work,
            env=dict(self.env, GOROOT=str(self.upstream), GOTOOLCHAIN='auto',
                     GOCACHE=str(self.work / 'inherited-cache')),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False,
        )
        self.assertEqual(result.returncode == 0, expected == 'passed', result.stdout)
        receipt = self.evidence / 'sdk.json'
        self.assertTrue(receipt.is_file(), result.stdout)
        report: Receipt = json.loads(receipt.read_text(encoding='utf-8'))
        self.assertEqual(report['revision'], self.revision)
        self.assertEqual(report['host'], self.target)
        self.assertEqual(report['target'], self.target)
        self.assertEqual(report['archive'], self.archive.name)
        self.assertEqual(report['status'], expected)
        return report

    def test_unavailable_hosts(self) -> None:
        receipts = self.work / 'receipts'
        receipts.mkdir()
        subprocess.run(
            ['bash', ROOT / '.github/scripts/release-acceptance.sh', 'sdk-table', receipts],
            env=self.env, cwd=self.work, check=True,
        )
        table = json.loads((self.evidence / 'sdk-table.json').read_text(encoding='utf-8'))
        self.assertEqual(set(table), {f'{system}/{arch}' for system in ('linux', 'darwin', 'windows')
                                      for arch in ('amd64', 'arm64')})
        for row in table.values():
            self.assertEqual(row['status'], 'unverified')

    def combine(self, *reports: Mapping[str, object], expected: int = 0) -> dict[str, dict[str, object]]:
        receipts = Path(tempfile.mkdtemp(dir=self.work))
        for index, report in enumerate(reports):
            (receipts / f'{index}.json').write_text(json.dumps(report), encoding='utf-8')
        result = subprocess.run(
            ['bash', ROOT / '.github/scripts/release-acceptance.sh', 'sdk-table', receipts],
            env=self.env, cwd=self.work, capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, expected, result.stderr)
        self.assertNotIn('Traceback', result.stderr)
        return json.loads((self.evidence / 'sdk-table.json').read_text(encoding='utf-8'))

    def test_table_boundaries(self) -> None:
        report: Receipt = {
            'revision': self.revision, 'target': 'linux/amd64', 'host': 'linux/amd64',
            'archive': 'logos-0.1.0-linux-amd64.tar.gz', 'sha256': '1' * 64,
            'mode': 'inspection', 'commands': {}, 'status': 'passed', 'failure': '',
            'cold': {}, 'warm': {},
        }
        emulated: Receipt = {**report, 'mode': 'emulation', 'host': 'darwin/arm64'}
        row = self.combine(report, emulated)['linux/amd64']
        self.assertEqual(row['status'], 'unverified')
        self.assertEqual(row['inspection'], report)
        self.assertEqual(row['emulation'], emulated)
        failed: Receipt = {**report, 'mode': 'native', 'status': 'failed', 'failure': 'missing compiler'}
        row = self.combine(failed, report, expected=1)['linux/amd64']
        self.assertEqual(row['status'], 'failed')
        self.assertEqual(row['native'], failed)
        self.assertNotIn('inspection', self.combine(report, report, expected=1)['linux/amd64'])
        wrong: Receipt = {**report, 'revision': ('0' if self.revision[0] != '0' else '1') + self.revision[1:]}
        self.assertNotIn('inspection', self.combine(wrong, expected=1)['linux/amd64'])
        for key in report.keys() - {'cold', 'warm'}:
            with self.subTest(missing=key):
                partial: dict[str, object] = dict(report)
                del partial[key]
                self.assertNotIn('inspection', self.combine(partial, expected=1)['linux/amd64'])

    def job_table(self, reports: dict[str, Receipt | None], expected: int,
                  *, result_status: str = 'success') -> dict[str, dict[str, object]]:
        script = ROOT / '.github/scripts/release-acceptance.sh'
        hosts = [{'runner': 'depot-' + key.replace('/', '-'), 'system': key.split('/')[0],
                  'arch': key.split('/')[1]} for key in reports]
        output = self.work / 'plan'
        output.write_text('', encoding='utf-8')
        subprocess.run(['bash', script, 'sdk-plan'], cwd=self.work, check=True,
                       env=dict(self.env, SDK_DEPOT_HOSTS=json.dumps(hosts), GITHUB_OUTPUT=str(output)))
        plan = output.read_text(encoding='utf-8').strip().removeprefix('hosts=')
        jobs = {'sdk-plan': {'result': 'success', 'outputs': {'hosts': plan}}}
        for key in json.loads(plan):
            target = key.replace('_', '/')
            report = reports.get(target)
            jobs['sdk-' + key.replace('_', '-')] = {
                'result': result_status if target in reports else 'skipped',
                'outputs': {'receipt': json.dumps(report)} if report else {},
            }
        result = subprocess.run(['bash', script, 'sdk-table', '--jobs'], cwd=self.work,
                                env=dict(self.env, SDK_JOBS=json.dumps(jobs), SDK_VERSION='0.1.0'),
                                capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, expected, result.stderr)
        self.assertNotIn('Traceback', result.stderr)
        return json.loads((self.evidence / 'sdk-table.json').read_text(encoding='utf-8'))

    def test_configured_missing_receipt(self) -> None:
        rows = self.job_table({'linux/amd64': None}, 1)
        self.assertEqual(rows['linux/amd64']['status'], 'failed')
        failure = rows['linux/amd64']['failure']
        if not isinstance(failure, str):
            self.fail(f'expected a failure summary, got {failure!r}')
        self.assertIn('missing', failure)
        self.assertEqual(rows['windows/arm64']['status'], 'unverified')

    def test_failed_job_retains_native_history(self) -> None:
        self.without_compiler()
        report = self.qualify('failed')
        row = self.job_table({self.target: report}, 1, result_status='failure')[self.target]
        self.assertEqual(row['status'], 'failed')
        self.assertEqual(row['native'], report)
        self.assertIn('compile', str(row['failure']))

    def test_unusable_runner(self) -> None:
        for status in ('skipped', 'cancelled', 'failure'):
            with self.subTest(status=status):
                row = self.job_table({self.target: None}, 1, result_status=status)[self.target]
                self.assertEqual(row['status'], 'unverified')
                self.assertEqual(row['job_result'], status)
                self.assertNotIn('native', row)

    def test_installer_failure(self) -> None:
        subprocess.run(
            [sys.executable, '-B', Path(__file__).with_name('sdk_archive.py'), 'sdk-failure'],
            cwd=self.work, check=True,
            env=dict(self.env, GITHUB_JOB='sdk-' + self.target.replace('/', '-'), SDK_VERSION='0.1.0',
                     SDK_STOCK_OUTCOME='failure', SDK_QUALIFY_OUTCOME='skipped'),
        )
        report = json.loads((self.evidence / 'sdk.json').read_text(encoding='utf-8'))
        self.assertEqual(report['stage'], 'install-stock')
        self.assertEqual(report['commands']['install-stock']['outcome'], 'failure')
        row = self.job_table({self.target: report}, 1, result_status='failure')[self.target]
        self.assertEqual(row['status'], 'unverified')
        self.assertEqual(row['inspection'], report)

    def test_release_download_failures(self) -> None:
        release = self.work / 'repo/releases/download/v0.1.0'
        release.mkdir(parents=True)
        sums = release / 'SHA256SUMS'
        for stage in ('download-sums', 'verify-sums', 'download-archive'):
            with self.subTest(stage=stage):
                if stage != 'download-sums':
                    sums.write_bytes(b'wrong manifest')
                pin = hashlib.sha256(b'wrong manifest').hexdigest() if stage == 'download-archive' else '0' * 64
                result = subprocess.run(
                    ['bash', ROOT / '.github/scripts/release-acceptance.sh', 'sdk',
                     self.archive, self.sums, self.target, '--release'],
                    env=dict(self.env, SDK_VERSION='0.1.0', SDK_SUMS_SHA256=pin,
                             GITHUB_SERVER_URL=self.work.as_uri(), GITHUB_REPOSITORY='repo'),
                    cwd=self.work, capture_output=True, text=True, check=False,
                )
                self.assertEqual(result.returncode, 1, result.stderr)
                report = json.loads((self.evidence / 'sdk.json').read_text(encoding='utf-8'))
                self.assertEqual(report['stage'], stage)
                commands = report['commands']
                if stage != 'download-sums':
                    self.assertEqual(commands['download-sums']['exit_code'], 0)
                if stage == 'verify-sums':
                    self.assertNotIn('download-archive', commands)
                    self.assertIn('digest mismatch', report['failure'])
                else:
                    self.assertNotEqual(commands[stage]['exit_code'], 0)
                row = self.job_table({self.target: report}, 1, result_status='failure')[self.target]
                self.assertEqual(row['inspection'], report)
                self.assertEqual(row['failure'], report['failure'])
                self.assertEqual(row['status'], 'unverified')

    def test_timeout_preserves_previous_result(self) -> None:
        self.evidence.mkdir(parents=True)
        report = sdk_archive.initial_report(self.revision, self.archive.name, self.target)
        qualification = sdk_archive.Qualification(report, self.evidence)
        qualification.execute('first', sys.executable, '-c', 'print(42)', cwd=self.work)
        with self.assertRaisesRegex(ValueError, 'timed out'):
            qualification.execute('blocked', sys.executable, '-c',
                                'import threading; threading.Event().wait()', cwd=self.work, timeout=0)
        saved = json.loads((self.evidence / 'sdk.json').read_text(encoding='utf-8'))
        self.assertEqual(saved['stage'], 'blocked')
        self.assertEqual(saved['commands']['first']['stdout'], '42')
        self.assertEqual(saved['commands']['first']['exit_code'], 0)
        self.assertEqual(saved['commands']['blocked']['outcome'], 'timeout')
        self.assertIsNone(saved['commands']['blocked']['exit_code'])
        row = self.job_table({self.target: saved}, 1, result_status='failure')[self.target]
        self.assertEqual(row['inspection'], saved)
        self.assertIn('timed out', str(row['failure']))

    def test_digest_precedes_extraction(self) -> None:
        self.without_compiler()
        self.archive.write_bytes(b'not a gzip stream')
        report = self.qualify('failed')
        self.assertRegex(report['failure'], r'(?i)digest|sha256|checksum')
        self.assertEqual(report['sha256'], hashlib.sha256(b'not a gzip stream').hexdigest())

    def test_missing_compiler_with_system_go(self) -> None:
        subprocess.run(['go', 'tool', 'compile', '-V'], env=self.env, check=True)
        digest = self.without_compiler()
        report = self.qualify('failed')
        self.assertEqual(report['sha256'], digest)
        self.assertIn('compile', report['failure'])

    def test_missing_gofmt_with_system_go(self) -> None:
        members = ('bin/go', 'bin/logos', 'src', 'lib', 'go.env', 'VERSION', 'pkg/include', self.tools)
        digest = self.package({str(name): self.candidate / name for name in members})
        report = self.qualify('failed')
        self.assertEqual(report['sha256'], digest)
        self.assertIn('gofmt', report['failure'])

    def test_formatter_probe_under_windows_text_mode(self) -> None:
        sdk = self.work.resolve() / 'sdk'
        tools = sdk / self.tools
        for tool in (*(tools / name for name in ('compile', 'asm', 'link')),
                     *(sdk / 'bin' / name for name in ('go', 'logos', 'gofmt'))):
            path = tool.with_name(tool.name + sdk_archive.EXE)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
            path.chmod(0o755)
        self.evidence.mkdir(parents=True)
        report = sdk_archive.initial_report(self.revision, self.archive.name, self.target)
        write_text = Path.write_text

        def windows_text(path: Path, data: str, encoding: str | None = None,
                         errors: str | None = None, newline: str | None = None) -> int:
            return write_text(path, data, encoding=encoding, errors=errors,
                              newline='\r\n' if newline is None else newline)

        def tool(argv: list[str], **_: object) -> subprocess.CompletedProcess[str]:
            output = ''
            if argv[1] == 'env':
                output = '\n'.join([str(sdk), str(tools), *self.target.split('/')])
            elif argv[1] == '-l' and b'\r' in Path(argv[2]).read_bytes():
                output = argv[2]
            return subprocess.CompletedProcess(argv, 0, output, '')

        with mock.patch.object(Path, 'write_text', windows_text), \
                mock.patch.object(subprocess, 'run', tool), \
                self.assertRaisesRegex(ValueError, 'unexpected Go version'):
            sdk_archive.smoke(sdk, self.work, report, self.evidence)

    def test_native_relocation(self) -> None:
        members = ('bin/go', 'bin/logos', 'bin/gofmt', 'src', 'lib', 'go.env', 'VERSION', 'pkg/include', self.tools)
        digest = self.package({str(name): self.candidate / name for name in members})
        report = self.qualify('passed')
        self.assertEqual(report['sha256'], digest)
        self.assertEqual(report['mode'], 'native')
        cold, warm = report['cold'], report['warm']
        original = Path(cold['root'])
        self.assertIn(' ', str(original.relative_to(self.work)))
        self.assertFalse(original.exists())
        self.assertNotEqual(cold['root'], warm['root'])
        self.assertEqual(cold['cache'], warm['cache'])
        self.assertNotEqual(Path(cold['cache']), self.work / 'inherited-cache')
        self.assertTrue(cold['empty_caches'])
        for phase in (cold, warm):
            root = Path(phase['root'])
            self.assertTrue(root.is_relative_to(self.work))
            self.assertEqual(Path(phase['goroot']), root)
            self.assertEqual(Path(phase['tooldir']), root / self.tools)
            for driver in ('go', 'logos', 'gofmt'):
                self.assertEqual(Path(phase[driver]), root / 'bin' / driver)
        for step in ('go-version', 'logos-version', 'plain-run', 'logos-run',
                     'logos-error', 'eject', 'stock-build', 'warm-build'):
            self.assertEqual(report['commands'][step]['exit_code'], 0, step)
        self.assertEqual(Path(report['commands']['stock-build']['argv'][0]).resolve(),
                         self.stock.resolve())
        system, arch = self.target.split('/')
        other_arch = 'arm64' if arch == 'amd64' else 'amd64'
        other = f'{system}/{other_arch}'
        second: Receipt = json.loads(json.dumps(report).replace(self.target, other)
                            .replace(f'{system}_{arch}', f'{system}_{other_arch}')
                            .replace(f'{system}-{arch}', f'{system}-{other_arch}')
                            .replace(f'{system}\\n{arch}', f'{system}\\n{other_arch}'))
        second['sha256'] = '2' * 64
        rows = self.job_table({self.target: report, other: second}, 0)
        for target, record in ((self.target, report), (other, second)):
            self.assertEqual(rows[target]['status'], 'passed')
            self.assertEqual(rows[target]['native'], record)
        rows = self.job_table({self.target: report, other: None}, 1)
        self.assertEqual(rows[self.target]['native'], report)
        self.assertEqual(rows[other]['status'], 'failed')
        for phase_name in ('cold', 'warm'):
            for field in ('root', 'cache', 'empty_caches', 'goroot', 'tooldir', 'go', 'logos', 'gofmt'):
                with self.subTest(phase=phase_name, missing=field):
                    broken: Receipt = json.loads(json.dumps(report))
                    details = broken['cold'] if phase_name == 'cold' else broken['warm']
                    del details[field]
                    self.assertNotIn('native', self.combine(broken, expected=1)[self.target])
        for step in ('stock-version', 'stock-compiler', 'stock-env', 'warm-logos-env', 'cold-go-env', 'warm-build',
                     'cold-gofmt', 'warm-gofmt'):
            with self.subTest(step=step):
                broken = json.loads(json.dumps(report))
                broken['commands'][step]['argv'][0] = 'go'
                self.assertNotIn('native', self.combine(broken, expected=1)[self.target])
        report['commands']['stock-version']['stdout'] = f'go version go0.0.0 {self.target}'
        self.assertNotIn('native', self.combine(report, expected=1)[self.target])

    def test_missing_any_required_executable_with_system_go(self) -> None:
        subprocess.run(['go', 'tool', 'compile', '-V'], env=self.env, check=True)
        base_members = {
            'bin/go': self.upstream / 'bin/go',
            'bin/logos': self.upstream / 'bin/go',
            'bin/gofmt': self.upstream / 'bin/gofmt',
            str(self.tools / 'compile'): self.upstream / self.tools / 'compile',
            str(self.tools / 'asm'): self.upstream / self.tools / 'asm',
            str(self.tools / 'link'): self.upstream / self.tools / 'link',
        }
        for missing_key, label in (
            ('bin/go', 'go'),
            ('bin/logos', 'logos'),
            ('bin/gofmt', 'gofmt'),
            (str(self.tools / 'compile'), 'compile'),
            (str(self.tools / 'asm'), 'asm'),
            (str(self.tools / 'link'), 'link'),
        ):
            with self.subTest(missing=missing_key):
                members = {k: v for k, v in base_members.items() if k != missing_key}
                digest = self.package(members)
                report = self.qualify('failed')
                self.assertEqual(report['sha256'], digest)
                self.assertIn(label, report['failure'])

    def build_cross_stub(self, target: str) -> Path:
        system, arch = target.split('/')
        suffix = '.exe' if system == 'windows' else ''
        stub_dir = self.work / f'stub-{system}-{arch}'
        stub_dir.mkdir(exist_ok=True)
        (stub_dir / 'go.mod').write_text('module example.com/stub\n\ngo 1.27\n', encoding='utf-8')
        (stub_dir / 'main.go').write_text('package main\n\nfunc main() {}\n', encoding='utf-8')
        out = stub_dir / ('stub' + suffix)
        driver = self.candidate / 'bin/go'
        if not driver.is_file():
            driver = self.stock
        env = dict(
            self.env,
            GOROOT=str(driver.parents[1]),
            GOOS=system,
            GOARCH=arch,
            CGO_ENABLED='0',
            GOCACHE=str(self.work / 'cross-build-cache'),
        )
        subprocess.run([driver, 'build', '-o', out, '.'], cwd=stub_dir, env=env, check=True)
        return out

    def write_disposable_sdk_archive(
        self,
        target: str,
        binary: Path,
        *,
        omit: str = '',
        override: tuple[str, Path] | None = None,
        non_executable: str = '',
    ) -> tuple[Path, Path, str]:
        system, arch = target.split('/')
        windows = system == 'windows'
        ext = 'zip' if windows else 'tar.gz'
        suffix = '.exe' if windows else ''
        archive = self.work / f'logos-0.1.0-{system}-{arch}.{ext}'
        sums = self.work / f'SHA256SUMS-{system}-{arch}'
        tools = f'pkg/tool/{system}_{arch}'
        meta_dir = self.work / f'meta-{system}-{arch}'
        meta_dir.mkdir(exist_ok=True)
        version_file = meta_dir / 'VERSION'
        version_file.write_text('go1.27.5\n', encoding='utf-8')
        go_env_file = meta_dir / 'go.env'
        go_env_file.write_text('GOTOOLCHAIN=local\n', encoding='utf-8')
        marker_file = meta_dir / 'placeholder.h'
        marker_file.write_text('/* header */\n', encoding='utf-8')
        files: dict[str, Path] = {
            'VERSION': version_file,
            'go.env': go_env_file,
            'src/placeholder.go': marker_file,
            'lib/placeholder.txt': marker_file,
            'pkg/include/textflag.h': marker_file,
            f'bin/go{suffix}': binary,
            f'bin/logos{suffix}': binary,
            f'bin/gofmt{suffix}': binary,
            f'{tools}/compile{suffix}': binary,
            f'{tools}/asm{suffix}': binary,
            f'{tools}/link{suffix}': binary,
        }
        if omit:
            del files[omit]
        if override is not None:
            files[override[0]] = override[1]
        if windows:
            with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
                for rel, path in sorted(files.items()):
                    info = zipfile.ZipInfo(f'logos/{rel}')
                    mode = 0o644 if rel == non_executable else (0o755 if rel.endswith(suffix) else 0o644)
                    info.external_attr = ((0o100000 | mode) & 0xFFFF) << 16
                    zf.writestr(info, path.read_bytes())
        else:
            with tarfile.open(archive, 'w:gz', compresslevel=1) as tf:
                for rel, path in sorted(files.items()):
                    ti = tarfile.TarInfo(f'logos/{rel}')
                    raw = path.read_bytes()
                    ti.size = len(raw)
                    is_bin = rel.startswith(('bin/', 'pkg/tool/'))
                    ti.mode = 0o644 if rel == non_executable else (0o755 if is_bin else 0o644)
                    import io
                    tf.addfile(ti, io.BytesIO(raw))
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        sums.write_text(f'{digest}  {archive.name}\n', encoding='ascii')
        return archive, sums, digest

    def inspect_sdk(self, archive: Path, sums: Path, target: str, expected: str) -> Receipt:
        result = subprocess.run(
            ['bash', ROOT / '.github/scripts/release-acceptance.sh', 'sdk-inspect',
             archive, sums, target],
            cwd=self.work, env=self.env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, check=False,
        )
        self.assertEqual(result.returncode == 0, expected == 'passed', result.stdout)
        receipt = self.evidence / 'sdk.json'
        self.assertTrue(receipt.is_file(), result.stdout)
        report: Receipt = json.loads(receipt.read_text(encoding='utf-8'))
        self.assertEqual(report['mode'], 'inspection')
        self.assertEqual(report['target'], target)
        self.assertEqual(report['archive'], archive.name)
        self.assertEqual(report['status'], expected)
        return report

    def test_local_cross_built_archives_and_inspection(self) -> None:
        host_binary = self.stock
        arm64_bin = self.build_cross_stub('linux/arm64')
        darwin_bin = self.build_cross_stub('darwin/arm64')
        win_bin = self.build_cross_stub('windows/amd64')

        passed_reports: list[Receipt] = []
        for target, binary in (
            ('linux/arm64', arm64_bin),
            ('darwin/arm64', darwin_bin),
            ('windows/amd64', win_bin),
        ):
            archive, sums, digest = self.write_disposable_sdk_archive(target, binary)
            report = self.inspect_sdk(archive, sums, target, 'passed')
            self.assertEqual(report['sha256'], digest)
            self.assertEqual(report['failure'], '')
            passed_reports.append(report)

        table = self.combine(*passed_reports, expected=0)
        for report in passed_reports:
            row = table[report['target']]
            self.assertEqual(row['status'], 'unverified')
            self.assertEqual(row['inspection'], report)

        # Reject host ELF binary slipped into cross-built windows/amd64 ZIP or linux/arm64 tarball.
        bad_zip, bad_zip_sums, _ = self.write_disposable_sdk_archive(
            'windows/amd64', win_bin, override=('pkg/tool/windows_amd64/link.exe', host_binary)
        )
        bad_win_report = self.inspect_sdk(bad_zip, bad_zip_sums, 'windows/amd64', 'failed')
        self.assertIn('PE', bad_win_report['failure'])

        bad_tar, bad_tar_sums, _ = self.write_disposable_sdk_archive(
            'linux/arm64', arm64_bin, override=('bin/logos', host_binary)
        )
        bad_arm_report = self.inspect_sdk(bad_tar, bad_tar_sums, 'linux/arm64', 'failed')
        self.assertIn('ELF machine', bad_arm_report['failure'])

        # Reject missing tool or non-executable driver in cross-built archives.
        no_asm_zip, no_asm_sums, _ = self.write_disposable_sdk_archive(
            'windows/amd64', win_bin, omit='pkg/tool/windows_amd64/asm.exe'
        )
        no_asm_report = self.inspect_sdk(no_asm_zip, no_asm_sums, 'windows/amd64', 'failed')
        self.assertIn('asm.exe', no_asm_report['failure'])

        non_exec_tar, non_exec_sums, _ = self.write_disposable_sdk_archive(
            'linux/arm64', arm64_bin, non_executable='bin/gofmt'
        )
        non_exec_report = self.inspect_sdk(non_exec_tar, non_exec_sums, 'linux/arm64', 'failed')
        self.assertIn('non-executable', non_exec_report['failure'])

        # Reject ZIP symlink member during extraction.
        sym_zip = self.work / 'logos-0.1.0-windows-amd64.zip'
        with zipfile.ZipFile(sym_zip, 'w') as zf:
            sym = zipfile.ZipInfo('logos/bin/go.exe')
            sym.external_attr = (0o120777 & 0xFFFF) << 16
            zf.writestr(sym, '/bin/sh')
        sym_digest = hashlib.sha256(sym_zip.read_bytes()).hexdigest()
        sym_sums = self.work / 'SHA256SUMS-sym'
        sym_sums.write_text(f'{sym_digest}  {sym_zip.name}\n', encoding='ascii')
        sym_report = self.inspect_sdk(sym_zip, sym_sums, 'windows/amd64', 'failed')
        self.assertIn('unexpected ZIP member', sym_report['failure'])

    def test_release_acceptance_request_frozen_inputs(self) -> None:
        request_path = ROOT / 'logos-doc/validation/release-acceptance-request.json'
        payload = json.loads(request_path.read_text(encoding='utf-8'))
        self.assertIsInstance(payload, dict)
        self.assertNotIn('src_tree', payload)
        self.assertIsInstance(payload.get('scope'), str)
        self.assertTrue(payload['scope'].strip())
        frozen_inputs = payload.get('frozen_inputs')
        self.assertIsInstance(frozen_inputs, dict)
        expected_paths = {
            'src/cmd/go/testdata/script/logos_redteam_80.txt',
            'src/cmd/go/testdata/script/logos_repro.txt',
            'src/cmd/go/testdata/script/logos_eject_example.txt',
            'src/cmd/go/testdata/script/logos_lsp.txt',
            'src/cmd/go/testdata/script/logos_sum_crossarch.txt',
            'test/logos/example/order_service.lgo',
        }
        self.assertEqual(set(frozen_inputs.keys()), expected_paths)
        for rel_path, expected_sha256 in frozen_inputs.items():
            self.assertRegex(expected_sha256, r'\A[0-9a-f]{64}\Z')
            target = ROOT / rel_path
            self.assertTrue(target.is_file(), f'missing frozen input: {rel_path}')
            actual_sha256 = hashlib.sha256(target.read_bytes()).hexdigest()
            self.assertEqual(
                actual_sha256,
                expected_sha256,
                f'stale frozen_inputs sha256 for {rel_path}',
            )
