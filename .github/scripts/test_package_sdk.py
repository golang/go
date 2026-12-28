import runpy
import tempfile
import unittest
from pathlib import Path

sdk = runpy.run_path(str(Path(__file__).with_name("package-sdk.py")))


class LocalReleaseOutputTest(unittest.TestCase):
    def setUp(self) -> None:
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name).resolve()
        self.repo = self.root / "source"
        self.repo.mkdir()

    def test_refuses_checkout_overlap_before_running_git(self) -> None:
        alias = self.root / "alias"
        alias.symlink_to(self.repo, target_is_directory=True)
        marker = self.repo / "keep"
        marker.write_bytes(b"original")
        for path in (self.repo / "dist", self.repo, self.root, alias / "out"):
            with self.subTest(output=path):
                with self.assertRaisesRegex(SystemExit, "outside the checkout"):
                    sdk["release_local"](self.repo, path, "0.2.0", "local", "", None, True)
                self.assertEqual(marker.read_bytes(), b"original")
        self.assertEqual(list(self.repo.iterdir()), [marker])

    def test_does_not_remove_earlier_build_or_unrelated_files(self) -> None:
        output = self.root / "previous"
        output.mkdir()
        receipt = output / "SHA256SUMS"
        receipt.write_bytes(b"previous release")
        for path in (output, receipt):
            with self.subTest(output=path):
                with self.assertRaisesRegex(SystemExit, "new or empty"):
                    sdk["release_local"](self.repo, path, "0.2.0", "local", "", None, True)
                self.assertEqual(receipt.read_bytes(), b"previous release")

    def test_distinct_sibling_and_default_destinations_are_allowed(self) -> None:
        empty = self.root / "source-archives"
        empty.mkdir()
        for requested in (None, empty, self.root / "build"):
            with self.subTest(output=requested):
                output = sdk["local_release_output"](self.repo, requested, "0.2.0")
                self.assertFalse(output.is_relative_to(self.repo))
                self.assertFalse(self.repo.is_relative_to(output))
                self.assertEqual(output, requested or self.root / "logos-dist-v0.2.0")
                self.assertEqual(output.exists(), requested == empty)


if __name__ == "__main__":
    unittest.main()
