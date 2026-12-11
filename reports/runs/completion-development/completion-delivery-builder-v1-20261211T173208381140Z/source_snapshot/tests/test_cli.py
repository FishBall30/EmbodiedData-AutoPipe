"""Subprocess contracts using original synthetic fixtures only."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/run_pipeline.py"


class PipelineCLITests(unittest.TestCase):
    def invoke(self, *arguments, cwd=None):
        return subprocess.run([sys.executable, str(SCRIPT), *map(str, arguments)],
                              cwd=cwd or ROOT, capture_output=True, timeout=30)

    def test_arbitrary_cwd_default_inputs_and_actual_report(self):
        with TemporaryDirectory() as directory:
            result = self.invoke("--output", "result", cwd=directory)
            self.assertEqual(result.returncode, 0, result.stderr.decode())
            report = json.loads(result.stdout)
            self.assertEqual(report["episode_count"], 78)
            self.assertEqual(report["original_episode_count"], 6)
            self.assertIsNone(report["ground_truth_for_original_source"])
            self.assertEqual(report["benchmark"]["splits"]["test"]["by_type"]["TIME_GAP"]["fn"], 2)
            output = Path(directory) / "result"
            self.assertEqual(len(list((output / "episodes").glob("*.json"))), 78)
            self.assertEqual(len((output / "predictions.jsonl").read_text().splitlines()), 78)
            self.assertIn("Unknown is not pass", (output / "report.html").read_text())

    def test_independent_outputs_have_identical_bytes(self):
        with TemporaryDirectory() as directory:
            one, two = Path(directory) / "one", Path(directory) / "two"
            self.assertEqual(self.invoke("--output", one).returncode, 0)
            self.assertEqual(self.invoke("--output", two).returncode, 0)
            left = {p.relative_to(one).as_posix(): p.read_bytes() for p in one.rglob("*") if p.is_file()}
            right = {p.relative_to(two).as_posix(): p.read_bytes() for p in two.rglob("*") if p.is_file()}
            self.assertEqual(left, right)

    def test_existing_output_is_preserved(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "result"
            path.mkdir()
            sentinel = path / "sentinel.txt"
            sentinel.write_text("keep me")
            result = self.invoke("--output", path)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(sentinel.read_text(), "keep me")
            self.assertFalse((path / "summary.json").exists())

    def test_bad_config_never_produces_success_output(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for raw in ("{", "{}", '{"gap_factor":true,"alignment_tolerance_s":0.002}',
                        '{"gap_factor":1.5,"alignment_tolerance_s":0.002,"silent_override":1}'):
                with self.subTest(raw=raw):
                    config = root / "config.json"
                    config.write_text(raw)
                    result = self.invoke("--config", config, "--output", root / "output")
                    self.assertNotEqual(result.returncode, 0)
                    self.assertFalse((root / "output").exists())

    def test_source_output_cannot_escape_ignored_storage(self):
        with TemporaryDirectory() as directory:
            for path in (Path(directory) / "outside", ROOT / "reports/forbidden-source"):
                with self.subTest(path=str(path)):
                    result = self.invoke("--mode", "source", "--output", path)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertFalse(path.exists())

    def test_synthetic_mode_cannot_relabel_external_inputs(self):
        with TemporaryDirectory() as directory:
            result = self.invoke("--mode", "synthetic", "--data-dir", directory,
                                 "--output", Path(directory) / "output")
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse((Path(directory) / "output").exists())


if __name__ == "__main__":
    unittest.main()
