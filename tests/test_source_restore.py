"""File-only checks for archived scripts. Do not import or run experiment code."""
import contextlib
from importlib.machinery import PathFinder
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from experiment_layout import STAGES
from restore_analysis import restore
from restore_e87_sources import LAUNCH, TITAN, sources, write_tree


class RestoreTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "工作副本"
        self.current = self.root / "current"
        self.p3 = self.current / STAGES["P03"]
        self.p3.mkdir(parents=True)
        quiet = contextlib.redirect_stdout(io.StringIO())
        self.enterContext(quiet)

    def test_analysis_preview_then_restore(self):
        for phase in ("P04", "P05"):
            (self.current / STAGES[phase]).mkdir()
        args = ["P03", "P04", "P05"]
        self.assertEqual(restore(args, current=self.current), 19)
        self.assertFalse((self.p3 / "analysis").exists())
        self.assertEqual(restore(args, current=self.current, apply=True), 19)
        self.assertEqual(restore(args, current=self.current, apply=True), 0)
        p5 = self.current / STAGES["P05"] / "analysis"
        self.assertIn("__CASES__", (p5 / "template.html").read_text())
        self.assertEqual(p5.parents[6], self.root)

    def test_conflict_prevents_partial_write(self):
        p4 = self.current / STAGES["P04"] / "analysis"
        p4.mkdir(parents=True)
        existing = p4 / "paired.py"
        existing.write_text("local edit")
        with self.assertRaises(FileExistsError):
            restore(["P03", "P04"], current=self.current, apply=True)
        self.assertFalse((self.p3 / "analysis").exists())
        self.assertEqual(existing.read_text(), "local edit")

    def test_refuse_redirected_analysis(self):
        (self.p3 / "analysis").symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(ValueError):
            restore(["P03"], current=self.current, apply=True)

    def test_titan_paths_and_no_merge(self):
        snapshot = {Path("experiments/E087/P07/runner.py"): b""}
        post = {name: b"" for name in TITAN | {"split_collect.py"}}
        run = self.root / "parallel8/runs/20261230_1410"
        write_tree(run, snapshot, post, titan=True)
        for name in TITAN:
            self.assertEqual((run / LAUNCH / name).resolve(strict=True).parents[4], run)
        self.assertTrue((run / LAUNCH.parent / "P07/runner.py").is_file())
        spec = PathFinder.find_spec("baselines", [str(run / "post")])
        self.assertEqual(Path(spec.origin).resolve(), run / LAUNCH / "baselines.py")
        self.assertTrue(Path(spec.origin).with_name("probe_curve.py").is_file())
        self.assertFalse((run / "snapshot/experiments/E087/P08/baselines.py").exists())
        with self.assertRaises(FileExistsError):
            write_tree(run, snapshot, post)

    def test_git_restore(self):
        for phase, counts in (("P07", (878, 2)), ("P08", (881, 17))):
            snapshot, post = sources(phase)
            self.assertEqual((len(snapshot), len(post)), counts)
        plan = self.root / "plan.json"
        plan.write_text(json.dumps({"files": {}}))
        with self.assertRaises(ValueError):
            sources("P08", plan)


if __name__ == "__main__":
    unittest.main()
