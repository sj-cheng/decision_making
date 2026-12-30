"""Exercise path resolution using empty fixtures, without importing experiment code."""
import ast
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from experiment_layout import connect, locations, plan
from experiment_paths import CRUISE, output, round_entry
from E087.locations import BODY, model_path


class ExperimentLayoutTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.checkout = Path(temp.name) / "实验 checkout"
        self.current = self.checkout / "current"

    def test_old_only(self):
        for _, old in locations():
            (self.current / old).mkdir(parents=True, exist_ok=True)
        connect(plan(self.current))
        for new, old in locations():
            self.assertTrue((self.current / new).samefile(self.current / old))
        self.assertEqual(plan(self.current), [])

    def test_restored_by_round(self):
        for new, old in locations():
            # Snapshots must still see sibling parallelN folders after resolve().
            dest = old if new.as_posix() in ("experiments/E087/P07", "experiments/E087/P08") else new
            (self.current / dest).mkdir(parents=True, exist_ok=True)
        connect(plan(self.current))
        self.assertEqual(plan(self.current), [])
        for new, old in locations():
            self.assertTrue((self.current / new).samefile(self.current / old))
        self.assertTrue((self.current / "experiments/E087/P08").samefile(self.current / BODY / "parallel8"))
        self.assertEqual(output("E074/A", current=self.current),
                         self.current / "experiments/E074/A/learned_hmcts32")
        for key, sibling in [("E066", "e68"), ("E074/A", "e74_b"), ("E077", "e79"), ("E086", "e87")]:
            parent = output(key, historical=True, current=self.current).parents[1]
            self.assertEqual(parent / sibling, self.current / CRUISE / sibling)

    def test_partial_restore_and_conflicts(self):
        self.assertEqual(plan(self.current), [])
        new = self.current / "E074/A"
        old = self.current / CRUISE / "e74_a"
        new.mkdir(parents=True)
        old.parent.mkdir(parents=True)
        self.assertEqual(plan(self.current), [(old, new)])
        old.symlink_to("missing")
        with self.assertRaises(ValueError):
            plan(self.current)
        old.unlink()
        old.mkdir()
        with self.assertRaises(ValueError):
            plan(self.current)
        with self.assertRaises(ValueError):
            output("E074/A", current=self.current)

    def test_h80_restored_with_nested_links(self):
        h80 = self.current / "E056/h80"
        (h80 / "network_scale_trials").mkdir(parents=True)
        (self.current / "E057/advanced").mkdir(parents=True)
        (self.current / "E058").mkdir()
        (h80 / "network_scale_trials/advanced").symlink_to("../../../E057/advanced")
        (h80 / "e58_search_positions").symlink_to("../../E058")
        old = self.current / CRUISE / "h80"
        self.assertEqual(plan(self.current), [(old, h80)])
        connect(plan(self.current))
        self.assertTrue((old / "e58_search_positions").samefile(self.current / "E058"))
        self.assertEqual(plan(self.current), [])

    def test_grouped_and_flat_rounds(self):
        grouped = self.current / "experiments/E080"
        flat = self.current / "E080"
        self.assertEqual(round_entry("E080", self.current), grouped)
        flat.mkdir(parents=True)
        self.assertEqual(output("E080", current=self.current), flat / "learned_hmcts32")
        grouped.mkdir(parents=True)
        with self.assertRaises(ValueError):
            plan(self.current)
        with self.assertRaises(ValueError):
            output("E080", current=self.current)

    def test_snapshot_root(self):
        (self.current / "experiments/E087/P08").mkdir(parents=True)
        with self.assertRaises(ValueError):
            plan(self.current)

    def test_existing_file_not_overwritten(self):
        source = self.current / "E060"
        source.mkdir(parents=True)
        link = self.current / "parent" / "link"
        taken = self.current / "taken"
        taken.write_text("keep")
        with self.assertRaises(FileExistsError):
            connect([(link, source), (taken, source)])
        self.assertFalse(link.is_symlink())
        self.assertEqual(taken.read_text(), "keep")

    def test_source_and_frozen_paths(self):
        (self.current / BODY / "parallel8").mkdir(parents=True)
        (self.current / "experiments/E087/P05").mkdir(parents=True)
        args = ("P08", "20261230_1410", "V2")
        self.assertEqual(model_path(*args, current=self.current),
                         self.current / "experiments/E087/P05/value/fit/771/model.pt")
        self.assertEqual(model_path(*args, current=self.current, frozen=True),
                         self.current / BODY / "parallel8/runs/20261230_1410/inputs/V2.pt")
        with self.assertRaises(KeyError):
            model_path("P08", "missing", "V2", current=self.current)

    def test_e87_cli_preserves_historical_peer_path(self):
        for name in ("code/legacy_runs/experiment_paths.py", "experiments/E087/locations.py"):
            dest = self.checkout / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, dest)
        paths = self.checkout / "experiments/E087/locations.py"
        cmd = [sys.executable, str(paths), "rebuild"]
        new = self.current / "experiments/E087/rebuild"
        old = self.current / BODY / "rebuild_5hz_v1"
        new.mkdir(parents=True)
        connect(plan(self.current))
        for flags, expected in [([], new), (["--historical"], old)]:
            result = subprocess.check_output(cmd + flags, cwd=self.checkout.parent, text=True)
            self.assertEqual(Path(result.strip()), expected)
        self.assertTrue(new.samefile(old))

    def test_historic_script_paths(self):
        old = ROOT / "code/e56"
        runtime = ROOT / "code/legacy_runs"
        self.assertEqual(old.readlink(), Path("legacy_runs"))
        self.assertTrue(old.samefile(runtime))
        for script in runtime.iterdir():
            if script.is_symlink():
                self.assertFalse(script.readlink().is_absolute(), script)
                self.assertTrue(script.resolve(strict=True).is_relative_to(ROOT / "experiments"), script)
        for target in ("E056/run_1000_cruise.py", "E080/e80_run.sh", "E085/e85_sample.cu",
                       "E087/P04/e87_p4.sh", "E087/P05/e87_p5.sh"):
            source = ROOT / "experiments" / target
            self.assertTrue((old / source.name).samefile(source), target)

    def test_e80_sources_include_external_import_targets(self):
        code = ROOT / "code/legacy_runs"
        tree = ast.parse((code / "e80_peer.py").read_text())
        sources = next(ast.literal_eval(node.value) for node in ast.walk(tree)
                       if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                       and node.targets[0].id == "peer_sources")
        self.assertEqual(len(set(sources)), len(sources))
        for name in sources:
            self.assertTrue((ROOT / name).is_file(), name)
        for script in code.iterdir():
            if script.is_symlink() and not script.resolve().is_relative_to(ROOT / "code"):
                self.assertIn(str(script.resolve().relative_to(ROOT)), sources)
        for name in ("e80_common", "e80_sim", "e80_d", "e80_b", "e80_c", "e80_gpu"):
            self.assertIn(f"experiments/E080/{name}.py", sources)

    def test_cli_from_unrelated_directory(self):
        for name in ("scripts/experiment_layout.py", "code/legacy_runs/experiment_paths.py",
                     "experiments/E087/locations.py"):
            dest = self.checkout / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, dest)
        new = self.current / "E071/A"
        new.mkdir(parents=True)
        old = self.current / CRUISE / "e71_a"
        cmd = [sys.executable, str(self.checkout / "scripts/experiment_layout.py")]
        subprocess.run(cmd, cwd=self.checkout.parent, capture_output=True, check=True)
        self.assertFalse(old.exists())
        subprocess.run(cmd + ["--link"], cwd=self.checkout.parent, capture_output=True, check=True)
        self.assertTrue(old.samefile(new))
        self.assertFalse(old.readlink().is_absolute())


if __name__ == "__main__":
    unittest.main()
