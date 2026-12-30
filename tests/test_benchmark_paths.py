"""Exercise the launchers in a disposable checkout without running simulations."""
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest


SCRIPTS = Path(__file__).resolve().parents[1] / "code" / "benchmarks"


class BenchmarkPaths(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cwd = Path(tmp.name).resolve()
        self.root = self.cwd / "test checkout"
        self.bin = self.root / "code" / "benchmarks"
        self.bin.mkdir(parents=True)
        self.python = self.cwd / "fake python"
        self.python.write_text(
            '#!/bin/bash\nset -eu\n'
            'test -f "$1"\n'
            'while (( $# > 1 )); do\n'
            '  case "$1" in --output|--mappo-checkpoint) echo "$1 $(realpath -m -- "$2")";; esac\n'
            '  shift\n'
            'done\n'
        )
        self.python.chmod(0o700)
        (self.bin / "benchmark_baselines.py").touch()

    def run_script(self, name, *args, **options):
        script = shutil.copy2(SCRIPTS / name, self.bin)
        env = dict(PATH=os.environ["PATH"], HOME=str(self.cwd), BUDGETS="200",
                   PYTHON_BIN=str(self.python), PYTHON=str(self.python), **options)
        result = subprocess.run(["bash", script, *args], cwd=self.cwd, env=env,
                                check=True, text=True, stdout=subprocess.PIPE)
        self.assertFalse((self.bin / "current").exists())
        self.assertFalse((self.root / "code" / "current").exists())
        self.assertFalse((self.cwd / "current").exists())
        return [line for line in result.stdout.splitlines() if line.startswith("--")]

    def test_budget_sweep(self):
        for output in (Path("current/benchmarks/pilot"), self.cwd / "explicit path"):
            with self.subTest(output=output):
                rows = self.run_script("run_matched_budget_sweep.sh",
                                       ROOT_DIR=self.root.name, OUTPUT_ROOT=str(output))
                dest = self.root / output
                self.assertTrue(dest.is_dir())
                self.assertEqual(rows, [f"--output {dest}/B200_{side}_{method}"
                                        for side in ("pursuit", "evasion")
                                        for method in ("SO", "SL")])

    def test_round_robin(self):
        rows = self.run_script("run_benchmark_v4.sh")
        self.assertEqual(rows, [
            f"--mappo-checkpoint {self.root}/current/baselines/mappo_ego_50k.pt",
            f"--output {self.root}/current/benchmarks/final_benchmark_v6",
        ])

    def test_obstacle_override(self):
        rows = self.run_script("run_benchmark_obstacles.sh", "--output",
                               "current/benchmarks/custom run")
        self.assertEqual(rows, [
            f"--mappo-checkpoint {self.root}/current/baselines/mappo_50k_v4.pt",
            f"--output {self.root}/current/benchmarks/obstacles_two_v1",
            f"--output {self.root}/current/benchmarks/custom run",
        ])


if __name__ == "__main__":
    unittest.main()
