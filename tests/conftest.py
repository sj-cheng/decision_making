"""Resolve the same experiment imports as the original code/tests suite."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import repo_paths

repo_paths.install()
