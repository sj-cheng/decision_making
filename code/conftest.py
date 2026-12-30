import repo_paths
repo_paths.install()

# This manual CUDA entry point starts training at import time.
collect_ignore = ["e56", "legacy_runs/e87_p6_fit_test.py"]
