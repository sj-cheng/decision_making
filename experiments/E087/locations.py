"""Local E87 stage paths. Snapshot code keeps its own historical layout."""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))
from experiment_paths import CURRENT, CRUISE, ROUNDS, round_dir, round_entry

LEGACY = CRUISE / "e87"
BODY = LEGACY / "body_r030"
STAGES = {
    "point": LEGACY / "learned_hmcts32",
    "p1_sources": LEGACY / "p1_sources",
    "B2/models": BODY / "models",
    "B2/evaluation": BODY / "B2_600_v2",
    "B2/validation": BODY / "validation",
    "P00": BODY / "P0_screen_v1",
    "P01": BODY / "followup_v1",
    "full_tune": BODY / "full_tune_v1",
    "joint_teacher": BODY / "joint5000_v1",
    "rebuild_trial": BODY / "rebuild_v1",
    "rebuild": BODY / "rebuild_5hz_v1",
    **{f"P{n:02}": BODY / f"parallel{n}" for n in range(3, 9)},
}


def stage(name, current=CURRENT, *, historical=False):
    """Use the numbered entry or the original producer path on older machines."""
    old = current / STAGES[name]
    new = round_entry(Path("E087") / name, current)
    if new.exists() and old.exists() and not new.samefile(old):
        raise ValueError(f"Conflicting E87 paths: {new}, {old}")
    if historical:
        if new.exists() and not old.exists():
            raise FileNotFoundError(f"Restore {old} using scripts/experiment_layout.py --link")
        return old
    return new if new.exists() else old


def model_path(phase, run, name, *, frozen=False, current=CURRENT):
    """Locate a registered source or an exact run copy. Never substitute one for the other."""
    with Path(__file__).with_name("models.tsv").open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            if (row["phase"], row["run"], row["name"]) != (phase, run, name):
                continue
            if frozen:
                return stage(phase, current) / "runs" / run / row["run_relative_path"]
            source = Path(row["source"]).relative_to("current")
            if source.parts[0] == "experiments":
                source = source.relative_to("experiments")
            if source.parts[0] != "E087":
                for key in ROUNDS:
                    if source.is_relative_to(key):
                        return round_dir(key, current=current) / source.relative_to(key)
                raise ValueError(f"Unknown source experiment: {source}")
            path = source.relative_to("E087")
            for key in STAGES:
                if path.is_relative_to(key):
                    return stage(key, current) / path.relative_to(key)
            raise ValueError(f"Unknown source stage: {source}")
    raise KeyError((phase, run, name))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase")
    parser.add_argument("run", nargs="?", help="exact run ID")
    parser.add_argument("model", nargs="?", help="name in models.tsv")
    parser.add_argument("--frozen", action="store_true", help="select the file inside this run")
    parser.add_argument("--historical", action="store_true", help="print a stage path for legacy and remote callers")
    args = parser.parse_args()
    try:
        if args.run is None and not args.frozen:
            print(stage(args.phase, historical=args.historical))
            sys.exit(0)
        if args.run is None or args.model is None or args.historical:
            parser.error("Specify a stage alone or a stage, run ID and model name.")
        path = model_path(args.phase, args.run, args.model, frozen=args.frozen)
    except (KeyError, ValueError) as error:
        parser.error(str(error))
    if not path.is_file():
        parser.error(f"Missing local file: {path}")
    print(path)
