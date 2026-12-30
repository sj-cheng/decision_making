"""Experiment data locations relative to this checkout, including peer bundles."""
from pathlib import Path

CURRENT = Path(__file__).resolve().parents[2] / "current"
SERIES = Path("E系列实验输出")
CRUISE = SERIES / "e56_1000_cruise"
ROUNDS = {
    "E056/network_screen": SERIES / "e56_network_screen",
    "E056/h80": CRUISE / "h80",
    "E057/advanced": CRUISE / "h80/network_scale_trials/advanced",
    "E058": CRUISE / "h80/e58_search_positions",
    **{f"E{n:03}": CRUISE / f"e{n}" for n in range(59, 87) if n not in (71, 74, 78)},
    "E071/main": CRUISE / "e71",
    "E071/A": CRUISE / "e71_a",
    "E074/main": CRUISE / "e74",
    "E074/A": CRUISE / "e74_a",
    "E074/B": CRUISE / "e74_b",
    "E078": CRUISE / "e78_zero_comm",
}


def round_entry(name, current=CURRENT):
    """Prefer grouped data and accept a previous flat checkout without duplicating it."""
    name = Path(name)
    flat = current / name.parts[0]
    grouped = current / "experiments" / name.parts[0]
    for root in (flat, grouped):
        if root.is_symlink() and not root.exists():
            raise ValueError(f"Broken experiment link: {root}")
    if flat.exists() and grouped.exists() and not flat.samefile(grouped):
        raise ValueError(f"Conflicting experiment directories: {grouped}, {flat}")
    parent = current if flat.exists() and not grouped.exists() else current / "experiments"
    return parent / name


def round_dir(name, *, historical=False, current=CURRENT):
    """Choose one path. Preserve lexical parents where frozen or peer code needs them."""
    old = current / ROUNDS[name]
    new = round_entry(name, current)
    if new.exists() and old.exists() and not new.samefile(old):
        raise ValueError(f"Conflicting experiment directories: {new}, {old}")
    if historical:
        if new.exists() and not old.exists():
            raise FileNotFoundError(f"Restore {old} using scripts/experiment_layout.py --link")
        return old
    return new if new.exists() or not old.exists() else old


def output(name, *, historical=False, current=CURRENT):
    return round_dir(name, historical=historical, current=current) / "learned_hmcts32"


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=sorted(ROUNDS))
    parser.add_argument("--historical", action="store_true")
    args = parser.parse_args()
    locate = round_dir if args.name.startswith(("E056/", "E057/")) else output
    print(locate(args.name, historical=args.historical))
