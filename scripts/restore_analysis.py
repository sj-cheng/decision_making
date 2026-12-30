"""Restore archived analysis sources next to their inputs, without running them."""
import argparse
from pathlib import Path

from experiment_layout import CURRENT, ROOT, STAGES
from experiment_paths import output
from E087.locations import stage

# Source folder and destination relative to the existing run's data directory.
FOLDERS = {
    "E081": ("E081/audit", "audit"),
    "E084": ("E084/analysis_dec20", "analysis_dec20"),
    "E086": ("E086/analysis_1227", "analysis_1227"),
    "point": ("E087/point/analysis_1228", "analysis_1228"),
    **{name: (f"E087/{name}/analysis", "analysis") for name in ("P03", "P04", "P05")},
}


def copies(name, current=CURRENT):
    source, subdir = FOLDERS[name]
    source = ROOT / "experiments" / source
    base = stage(name, current) if name in STAGES else output(name, current=current)
    if not base.is_dir():
        raise FileNotFoundError(f"Restore the data directory first: {base}")
    base = base.resolve()
    # These scripts resolve __file__ and expect parallel3/4/5 as physical siblings.
    if name in ("P03", "P04", "P05") and base != current.resolve() / STAGES[name]:
        raise ValueError(f"Restore {name} at {current / STAGES[name]} before copying scripts")
    for src in sorted(source.rglob("*")):
        if src.suffix != ".py" and src.name != "template.html":
            continue
        dest = base / subdir / src.relative_to(source)
        if dest.resolve() != dest:
            raise ValueError(f"Refusing a redirected analysis path: {dest}")
        if dest.exists():
            if dest.read_bytes() != src.read_bytes():
                raise FileExistsError(f"Local version differs: {dest}")
        else:
            yield src, dest


def restore(names, *, apply=False, current=CURRENT):
    # Check all requested destinations before creating the first file.
    missing = [pair for name in dict.fromkeys(names) for pair in copies(name, current)]
    for src, dest in missing:
        print(f"{src.relative_to(ROOT)} -> {dest}")
        if apply:
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as stream:
                stream.write(src.read_bytes())
    return len(missing)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+", choices=sorted(FOLDERS))
    parser.add_argument("--apply", action="store_true", help="copy missing files only")
    args = parser.parse_args()
    try:
        count = restore(args.names, apply=args.apply)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"{'Copied' if args.apply else 'Would copy'} {count} files")
