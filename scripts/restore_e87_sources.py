"""Rebuild the December 30 P07/P08 project scripts from Git. No experiment imports."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tarfile

REPO = Path(__file__).resolve().parents[1]
BASE = "1324684091a90a7353eab0b07519445a6dee13ff"
LATER = "443e9a7a14109573148b2878fdb210776bcf3b98"
# SHA-256 of the sorted project script map in each original meta/plan.json.
DIGESTS = {
    "P07": "5e89c2ffc0ebfe1eb01d6259d12c276e3d1ad4f89e210e7a7d264218c6812c36",
    "P08": "41e55027a2fee0653e434ce98ff56b9ebc8f3846dd55a91f35ce11d5daf7cdb0",
}
P08_INITIAL = {"communication.py", "run.sh", "schedule_p08.py"}
TITAN = {"titan.sh", "baselines.py", "probe.py", "probe_curve.py"}
LAUNCH = Path("launch/experiments/E087/P08")


def archive(revision, *paths):
    tar = subprocess.check_output(
        ["git", "archive", "--format=tar", revision, "--", *paths], cwd=REPO
    )
    with tarfile.open(fileobj=io.BytesIO(tar)) as stream:
        for entry in stream:
            path = Path(entry.name)
            if entry.isfile() and path.suffix in (".py", ".sh"):
                if path.is_absolute() or ".." in path.parts:
                    raise ValueError(f"Unexpected Git archive path: {path}")
                yield path, stream.extractfile(entry).read()


def sources(phase, plan=None):
    snapshot = {path: data for path, data in archive(BASE, "code", "experiments")
                if path.suffix == ".py" or path == Path("experiments/E087/P07/run.sh")}
    post = {}
    for path, data in archive(LATER, f"experiments/E087/{phase}"):
        if phase == "P07":
            if path.name in {"review.py", "relay.py"}:
                post[path.name] = data
        elif path.name in P08_INITIAL:
            snapshot[path] = data
        else:
            post[path.name] = data
    hashes = {p.as_posix(): hashlib.sha256(b).hexdigest() for p, b in snapshot.items()}
    if hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest() != DIGESTS[phase]:
        raise ValueError(f"Git sources differ from the archived {phase} script manifest")
    if plan is not None:
        files = json.loads(plan.read_bytes())["files"]
        expected = {key.removeprefix("snapshot/"): value for key, value in files.items()
                    if key.startswith(("snapshot/code/", "snapshot/experiments/"))
                    and key.endswith((".py", ".sh"))}
        if expected != hashes:
            raise ValueError(f"Provided plan does not match {phase}: {plan}")
    return snapshot, post


def write_tree(dest, snapshot, post, titan=False):
    # Create a new root exclusively, never merge files into an existing run.
    dest.mkdir(parents=True, exist_ok=False)
    files = {Path("snapshot") / path: data for path, data in snapshot.items()}
    for name, data in post.items():
        folder = LAUNCH if titan and name in TITAN else Path("post")
        files[folder / name] = data
    for path, data in files.items():
        target = dest / path
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(data)
        if target.suffix == ".sh":
            target.chmod(0o755)
    if titan:
        # Keep extra files outside snapshot/. titan.sh imports the P07 sibling.
        p07 = dest / "snapshot/experiments/E087/P07"
        sibling = dest / LAUNCH.parent / "P07"
        sibling.symlink_to(os.path.relpath(p07, sibling.parent), target_is_directory=True)
        # split_collect imports from post/. baselines resolves its real location
        # to find the run and also reads both probes next to its import path.
        for name in sorted(TITAN - {"titan.sh"}):
            alias = dest / "post" / name
            alias.symlink_to(os.path.relpath(dest / LAUNCH / name, alias.parent))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=DIGESTS)
    parser.add_argument("--plan", type=Path, help="also compare the supplied meta/plan.json")
    parser.add_argument("--output", type=Path, help="new directory only, omit for verification only")
    parser.add_argument("--titan", action="store_true", help="P08 Titan launch layout")
    args = parser.parse_args()
    if args.titan and args.phase != "P08":
        parser.error("--titan only applies to P08")
    try:
        snapshot, post = sources(args.phase, args.plan)
        if args.output:
            write_tree(args.output, snapshot, post, args.titan)
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    print(f"{args.phase}: {len(snapshot)} verified snapshot scripts, {len(post)} later scripts")
    print(args.output or "Verification only. No files written.")


if __name__ == "__main__":
    main()
