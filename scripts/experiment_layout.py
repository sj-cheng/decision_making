"""Reconnect existing E056–E087 data after a local restore. Never move data."""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "code/legacy_runs")]
from experiment_paths import CRUISE, ROUNDS, round_entry
from E087.locations import CURRENT, STAGES


def locations():
    """Return (experiment path, historical path), both relative to current/."""
    for name, old in ROUNDS.items():
        yield Path("experiments") / name, old
    for name in ("cases", "results", "manifest.json", "new_nar_old_value.pt", "run.log"):
        yield Path("experiments/E056/cruise") / name, CRUISE / name
    for name, old in STAGES.items():
        yield Path("experiments/E087") / name, old


def plan(current):
    """Only connect a real source to an unoccupied path. Reject split copies."""
    links = []
    h80 = ROUNDS["E056/h80"]
    h80_entry = round_entry("E056/h80", current)
    for new, old in locations():
        a, b = current / new, current / old
        if new.parts[0] == "experiments":
            a = round_entry(new.relative_to("experiments"), current)
        # A restored H80 may already contain the E57/E58 links. Inspect them
        # before the parent alias is created to avoid scheduling them twice.
        if h80 in old.parents and not (current / h80).exists() and h80_entry.is_dir():
            b = h80_entry / old.relative_to(h80)
        # The launchers use __file__.resolve() and walk up to parallel3/4/7.
        if new.as_posix() in ("experiments/E087/P07", "experiments/E087/P08") and a.exists() and not a.is_symlink():
            raise ValueError(f"冻结快照依赖相邻目录，请按原层级恢复到 {b}")
        if any(p.is_symlink() and not p.exists() for p in (a, b)):
            raise ValueError(f"失效链接，请先检查 {a} 和 {b}")
        if a.exists() and b.exists():
            if not a.samefile(b):
                raise ValueError(f"两处已有不同文件，请先检查 {a} 和 {b}")
        elif a.exists():
            links.append((b, a))
        elif b.exists():
            links.append((a, b))
    return links


def connect(links):
    created = []
    try:
        for link, target in links:
            link.parent.mkdir(parents=True, exist_ok=True)
            # H80 may itself be a link when restoring the E57/E58 subdirectories.
            relative = os.path.relpath(target.resolve(strict=True), link.parent.resolve())
            link.symlink_to(relative)
            created.append((link, relative))
            if not link.samefile(target):
                raise OSError(f"无法连接 {link} 和 {target}")
    except OSError:
        for link, relative in reversed(created):
            if link.is_symlink() and os.readlink(link) == relative:
                link.unlink()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="显示所有实验入口和历史位置")
    mode.add_argument("--link", action="store_true", help="创建缺少的相对链接，默认只预览")
    args = parser.parse_args()
    if args.list:
        for new, old in sorted(locations()):
            print(f"{new}\t{old}")
        return
    try:
        links = plan(CURRENT)
    except ValueError as error:
        parser.error(str(error))
    for link, target in links:
        print(f"{link.relative_to(CURRENT)} -> {target.relative_to(CURRENT)}")
    if args.link:
        connect(links)
    print(f"{'已创建' if args.link else '待创建'} {len(links)} 个链接。两边都未恢复的项目跳过。")


if __name__ == "__main__":
    main()
