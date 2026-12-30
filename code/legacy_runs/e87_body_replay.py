"""Audit saved 100 Hz runs without the actors. Build a self-contained local replay."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import repo_paths  # Installs E49 and its original environment.
from e49_rules import capture_pairs
from e87_body_motion import ACCEL, BUFFER, HZ, NAMES, PAIRS, SPEED, clearance, verify
from solvers.disc_geometry import RADIUS, WALL


def load_run(folder):
    run = json.loads((folder/'run.json').read_text())
    summary = run['summary']
    with np.load(folder/'motion.npz', allow_pickle=False) as archive:
        history, boxes = archive['history'], archive['boxes']
        stops = [archive['stop_'+i] for i in NAMES]
    if (tuple(summary['vehicle_order']) != NAMES or summary['hz'] != HZ
            or summary['radius'] != RADIUS or summary['buffer'] != BUFFER
            or len(run['logs']) != summary['cycles']
            or history.shape != (1 + summary['cycles'] * HZ, 4, 3, 2)
            or not np.isfinite(history).all()
            or hashlib.sha256(boxes.astype('<f8').tobytes()).hexdigest() != summary['map_hash']):
        raise ValueError('inconsistent body trace')
    verify(stops, boxes)
    for i, stop in enumerate(stops):
        np.testing.assert_allclose(history[-1, i], stop[0], rtol=0, atol=1e-8)
    gaps = clearance([history[:, i] for i in range(4)], boxes)
    for group, values in gaps.items():
        for name, value in values.items():
            np.testing.assert_allclose(summary['gaps'][group][name], value, rtol=0, atol=1e-8)
            if value < BUFFER:
                raise ValueError(f'{name} below minimum clearance')
    # Check first differences too, so a teleport or a derivative reset cannot
    # pass the audit merely by storing speeds or accelerations inside the caps.
    for k, limits in ((1, np.asarray(SPEED)), (2, ACCEL)):
        for measured in (history[:, :, k], np.diff(history[:, :, k-1], axis=0) * HZ):
            if np.any(np.linalg.norm(measured, axis=2) > limits + 1e-7):
                raise ValueError('kinematic limit exceeded')
    p = history[:, :, 0]
    live = np.ones(2, dtype=bool)
    events = []
    for tick, frame in enumerate(p):
        if not live.any():
            break
        for a, b in capture_pairs(frame[2:], frame[:2], (True, True), live, boxes):
            live[b] = False
            events.append((tick, a, b))
    record = [(round(ev['time']*HZ), ev['pursuer'], ev['evader']) for ev in summary['events']]
    if events != record:
        raise ValueError(f'capture mismatch, replay {events}, log {record}')
    for tick, _, b in events:
        # One outstanding prefix plus at most two seconds of braking.
        rest = ((tick + HZ - 1)//HZ + 2)*HZ
        if rest < len(p):
            np.testing.assert_allclose(history[rest:, b, 1:], 0., atol=1e-8)
            np.testing.assert_allclose(p[rest:, b] - p[rest, b], 0., atol=1e-8)
    # Independent conservative check. A nonpositive lower bound alone is
    # inconclusive. The segment checks above still apply in that case.
    distances = np.stack([np.linalg.norm(p[:, i]-p[:, j], axis=1) for i, j in PAIRS], axis=1)
    stat = WALL - np.abs(p).max(axis=2)
    for box in boxes:
        delta = np.maximum(0., np.maximum(box[:, 0] - p, p - box[:, 1]))
        stat = np.minimum(stat, np.linalg.norm(delta, axis=2))
    # Use actual per-interval speeds and the acceleration bound, including
    # slow departures from a very close (but legal) start.
    speeds = np.linalg.norm(history[:, :, 1], axis=2)
    drift = speeds/(2*HZ) + ACCEL/(8*HZ**2)
    pair_drift = np.stack([drift[:, i]+drift[:, j] for i, j in PAIRS], axis=1)
    lower = min(float((distances - pair_drift).min()) - 2*RADIUS,
                float((stat - drift).min()) - RADIUS)
    print(f"{summary['case']}  {len(p)} frames  {events}  "
          f"speed-bound clearance lower estimate {lower:.5f} m")
    return dict(summary=summary, boxes=boxes.tolist(), frames=p.round(6).tolist(),
                closest=int(distances.min(axis=1).argmin()), tight=int(stat.min(axis=1).argmin()),
                vetoes=[row['cycle'] for row in run['logs'] if row['vetoed']])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+', type=Path)
    parser.add_argument('--html', type=Path)
    args = parser.parse_args()
    data = [load_run(path) for path in args.runs]
    if args.html:
        template = Path(__file__).with_suffix('.html').read_text()
        encoded = json.dumps(data, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
        with args.html.open('x') as f:
            f.write(template.replace('/* RUNS */[]', encoded))


if __name__ == '__main__':
    main()
