"""Replay local observations from existing TITAN tracks. No opponents or new rollouts."""
import json
import multiprocessing as mp
from collections import defaultdict
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
sys.path.insert(0, str(Path.cwd()))
import e87_ext_validation as ev
from e87_p1.evaluation import _cars
from e87_ext_roll import ROOT, read, sim


def check(path):
    data = read(path)
    s = data['summary']
    with np.load(path.with_name('motion.npz')) as a:
        h, boxes = a['history'], a['boxes']
    case = dict(seed=s['case_seed'])
    arm, seed = s['arm'], s['seed']
    car = _cars(sim, ev.method(arm), seed)
    cars = [car(i, case, None) for i in range(2)]
    link = sim.Experiment('B2', {c.i:c.planner for c in cars}, case, seed)
    active = np.ones(2, bool)
    count, changed, maximum = 0, 0, 0.
    for t, log in enumerate(data['logs']):
        link.deliver(t)
        chunk = h[100*t:100*t+101]
        poses = chunk[0,:,0]
        obs, plans = {}, {}
        for i, c in enumerate(cars):
            obs[i], _ = c.observe(t, chunk[0,i+2], poses[:2], active, boxes, link.receive(i,t))
            plans[i], _, info = c.propose(obs[i], sim.sensed_cars(i+2, poses, boxes))
            original = log['local']['P'+str(i)]
            delta = np.linalg.norm(plans[i].endpoint-original['requested'])
            maximum = max(maximum, float(delta))
            count += 1
            changed += int(delta>1.e-8 or any(info[k]!=original[k] for k in
                           ('camera','choice','rejected','through','duration','detections')))
        events = [e for e in s['events'] if round(100*e['time'])-e['sample']==100*t]
        link.advance(t, chunk[:,2:,0], chunk[:,:2,0], active.copy(), events, obs, plans,
                     [c.tracker for c in cars], [c.belief for c in cars],
                     [c.local_map for c in cars], boxes, sim.RAYS)
        for e in events:
            active[e['evader']] = False
            cars[e['pursuer']].belief.capture(e['evader'])
        for i, c in enumerate(cars):
            c.executed(chunk[:, i+2, 0])
    link.check(len(data['logs']))
    return arm, s['revision'], count, changed, maximum


if __name__ == '__main__':
    files = sorted((ROOT/'validation/A7'/ev.PROTOCOL).glob('pi*/*/run.json'))
    assert len(files) == 150
    result = defaultdict(lambda:dict(games=0,car_steps=0,different=0,max_error_m=0.))
    with patch.object(ev.b2.lidar,'raycast_lidar',ev.b2.fast_scan), mp.get_context('fork').Pool(8) as pool:
        for arm, rev, n, changed, maximum in pool.imap_unordered(check, files):
            row = result[arm+'_'+rev[:8]]
            row['games'] += 1
            row['car_steps'] += n
            row['different'] += changed
            row['max_error_m'] = max(row['max_error_m'], maximum)
    print(json.dumps(result, sort_keys=True, indent=2))
