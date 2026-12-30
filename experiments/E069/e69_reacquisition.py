"""E69: local camera viewpoint planning and dynamics-conditioned action proposals."""
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
import argparse
import os
import sys
import subprocess
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

import e68_belief as prev
from e59_imitation import FEATURES
from e59_search import paired, save, read

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "experiments/E060"))

from e60_motion import SPEED, ACC, LocalSnapshot, evaluate_minco_endpoint
from solvers.e50_distributed_runtime import LocalPlan

from experiment_paths import output as experiment_output

OUT = experiment_output("E069")
PLANNERS = ('cv', 'forecast', 'cv_view', 'forecast_view')
STUDENTS = ('reachable_first', 'reachable_checked')
CASES = prev.OUT / 'cases.json'


def within_view(origin, heading, targets, boxes, yaw_range):
    delta = targets - origin
    angle = np.arctan2(delta[:, 1], delta[:, 0]) - heading
    angle = np.arctan2(np.sin(angle), np.cos(angle))
    lower, upper = yaw_range
    visible = ((angle >= lower-np.pi/6) & (angle <= upper+np.pi/6)
               & (np.linalg.norm(delta, axis=1) <= 20))
    if len(boxes):
        # Intersect target rays with measured local boxes (slab test).
        parallel = np.abs(delta[:, None, :]) < 1e-10
        endpoints = (boxes[None] - origin[None, None, :, None]) / np.where(
            parallel, 1., delta[:, None, :])[..., None]
        inside = ((origin >= boxes[:, :, 0]) & (origin <= boxes[:, :, 1]))
        near = np.where(parallel, np.where(inside, -np.inf, np.inf), endpoints.min(-1))
        far = np.where(parallel, np.where(inside, np.inf, -np.inf), endpoints.max(-1))
        blocked = np.maximum(near.max(-1), 0.) <= np.minimum(far.min(-1), 1.)
        visible &= ~blocked.any(axis=1)
    return visible


def heading_to(vector, default):
    return float(np.arctan2(vector[1], vector[0])) if np.linalg.norm(vector) > 1e-6 else default


class ViewPlanner(prev.ForecastPlanner):
    def view_bonus(self, root, child, tid, points, weights, age):
        obs = root.obs
        if age < .5 or obs.camera_visible_ids:
            return 0.
        # Reproduce the search scan at 50 ms resolution. Over one second at
        # 960 deg/s it covers both pan limits. A locked camera stays on target.
        phase = (obs.camera_yaw + np.pi/2 if obs.camera_sweep_direction > 0
                 else 3*np.pi/2 - obs.camera_yaw)
        phases = phase + np.arange(20)*np.deg2rad(48.)
        yaw = np.pi/2 - np.abs(np.remainder(phases, 2*np.pi)-np.pi)
        boxes = obs.local_map.boxes
        view = 0.
        for h, position, previous, weight in (
                (1, child.obs.pose, obs.pose, .25),
                (2, child.endpoint, child.obs.pose, .45),
                (3, child.endpoint, child.obs.pose, .30)):
            heading = heading_to(position-previous, obs.heading)
            # Union of adjacent 60-degree fields sampled 48 degrees apart.
            own = within_view(position, heading, points[:, h], boxes, (yaw.min(), yaw.max()))
            credit = np.ones(len(weights))
            for peer in obs.peer_messages:
                if peer.intent is None or not peer.active:
                    continue
                peer_heading = heading_to(peer.intent-peer.pose, peer.heading)
                covered = within_view(peer.intent, peer_heading, points[:, h], boxes, (-np.pi/2, np.pi/2))
                credit[covered] = .5
            view += weight * (weights @ (own*credit))
        return 1.5 * view


class ReachableActor(nn.Module):
    """Four continuous proposals around a moving chassis, with learned priorities."""
    def __init__(self):
        super().__init__()
        base = prev.load_model('student_full')
        self.embed = base.embed
        self.memory = base.memory
        self.head = nn.Linear(96, 4*5)

    def forward(self, x):
        state, _ = self.memory(self.embed(x))
        out = self.head(state[:, -1]).reshape(-1, 4, 5)
        duration = .14+1.86*out[..., 2].sigmoid()
        velocity = x[:, -1, FEATURES:FEATURES+2][:, None]
        acceleration = x[:, -1, FEATURES+2:FEATURES+4][:, None]
        residual = out[..., :2].tanh()
        residual = residual / residual.norm(dim=-1, keepdim=True).clamp_min(1.)
        t = duration[..., None]
        delta = velocity*t + .15*acceleration*t.square() + .45*ACC*t.square()*residual
        delta = delta / (delta.norm(dim=-1, keepdim=True)/(SPEED*t)).clamp_min(1.)
        return delta, duration, out[..., 3], out[..., 4]


def loss(model, x, y):
    delta, duration, through, logits = model(x)
    error = F.smooth_l1_loss(delta, y[:, None, :2].expand_as(delta), reduction='none').sum(-1)
    error += F.smooth_l1_loss(duration, y[:, 2:3].expand_as(duration), reduction='none')
    error += .25*F.binary_cross_entropy_with_logits(through, y[:, 3:4].expand_as(through), reduction='none')
    best, choice = error.min(dim=1)
    return best.mean() + .3*F.cross_entropy(logits, choice)


def train():
    torch.manual_seed(69)
    model = ReachableActor().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.0004)
    x, y = [v.cuda() for v in prev.tensors(prev.TRAIN,'current',False)]
    vx, vy = [v.cuda() for v in prev.tensors(prev.VALID,'current',False)]
    best = float('inf')
    for epoch in range(48):
        model.train()
        for ix in torch.randperm(len(x),device=x.device).split(256):
            opt.zero_grad()
            loss(model,x[ix],y[ix]).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        model.eval()
        with torch.no_grad():
            metric = sum(float(loss(model,a,b))*len(a) for a,b in zip(vx.split(512),vy.split(512)))/len(vx)
        if metric < best:
            best = metric
            torch.save(model.state_dict(), OUT/'best.tmp')
            (OUT/'best.tmp').replace(OUT/'best.pt')
        save(OUT/'training.json',dict(epoch=epoch+1,validation=metric,best=best))
    save(OUT/'trained.json',dict(epochs=48,best=best))


class Student:
    def __init__(self, checked):
        self.model = ReachableActor()
        self.model.load_state_dict(torch.load(OUT/'best.pt', map_location='cpu',weights_only=True))
        self.model.eval()
        self.checked = checked
        self.memory = [prev.Memory(),prev.Memory()]
        self.checks = self.fallbacks = 0

    def candidate_order(self, obs, delta, duration, logits):
        return np.argsort(-logits)

    @torch.inference_mode()
    def act(self, obs, scan, captured):
        memory = self.memory[obs.agent_id]
        memory.add(prev.local_input(obs,scan,captured),obs.cycle,obs.belief.captured)
        x = torch.from_numpy(memory.sequence(obs.cycle))[None]
        delta,duration,through,logits = [v[0].numpy() for v in self.model(x)]
        order = self.candidate_order(obs, delta, duration, logits)
        pick = order[0]
        if self.checked:
            local = LocalSnapshot(obs.local_map)
            for j in order:
                self.checks += 1
                track = evaluate_minco_endpoint(obs.pose, obs.pose+delta[j], duration=float(duration[j]),
                    start_velocity=obs.velocity,start_acceleration=obs.acceleration,max_speed=SPEED,
                    max_acceleration=ACC,proxy=obs.local_map,continuous_speed=True,
                    continuous_acceleration=True,pass_through=bool(through[j]>=0))
                if track['feasible'] and local.path_safe(track['positions']):
                    pick=j
                    break
            else:
                self.fallbacks += 1  # original executor handles rejected requests
        return LocalPlan(obs.agent_id,obs.pose+delta[pick],delta[pick],0.,0,-1,True,
                         float(duration[pick]),bool(through[pick]>=0))


def recovery(trace):
    captured = {r['target']:r['time'] for r in trace['captures']}
    logs = trace['logs']
    events = []
    for target in range(2):
        previous = False
        lost = None
        for step in logs:
            t = step['cycle']
            if t >= captured.get(target,float('inf')):
                break
            visible = any(target in sensor['visible_ids'] for sensor in step['sensor_stats'].values())
            if previous and not visible:
                lost = t
            if visible and lost is not None:
                events.append(dict(target=target,delay=t-lost,end='seen'))
                lost = None
            previous = visible
        if lost is not None:
            end = captured.get(target,len(logs))
            events.append(dict(target=target,delay=end-lost,end='captured' if target in captured else 'timeout'))
    return events


def episode(task):
    arm,c = task
    dest = OUT/'eval'/arm/(c['case']+'.json')
    if dest.exists():return
    cfg = prev.settings()
    if arm in PLANNERS:
        cls = ViewPlanner if arm.endswith('_view') else prev.ForecastPlanner
        policy = cls('forecast' if arm.startswith('forecast') else 'memory_cv',read(Path(c['path']))['map'])
        cfg.update(team_planner=policy,search_experiment=policy.driver)
    else:
        policy = Student(arm=='reachable_checked')
        cfg.update(pursuer_structure='local',direct_policy=policy)
        cfg.pop('search_experiment')
    trace = prev.play(c,**cfg)
    records = [r for step in trace['logs'] for r in step['minco'].values()]
    save(dest,dict(case=c['case'],seed=c['seed'],opponent=prev.OUT.name,**prev.geometry.outcome(trace),
        decisions=len(records),infeasible=sum(not r['feasible'] for r in records),recovery=recovery(trace),
        checks=getattr(policy,'checks',0),fallbacks=getattr(policy,'fallbacks',0),
        team_ms=[l['coordination']['team_decision_ms'] for l in trace['logs']]))


def fit_in_subprocess():
    subprocess.run([sys.executable,__file__,'train'],check=True)


def report(cases):
    rows = {a:[read(OUT/'eval'/a/(c['case']+'.json')) for c in cases] for a in PLANNERS+STUDENTS}
    rows['student_full']=[read(prev.OUT/'eval/student_full'/(c['case']+'.json')) for c in cases]
    stats={}
    for arm,rs in rows.items():
        events=[e for r in rs for e in r.get('recovery',[])]
        stats[arm]=dict(double=sum(r['captures']==2 for r in rs),early_first=sum(r['captures']>0 and r['first']<=40 for r in rs),
            early_double=sum(r['captures']==2 and r['first']<=40 for r in rs),collisions=sum(r['collisions'] for r in rs),
            infeasible_fraction=sum(r['infeasible'] for r in rs)/sum(r['decisions'] for r in rs),
            team_p95_ms=float(np.percentile(np.concatenate([r['team_ms'] for r in rs]),95)))
        if arm!='student_full':
            for h in (5,10):
                stats[arm][f'reseen_{h}s']=dict(
                    hits=sum(e['end']=='seen' and e['delay']<=h for e in events),
                    eligible=sum(e['end']!='timeout' or e['delay']>=h for e in events),
                    censored=sum(e['end']=='timeout' and e['delay']<h for e in events))
    pairs=[('cv_view','cv'),('forecast_view','forecast'),('forecast_view','cv_view'),
           ('reachable_first','student_full'),('reachable_checked','reachable_first')]
    save(OUT/'report.json',dict(episodes_per_arm=len(cases),stats=stats,paired={
        f'{a}_vs_{b}':paired(rows[a],rows[b]) for a,b in pairs}))


def run():
    cases=read(CASES)
    OUT.mkdir(parents=True,exist_ok=True)
    save(OUT/'protocol.json',dict(cases=str(CASES),arms=PLANNERS+STUDENTS,reused_control='E68 student_full',
        eval_episodes=len(cases),forecast_horizons=[1,2,4],local_only=True,training='E68 current 80 train / 16 validation',
        note='Late unobserved events are censored at timeout. Capture before a sighting is a competing failure.'))
    with ProcessPoolExecutor(max_workers=min(92,len(os.sched_getaffinity(0)))) as pool:
        pending = {}
        def submit(arms):
            for c in cases:
                for arm in arms:
                    pending[pool.submit(episode,(arm,c))]=arm
        if (OUT/'trained.json').exists():submit(STUDENTS)
        else:pending[pool.submit(fit_in_subprocess)]='train'
        submit(PLANNERS)
        finished=0
        while pending:
            done,_=wait(pending,return_when=FIRST_COMPLETED)
            for f in done:
                kind=pending.pop(f)
                f.result()
                if kind=='train':submit(STUDENTS)
                else:finished+=1
            save(OUT/'status.json',dict(completed=finished,pending=len(pending)))
    report(cases)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=['run','train','smoke'])
    action=parser.parse_args().command
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    if action=='train':train()
    elif action=='smoke':
        original=prev.settings
        prev.settings=lambda:dict(original(),cycles=3)
        c=dict(read(CASES)[0],case='smoke')
        episode(('forecast_view',c))
    else:run()
