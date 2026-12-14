"""On-policy feasible-action critic for the E74_b set-8 planner."""
import fcntl
import multiprocessing as mp
import os
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import e74b_value_fit as fit

b = fit.b
a = b.a
OUT = fit.OUT
STRENGTHS = (.3, 1.2)


def state_action(root, child, row):
    obs = root.obs
    tracks = np.zeros((2,6),dtype=np.float32)
    for tid, tr in sorted(obs.belief.tracks.items()):
        if tid in (0,1) and tid not in obs.belief.captured:
            tracks[tid] = np.r_[tr.position-obs.pose,tr.velocity,obs.cycle-tr.timestamp,1.]
    intent = np.zeros(4)
    if obs.peer_messages:
        peer = obs.peer_messages[0]
        if peer.intent is not None:
            intent = np.r_[peer.intent-obs.pose,obs.cycle-peer.cycle,1.]
    extras = np.r_[1.,len(obs.belief.captured),row['value'],child.pass_through,
                   child.obs.pose-obs.pose,intent,tracks.ravel()]
    assert len(extras)==fit.EXTRA
    return np.r_[a.features(obs,child.endpoint,child.option,child.duration), extras].astype(np.float32)


def action_key(plan):
    return [*plan.endpoint,plan.duration,float(plan.pass_through)]


class Planner(b.Planner):
    def __init__(self, case, mode, force=None, strength=0., checkpoint='full'):
        super().__init__(('set',8,b.SEED),case)
        self.mode=mode
        self.force=force
        self.strength=strength
        self.checkpoint=checkpoint
        self.feature_cache={}
        self.snapshots=[]
        self.applied=False
        self.offset=case['seed']%4
        self.agent_offset=case['seed']%2
        self.compared=0
        self.changed=0
        if mode=='critic':
            self.nets_value=fit.load_ensemble(checkpoint,a.read(OUT/checkpoint/'fit.json')['selected_width'])

    def record_here(self, cycle, agent):
        if self.mode=='sample':
            return cycle%4==self.offset and agent==(cycle//4+self.agent_offset)%2
        return self.force is not None and (cycle,agent)==(self.force['cycle'],self.force['agent'])

    @torch.inference_mode()
    def score_feasible(self,root,rows):
        obs=root.obs
        if len(rows)<2 or not (self.mode=='critic' or self.record_here(obs.cycle,obs.agent_id)):
            return
        features=np.stack([state_action(root,child,r) for child,r in zip(root.children,rows)])
        if self.mode=='critic':
            if self.checkpoint=='intermediate':
                features[:,fit.LOCAL:]=0.  # This stage was fitted with padded, 40-feature records.
            x=torch.from_numpy(features)
            z=torch.stack([model(x) for model in self.nets_value]).mean(0).numpy()
            geom=np.asarray([r['value'] for r in rows])
            # A bounded within-menu correction, in geometric score units.
            scores=geom+self.strength*np.tanh(z-z.mean())
            self.compared+=1
            self.changed+=int(np.argmax(geom)!=np.argmax(scores))
            for r,v in zip(rows,scores):
                r['value']=float(v)
        else:
            self.feature_cache[obs.agent_id]=features

    def __call__(self,obs,ctrls,world):
        self.feature_cache.clear()
        plans,stats=super().__call__(obs,ctrls,world)
        for agent,x in self.feature_cache.items():
            p=plans[agent]
            ix=p.candidate_id
            rows=ctrls[agent].last_search['root']
            if not (0<=ix<len(x)):
                continue
            keys=[[ *r['endpoint'],r['duration'],float(r['pass_through'])] for r in rows]
            np.testing.assert_allclose(keys[ix],action_key(p),atol=1e-6)
            peer=action_key(plans[1-agent])
            if self.force is not None:
                f=self.force
                np.testing.assert_allclose(x[f['index']],f['x'],rtol=0,atol=1e-5)
                np.testing.assert_allclose([keys[f['index']],peer,keys[ix]],
                                           [f['key'],f['peer'],f['baseline']],rtol=0,atol=1e-6)
                r=rows[f['index']]
                end=np.asarray(r['endpoint'])
                plans[agent]=replace(p,endpoint=end,action=end-obs[agent].pose,candidate_id=f['index'],
                    duration=r['duration'],pass_through=r['pass_through'],value=r['value'])
                self.applied=True
                continue
            others=[k for k in range(len(keys)) if k!=ix and not np.allclose(keys[k],keys[ix])]
            if not others:
                continue
            other=max(others,key=lambda k:rows[k]['value'])
            chosen=[ix,other]
            rest=[k for k in others if not np.allclose(keys[k],keys[other])]
            if rest:
                chosen.append(max(rest,key=lambda k:min(np.linalg.norm(x[k,:2]-x[j,:2]) for j in chosen)))
            self.snapshots.append(dict(cycle=obs[agent].cycle,agent=agent,peer=peer,baseline=keys[ix],
                candidates=[dict(index=k,x=x[k].tolist(),key=keys[k]) for k in chosen]))
        return plans,stats


def outcomes(tr):
    r=a.base.geometry.outcome(tr)
    return [r['captures'],r['first'],r['double']]


def collect(case):
    path=OUT/'branches'/(case['case']+'.json')
    if path.exists():
        return
    p=Planner(case,'sample')
    base=outcomes(b.play(case,p))
    pre=[s for s in p.snapshots if s['cycle']<base[1]]
    post=[s for s in p.snapshots if s['cycle']>=base[1]]
    rng=np.random.default_rng(case['seed']+751)
    rng.shuffle(pre)
    rng.shuffle(post)
    picks=(post[:2]+pre[:2]+post[2:]+pre[2:])[:4]
    groups=[]
    for snap in picks:
        rows=[]
        for i,candidate in enumerate(snap['candidates']):
            label=base
            if i:
                replay=Planner(case,'replay',force=dict(**{k:v for k,v in snap.items() if k!='candidates'},**candidate))
                label=outcomes(b.play(case,replay))
                if not replay.applied:
                    raise RuntimeError(f"missed intervention in {case['case']}")
            rows.append(dict(x=candidate['x'],outcome=label))
        groups.append(dict(cycle=snap['cycle'],agent=snap['agent'],rows=rows))
    a.save(path,groups)


def evaluate(job):
    case,strength,split=job
    dest=OUT/split/str(strength)/(case['case']+'.json')
    if dest.exists():
        return
    planner=Planner(case,'critic',strength=strength)
    tr=b.play(case,planner)
    a.save(dest,dict(case=case['case'],seed=case['seed'],opponent=a.base.OUT.name,
                     **a.base.geometry.outcome(tr), eligible=planner.compared, local_top_changed=planner.changed))


def controls(case,split):
    if split=='development':
        return a.read(a.OUT/'eval'/'set_8'/(case['case']+'.json'))
    return b.paired_record(b.OUT/'eval'/'set_8_741'/(case['case']+'.json'),case)


def compare(cs,strength,split):
    rs=[a.read(OUT/split/str(strength)/(c['case']+'.json')) for c in cs]
    ref=[controls(c,split) for c in cs]
    return dict(double=sum(r['captures']==2 for r in rs), baseline_double=sum(r['captures']==2 for r in ref),
                paired=a.paired(rs,ref), n=len(cs), collisions=sum(r['collisions'] for r in rs),
                baseline_collisions=sum(r['collisions'] for r in ref), mean_capped_double=float(np.mean([r['double'] for r in rs])),
                local_top_changed=sum(r['local_top_changed'] for r in rs), eligible=sum(r['eligible'] for r in rs))


def batch(pool,fn,items,stage,limit=None,directory=OUT):
    progress=directory/(stage+'_progress.json')
    pending=set()
    index=done=0
    a.save(progress,dict(done=0,total=len(items)))
    while done<len(items):
        slots=limit() if limit else len(items)
        while index<len(items) and len(pending)<slots:
            pending.add(pool.submit(fn,items[index]))
            index+=1
        finished,pending=wait(pending,return_when=FIRST_COMPLETED)
        for job in finished:
            job.result()
        done+=len(finished)
        a.save(progress,dict(done=done,total=len(items)))


def smoke():
    case=fit.TRAIN[0]
    p=Planner(case,'sample')
    b.play(case,p,cycles=12)
    if not p.snapshots:
        raise ValueError('no training action observed in smoke')
    snap=p.snapshots[0]
    item=snap['candidates'][1]
    f=dict(**{k:v for k,v in snap.items() if k!='candidates'},**item)
    forced=Planner(case,'replay',force=f)
    b.play(case,forced,cycles=snap['cycle']+1)
    assert forced.applied
    a.save(OUT/'smoke.json',dict(case=case['case'],cycle=snap['cycle'],input_dim=len(item['x']),applied=True))


def run(side=None):
    cores=sorted(os.sched_getaffinity(0))
    train=fit.TRAIN
    valid=a.base.VALID
    assert len({c['case'] for c in train+valid})==len(train)+len(valid)
    assert {c['case'] for c in a.base.TRAIN}<={c['case'] for c in train}
    layouts={}
    for c in a.read(a.OUT/'cases.json'):
        key=b.map_key(a.read(Path(c['path']))['map'])
        layouts.setdefault(key,[]).append(c)
    dev=[c for group in layouts.values() for c in group[:4]]
    holdout=b.cases()
    a.save(OUT/'protocol.json',dict(opponent='learned_hmcts32',base='set8_741',budget=8,horizon=80,
        training_starts=len(train),validation_starts=len(valid),max_states_per_start=4,actions_per_state=3,
        label='same spawn, cycle, local features, baseline and teammate action; one intervention; set8 continuation',
        final_target='double capture by 80 s; auxiliary first capture/count and time; absolute outcome plus within-state ranking',
        pilot_updates=1800,full_updates=3600,seeds=fit.SEEDS,capacities=fit.WIDTHS,
        intermediate_updates=3600,initializations=['scratch','intermediate pretrained'],
        checkpoint_selection='on-policy validation pairs with different terminal double-capture outcomes',
        selection='capacity by validation double-pair BCE; strength by development doubles, collisions, then capped time',
        dev_starts=len(dev),heldout_starts=len(holdout),strengths=STRENGTHS,cpus=cores,
        dependency='run new CPU batch after E74_b controlled timing; GPU pilot immediately'))
    smoke()
    a.save(OUT/'status.json',dict(stage='waiting_for_E74b_timing',dependency=str(b.OUT/'report.json')))
    while not (b.OUT/'report.json').exists():
        time.sleep(45)
    ctx=mp.get_context('fork')
    q=ctx.Queue()
    for cpu in cores:
        q.put(cpu)
    with ProcessPoolExecutor(len(cores),initializer=b.pin,initargs=(q,),mp_context=ctx) as pool, ThreadPoolExecutor(1) as background:
        if side:
            pool.submit(os.getpid).result()
            side_future=background.submit(side.controls,pool,len(cores))
        a.save(OUT/'status.json',dict(stage='on_policy_branches'))
        branch_limit=(lambda: len(cores) if side_future.done() else max(1,2*len(cores)//3)) if side else None
        batch(pool,collect,train+valid,'branches',branch_limit)
        a.save(OUT/'status.json',dict(stage='full_fit'))
        subprocess.run([sys.executable,fit.__file__,'full'],check=True)
        a.save(OUT/'status.json',dict(stage='development'))
        batch(pool,evaluate,[(c,s,'development') for c in dev for s in STRENGTHS],'development')
        report={s:compare(dev,s,'development') for s in STRENGTHS}
        winner=min(report,key=lambda s:(-report[s]['double'],report[s]['collisions'],report[s]['mean_capped_double'],s))
        a.save(OUT/'selected.json',dict(strength=winner,development=report))
        a.save(OUT/'status.json',dict(stage='heldout'))
        batch(pool,evaluate,[(c,winner,'heldout') for c in holdout],'heldout')
        a.save(OUT/'report.json',compare(holdout,winner,'heldout'))
        a.save(OUT/'status.json',dict(stage='complete'))
        if side:
            side_future.result()
            side.finish(pool,winner)


if __name__=='__main__':
    torch.set_num_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
