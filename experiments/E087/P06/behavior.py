"""Offline only. Run with dm_env_py311. One row per paired holdout episode.

Times are decision ticks at 1 Hz, except cap1/cap2 (official 100 Hz, censored
at 80). pre and post are ticks with two and one live evaders respectively.
blind/solo/both refer to cameras seeing the remaining target at tick start.
close means nearest pursuer within 2m, regardless of line of sight. The angle
test for flank requires both pursuers within 4m and >=90 degrees apart as
viewed from the target. These geometric diagnostics use ground truth only
offline. A search action is a menu label, not a sensor state.
"""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
import json
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3] / 'current/E系列实验输出/e56_1000_cruise/e87/body_r030/parallel6'
OUT = ROOT/'analysis'
ARMS = ('V2','V3short','V3','V3team','V3mask','F2','F2spread')


def game(path):
    data = json.loads((path/'run.json').read_bytes())
    s, logs = data['summary'], data['logs']
    with np.load(path/'motion.npz') as f:
        pos = f['history'][::100,:,0].copy()
    n = len(logs)
    assert n == s['cycles'] == len(pos)-1
    times = np.full(2,80.)
    for e in s['events']:
        times[e['evader']] = e['time']
    t = np.arange(n)
    live = t[:,None] < times
    pre = live.all(1)
    post = ~pre
    assert live.any(1).all()
    per = [l['local'][k] for l in logs for k in ('P0','P1')]
    cam = np.array([[i in p['camera'] for i in (0,1)] for p in per]).reshape(n,2,2)
    cam &= live[:,None,:]
    seen = cam.any(1)
    rem = times.argmax()
    cams = cam[:,:,rem].sum(1)
    rel = pos[:-1,2:] - pos[:-1,rem,None]
    d = np.linalg.norm(rel,axis=2)
    near = d.min(1)
    close = post & (near <= 2)
    within = post & (d.max(1) <= 4)
    flank = within & ((rel[:,0]*rel[:,1]).sum(1) <= 0)
    sep = np.linalg.norm(pos[:-1,2]-pos[:-1,3],axis=1)
    step = np.linalg.norm(np.diff(pos[:,2:],axis=0),axis=2).mean(1)
    blind = post & (cams == 0)
    both = post & (cams == 2)
    count = lambda a: int(a.sum())
    row = dict(arm=s['arm'],seed=s['seed'],case=s['case'],map_hash=s['map_hash'],
               caps=len(s['events']),cap1=times.min(),cap2=times.max(),
               pre=count(pre),post=count(post),pre_none=count(pre & ~seen.any(1)),
               pre_both_targets=count(pre & seen.all(1)),
               pre_split=count(pre & ((cam[:,0,0] & cam[:,1,1]) | (cam[:,1,0] & cam[:,0,1]))),
               pre_sep=sep[pre].sum(),post_sep=sep[post].sum(),
               post_dist=near[post].sum(),blind=count(blind),both=count(both),solo=count(post & (cams==1)),
               blind_step=step[blind].sum(),post_step=step[post].sum(),close=count(close),
               within=count(within),flank=count(flank),far=count(post & (near>4)),
               blind_far=count(blind & (near>4)),last20_blind=count(blind & (t>=60)),
               last20_post=count(post & (t>=60)),last20_close=count(close & (t>=60)))
    for key,mask in [('seen',post & ~blind),('near',close),('pair',within)]:
        row[key+'_ever'] = int(mask.any())
        row[key+'_wait'] = count(post & ~np.maximum.accumulate(mask))
        early = mask & (t<=70)
        row[key+'_early'] = int(early.any())
        row[key+'_cap10'] = int(early.any() and len(s['events'])==2 and times.max()<=t[early][0]+10)
    search = np.array([p['choice']=='search' for p in per]).reshape(n,2)
    row['post_search'] = count(search[post])
    row['blind_search'] = count(search[blind])
    row['open_search'] = count(search[0])
    for k in ('multi','f2best','f2loss','margin_gain'):
        row[k] = 0
    for p in per:
        if p['selected_index']<0:
            continue
        options = [c['f2'] for c in p['candidates'] if c['score'] is not None]
        if len(options)<2:
            continue
        sel = p['candidates'][p['selected_index']]
        row['multi'] += 1
        row['f2best'] += int(sel['f2']==max(options))
        row['f2loss'] += max(options)-sel['f2']
        row['margin_gain'] += (sel['f2']-sel['f1'])/.55
    return row


def aggregate(df):
    """Pool ticks for occupancy rates and use one first entry per game for conversion."""
    group = df.groupby('arm')
    totals = group.sum(numeric_only=True).drop(columns=['seed'])
    totals.to_csv(OUT/'behavior_totals.csv')
    table = group[['cap1','cap2','post','blind','solo','both','seen_wait','near_wait']].mean()
    for key in ('seen','near','pair'):
        table[key+'_n'] = totals[key+'_early']
        table[key+'_cap10_rate'] = totals[key+'_cap10']/totals[key+'_early']
    for k, denom in [('pre_split','pre'), ('pre_sep','pre'), ('post_sep','post'),
                     ('post_dist','post'), ('within','post'), ('flank','post'),
                     ('both','post'), ('flank','within'), ('blind','post'),
                     ('last20_blind','last20_post'), ('margin_gain','multi')]:
        table[k+'_per_'+denom] = totals[k]/totals[denom]
    table['same_side_per_post'] = (totals.within-totals.flank)/totals.post
    table.to_csv(OUT/'behavior_rates.csv')


def main():
    paths = [p for suffix in ('','fix') for a in ARMS for seed in (771,772,773)
             for p in sorted((ROOT/'eval'/f'holdout_{seed}_{a}{suffix}'/(a+suffix)).glob('e87p6h*_s*'))]
    assert len(paths)==8400
    OUT.mkdir(exist_ok=True)
    with Pool(8) as pool:
        df = pd.DataFrame(pool.imap(game,paths,chunksize=12))
    assert not df.duplicated(['arm','case','seed']).any()
    df.to_csv(OUT/'behavior_games.csv',index=False)
    aggregate(df)


if __name__ == '__main__':
    main()
