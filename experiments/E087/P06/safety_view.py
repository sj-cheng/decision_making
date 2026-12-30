"""Screen trajectories at fixed clearance thresholds, controlling for initial positions."""
import json
import sys
from collections import defaultdict
import numpy as np
import pandas as pd
from audit import out,p,p5,load,base,code

def starts(folder):
    sys.path.insert(0,str(code.parent))
    from solvers.disc_geometry import static_gap
    gaps={}
    for case in load(folder/'holdout/verified.json'):
        w=load(base/case['path'])
        boxes=np.asarray(w['map']).reshape(-1,2,2)
        xy=np.asarray(w['worlds'][0]['initial']).ravel()[:8].reshape(4,2)
        wall=min(static_gap(xy[i:i+1],boxes) for i in (2,3))
        vehicle=min(np.linalg.norm(xy[i]-xy[j])-.6 for i in (2,3) for j in range(i))
        gaps[case['case']]=(wall,min(wall,vehicle))
    return gaps

def main():
    results=[]
    for folder in (p5,p):
        initial=starts(folder)
        d=pd.read_csv(folder/'analysis/episodes.csv').query("panel=='holdout'").copy()
        d['initial_static']=d['case'].map(lambda c:initial[c][0])
        d['initial']=d['case'].map(lambda c:initial[c][1])
        assert (d.p_gap<=d.initial+1.e-7).all() and (d.p_static<=d.initial_static+1.e-7).all()
        for a,g in d.groupby('arm'):
            for mm in (10,20,30,50):
                t=mm/1000
                eligible=g[g.initial>=t]
                below=eligible[eligible.p_gap<t]
                results.append(dict(panel=folder.name,arm=a,mm=mm,games=len(g),eligible=len(eligible),
                    initial_below=len(g)-len(eligible),any_new=len(below),
                    static_new=(eligible.p_static<t).sum(),team_new=(eligible.p_team<t).sum(),
                    enemy_new=(eligible.p_enemy<t).sum(),clean_above=g.clean[g.p_gap>=t].sum()))
    pd.DataFrame(results).to_csv(out/'start_clearance.csv',index=False)
    curves=pd.read_csv(out/'clearance.csv')
    methods=['V2','V2fix','F2','F2spread','F2fix','F2spreadfix','V3short','V3','V3team','V3mask',
             'V3shortfix','V3fix','V3teamfix','V3maskfix','B2-common','A5F','A5R']
    bundle={a:curves[curves.arm==a].sort_values('mm')[['double','clean','all_clean','no_fallback']].values.tolist() for a in methods}
    assert all(len(v)==51 for v in bundle.values())
    behavior=pd.read_csv(out/'behavior_rates.csv').set_index('arm')
    text=__file__
    from pathlib import Path
    template=Path(text).with_name('safety_view.html').read_text()
    b=behavior[['blind','flank_per_within','pair_n','pair_cap10_rate']].to_dict(orient='index')
    (out/'results.html').write_text(template.replace('__CURVES__',json.dumps(bundle)).replace('__RATES__',json.dumps(b,allow_nan=False)))
if __name__=='__main__':main()
