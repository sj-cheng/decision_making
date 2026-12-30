"""No live batch uploads. One verified peer pull and final publication when all jobs finish."""
import json,subprocess as sp,hashlib,time,shlex,fcntl
import numpy as np
import sys
import os
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
sys.path[1:1] = [str(_REPO / folder) for folder in ("code/legacy_runs", "experiments/E082")]

from e80_peer import ROOT,CASES
from e82_collect import SSH
from e83_status import OUT,MAIN,PEER,D,seeds,moved,local_tags,remote_tags
HOST=os.environ.get("DM_TITAN_HOST", "dm-titan")
REMOTE='/data1/sjc/decision_making/'+str(OUT.relative_to(ROOT))

def expected(tags):
    return {f'results/{g}_{s}/{c["case"]}.json' for c in json.loads((CASES/'cases.json').read_text()) for g in tags for s in seeds(g)}

def fetch():
    # Limit manifest to products, omitting bulky rollout caches.
    required=[g+'.done.json' for g in remote_tags]+['Dinitial/'+k+'/done.json' for k in D]
    cmd='cd '+shlex.quote(REMOTE)+' || exit 1; for f in '+' '.join(required)+'; do while ! test -s "$f"; do sleep 60; done; done; find results Dinitial diff world short SP/ckpt B3/ckpt B4/ckpt -type f \\( -name "*.pt" -o -name "*.json" \\) -print0 | xargs -0 sha256sum'
    manifest=sp.check_output([*SSH,HOST,cmd],text=True)
    hashes={p:h for h,p in (line.split() for line in manifest.splitlines())}
    assert {p for p in hashes if p.startswith('results/')}==(expected(remote_tags)|set(moved))
    assert all(hashes[p]==h for p,h in moved.items())
    assert all(p.split('/')[0] in ('results','Dinitial','diff','world','short','SP','B3','B4') and '..' not in p.split('/') for p in hashes)
    sp.run(['rsync','-a','--files-from=-','-e',shlex.join(SSH),HOST+':'+REMOTE+'/',str(OUT)+'/'],input='\n'.join(hashes)+'\n',text=True,check=True)
    for p,h in hashes.items():
        if hashlib.sha256((OUT/p).read_bytes()).hexdigest()!=h:raise ValueError(p)
    (OUT/'peer-verified.json').write_text(json.dumps(hashes))
    print('verified Titan',len(hashes),flush=True)
def report():
    cases=json.loads((CASES/'cases.json').read_text())
    assert len(cases)==len({c['case'] for c in cases})==200
    paths=expected(MAIN+PEER)
    assert {str(p.relative_to(OUT)) for p in (OUT/'results').glob('*/*.json')}==paths and len(paths)==10600
    summary={}
    for g in MAIN+PEER:
        for s in seeds(g):
            tag=f'{g}_{s}'
            rows=[json.loads((OUT/'results'/tag/(c['case']+'.json')).read_text()) for c in cases]
            for r,c in zip(rows,cases):
                peer=g in remote_tags or f'results/{tag}/{c["case"]}.json' in moved
                assert r['host']==('secondary' if peer else 'primary')
                assert (r['arm'],r['case'],r['layout'])==(tag,c['case'],c['layout'])
                assert 0<r['cycles']<=80 and len(r['latency'])==2*r['cycles'] and np.isfinite(r['latency']).all()
            hosts=sorted({r['host'] for r in rows})
            summary[tag]=dict(n=len(rows),first=sum(r['captures']>0 for r in rows),double=sum(r['captures']==2 for r in rows),
                        by40=sum(r['double']<=40 for r in rows),collisions=sum(r['collisions'] for r in rows),
                        p95_ms=float(np.percentile(np.concatenate([r['latency'] for r in rows]),95)),host=hosts[0] if len(hosts)==1 else 'mixed',
                        by_host={h:dict(n=sum(r['host']==h for r in rows),p95_ms=float(np.percentile(np.concatenate([r['latency'] for r in rows if r['host']==h]),95))) for h in hosts})
    tmp=OUT/'complete.tmp'
    tmp.write_text(json.dumps(summary,indent=2))
    tmp.replace(OUT/'complete.json')
if __name__=='__main__':
    with (OUT/'collect.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not (OUT/'peer-verified.json').exists():
            try:fetch()
            except (sp.CalledProcessError,OSError) as ex:
                print('retry',ex,flush=True)
                time.sleep(90)
        flags=[g+'.done.json' for g in MAIN+local_tags]+['Drepeat/'+k+'/done.json' for k in D]+['branches/done.json']
        while not all((OUT/k).exists() for k in flags):time.sleep(60)
        report()
        sp.run(['python','-u',str(ROOT/'code/legacy_runs/experiment_publish.py'),'git@github.com:sj-cheng/decision_making.git',str(OUT),'E83','--watch','--complete','complete.json'],check=True)
