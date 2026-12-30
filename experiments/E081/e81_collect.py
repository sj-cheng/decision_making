"""Pull the Titan batch after it completes. Validate all 4,800 evaluations before archiving."""
import sys,subprocess as sp,shlex,time,json,hashlib,fcntl
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

from e80_peer import ROOT,CASES
import numpy as np

from experiment_paths import output as experiment_output

OUT = experiment_output("E081", historical=True)
SSH=['ssh','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o',
     'UserKnownHostsFile='+str(Path.home()/'.ssh/e80_known_hosts'),
     '-o','ConnectTimeout=10','-o','ServerAliveInterval=30','-o','ServerAliveCountMax=3']
def pull(host,repo):
    remote=repo.rstrip('/')+'/'+str(OUT.relative_to(ROOT))
    cmd='cd '+shlex.quote(remote)+' || exit 1; for g in C F G H; do while ! test -f "$g/done.json"; do sleep 60; done; done; find C F G H -type f \\( -name "*.json" -o -name "*.pt" \\) -print0 | xargs -0 sha256sum'
    manifest=sp.check_output([*SSH,host,cmd],text=True)
    hashes={p:h for h,p in (r.split() for r in manifest.splitlines())}
    assert hashes and all(p.split('/')[0] in ('C','F','G','H') and '..' not in Path(p).parts for p in hashes)
    sp.run(['rsync','-a','--ignore-existing','--files-from=-','-e',shlex.join(SSH),
            host+':'+remote+'/',str(OUT)+'/'],input='\n'.join(hashes)+'\n',text=True,check=True)
    for p,h in hashes.items():
        if hashlib.sha256((OUT/p).read_bytes()).hexdigest()!=h:raise ValueError(p)
    print('verified Titan',len(hashes),flush=True)

def summarize():
    cs=json.loads((CASES/'cases.json').read_text())
    assert len(cs)==len({c['case'] for c in cs})==200
    results={}
    for g in 'ABCDEFGH':
        for s in (771,772,773):
            tag=f'{"E8" if g=="B" else g}_{s}'
            folder=OUT/g/'results'/tag
            rows=[]
            for c in cs:
                r=json.loads((folder/(c['case']+'.json')).read_text())
                assert (r['case'],r['layout'],r['arm'])==(c['case'],c['layout'],tag)
                assert r['host']==('secondary' if g in 'CFGH' else 'primary')
                assert len(r['latency'])==2*r['cycles'] and 0<r['cycles']<=80 and np.isfinite(r['latency']).all()
                rows.append(r)
            results[f'{g}_{s}']=dict(n=len(rows),double=sum(r['captures']==2 for r in rows),
                early=sum(r['double']<=40 for r in rows),collisions=sum(r['collisions'] for r in rows),
                p95_ms=float(np.percentile(np.concatenate([r['latency'] for r in rows]),95)),host=rows[0]['host'])
            if g in 'CFGH':
                dest=OUT/'results'/tag
                dest.parent.mkdir(exist_ok=True)
                if not dest.exists():dest.symlink_to(folder,target_is_directory=True)
                assert dest.resolve()==folder.resolve()
    tmp=OUT/'report.tmp'
    tmp.write_text(json.dumps(results,indent=2))
    tmp.replace(OUT/'complete.json')

if __name__=='__main__':
    with (OUT/'collect.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:pull(*sys.argv[1:]);break
            except sp.CalledProcessError as error:
                print('SSH transfer retry',error,flush=True)
                time.sleep(60)
        while not all((OUT/g/'done.json').exists() for g in 'ABDE'):time.sleep(60)
        summarize()
