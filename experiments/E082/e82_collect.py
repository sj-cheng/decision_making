"""Pull the Titan batch after it completes. Validate all 6,600 evaluations before archiving."""
import sys,subprocess as sp,shlex,time,json,hashlib,fcntl
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

from e80_peer import ROOT,CASES
import numpy as np

from experiment_paths import output as experiment_output

OUT = experiment_output("E082", historical=True)
SSH=['ssh','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o',
     'UserKnownHostsFile='+str(Path.home()/'.ssh/e80_known_hosts'),
     '-o','ConnectTimeout=10','-o','ServerAliveInterval=30','-o','ServerAliveCountMax=3']
def pull(host,repo):
    remote=repo.rstrip('/')+'/'+str(OUT.relative_to(ROOT))
    cmd='cd '+shlex.quote(remote)+' || exit 1; for g in F H I; do while ! test -f "$g/done.json"; do sleep 60; done; done; find F H I -type f \\( -name "*.json" -o -name "*.pt" \\) -print0 | xargs -0 sha256sum'
    manifest=sp.check_output([*SSH,host,cmd],text=True)
    hashes={p:h for h,p in (r.split() for r in manifest.splitlines())}
    assert hashes and all(p.split('/')[0] in ('F','H','I') and '..' not in Path(p).parts for p in hashes)
    sp.run(['rsync','-a','--ignore-existing','--files-from=-','-e',shlex.join(SSH),
            host+':'+remote+'/',str(OUT)+'/'],input='\n'.join(hashes)+'\n',text=True,check=True)
    for p,h in hashes.items():
        if hashlib.sha256((OUT/p).read_bytes()).hexdigest()!=h:raise ValueError(p)
    print('verified Titan',len(hashes),flush=True)

def pull_extra(host,repo,peer):
    remote=repo.rstrip('/')+'/'+str(OUT.relative_to(ROOT))
    names={f'{g}/results/{g}_{s}/{case}.json' for g in 'JKL' for s in (771,772,773) for case in peer}
    assert len(names)==486
    cmd='cd '+shlex.quote(remote)+' || exit 1; while ! test -s titan-verified.json; do sleep 10; done; cat titan-verified.json'
    hashes=json.loads(sp.check_output([*SSH,host,cmd],text=True))
    if set(hashes)!=names:raise ValueError('incorrect JKL assignment')
    sp.run(['rsync','-az','--ignore-existing','--files-from=-','-e',shlex.join(SSH),
            host+':'+remote+'/',str(OUT)+'/'],input='\n'.join(sorted(names))+'\n',text=True,check=True)
    for p,h in hashes.items():
        if hashlib.sha256((OUT/p).read_bytes()).hexdigest()!=h:raise ValueError(p)
    (OUT/'assist-verified.json').write_text(json.dumps(hashes))
    print('verified Titan JKL',len(hashes),flush=True)

def summarize(peer=()):
    cs=json.loads((CASES/'cases.json').read_text())
    assert len(cs)==len({c['case'] for c in cs})==200
    results={}
    for g in 'ABCDEFHIJKL':
        for s in (771,772,773):
            tag=f'{g}_{s}'
            folder=OUT/g/'results'/tag
            rows=[]
            for c in cs:
                r=json.loads((folder/(c['case']+'.json')).read_text())
                assert (r['case'],r['layout'],r['arm'])==(c['case'],c['layout'],tag)
                secondary=g in 'FHI' or (g in 'JKL' and c['case'] in peer)
                assert r['host']==('secondary' if secondary else 'primary')
                assert len(r['latency'])==2*r['cycles'] and 0<r['cycles']<=80 and np.isfinite(r['latency']).all()
                rows.append(r)
            times={host:[r['latency'] for r in rows if r['host']==host] for host in {r['host'] for r in rows}}
            p95={host:float(np.percentile(np.concatenate(v),95)) for host,v in times.items()}
            results[f'{g}_{s}']=dict(n=len(rows),double=sum(r['captures']==2 for r in rows),
                early=sum(r['double']<=40 for r in rows),collisions=sum(r['collisions'] for r in rows),
                p95_ms=p95.get('primary',p95[rows[0]['host']]),host=rows[0]['host'] if len(times)==1 else 'mixed',
                host_n={k:len(v) for k,v in times.items()},p95_by_host_ms=p95)
            if 'secondary' in times:
                dest=OUT/'results'/tag
                dest.parent.mkdir(exist_ok=True)
                if not dest.exists():dest.symlink_to(folder,target_is_directory=True)
                assert dest.resolve()==folder.resolve()
    if peer:
        for g in 'JKL':
            assert len(list((OUT/g/'results').glob('*/*.json')))==600
            (OUT/g/'done.json').write_text(json.dumps(dict(n=600,secondary=3*len(peer))))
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
        peer=set()
        if (OUT/'assist.json').exists():
            peer=set(json.loads((OUT/'assist.json').read_text())['peer'])
            cases=json.loads((CASES/'cases.json').read_text())
            assert len(peer)==54 and peer<={c['case'] for c in cases}
            while True:
                try:pull_extra(*sys.argv[1:],peer);break
                except sp.CalledProcessError as error:
                    print('JKL transfer retry',error,flush=True)
                    time.sleep(15)
            while not all(len(list((OUT/g/'results').glob('*/*.json')))==600 for g in 'JKL'):time.sleep(10)
        while not all((OUT/g/'done.json').exists() for g in ('ABCDE' if peer else 'ABCDEJKL')):time.sleep(10)
        summarize(peer)
