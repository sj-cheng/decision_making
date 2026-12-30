"""Collect P08 mixed shards on the primary machine and validate each published shard."""
from pathlib import Path
import collections,fcntl,json,hashlib,shlex,subprocess,sys,time,traceback
import numpy as np
from sync import ROOT,ssh,REMOTE,read,sha,write

out=ROOT/'mixed'
lock=(ROOT/'logs/mixed-sync.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert ROOT!=Path(REMOTE) and __debug__
seen={}
cases={}
counts=collections.Counter()
age=collections.Counter()
starts={c['case']:c['map_hash'] for c in read(ROOT/'inputs/schedule.json')[50:]}
assert len(starts)==50000
while True:
    try:
        subprocess.run(['rsync','-a','--timeout=40','--exclude=*.tmp','-e',shlex.join(ssh),
                        sys.argv[1]+':'+REMOTE+'/mixed/titan/',str(out/'titan')+'/'],check=True,timeout=120)
    except (subprocess.SubprocessError,OSError):
        traceback.print_exc()
        time.sleep(15)
        continue
    progress={}
    for host in ('main','titan'):
        d=out/host
        spec=read(d/'manifest.json')
        h=sha(d/'manifest.json')
        assert spec['host']==host and spec['revision']==sha(ROOT/'post/mixed.py')
        assert spec['parent']==sha(ROOT/'inputs/parent.json')
        progress[host]=read(d/'progress.json')
        assert progress[host]['manifest']==h
        for file in sorted((d/'parts').glob('*.npz')):
            k=int(file.stem)
            assert spec['start']<=k<spec['end']
            if k in seen:continue
            channel=spec['links'][(k//2)%6]
            visitor=spec['visitors'][k%2]
            with np.load(file,allow_pickle=False) as x:
                assert (x['shard']==k).all() and (x['host']==host).all() and (x['revision']==h).all()
                assert (x['channel']==channel).all() and (x['behavior']==visitor).all()
                assert x['x'].shape==(10,4,len(spec['features'])) and x['valid'].sum(1).min()>=2
                assert np.isfinite(x['x']).all() and np.isfinite(x['outcomes']).all()
                np.testing.assert_allclose(x['y'],x['outcomes']@np.array([5.,-.5,.2],np.float32),atol=1e-5)
                for c,m in zip(x['case'],x['maps']):
                    assert starts[c]==m and cases.setdefault(c,k)==k
                for has,a in x['x'][:,0,30:32]:
                    assert (has==0 and a==0) or (has==1 and .0999<=a<=4.)
                    age[channel+'/'+(str(round(float(a)*1000)) if has else 'missing')]+=1
                counts[channel+'/'+visitor]+=10
            seen[k]=sha(file)
    complete=len(seen)==1200 and all(x['state']=='complete' for x in progress.values())
    if complete:
        assert len(counts)==12 and all(v==1000 for v in counts.values())
        assert all(sha(out/('main' if k<720 else 'titan')/'parts'/f'{k:04}.npz')==digest for k,digest in seen.items())
        write(out/'sha256.json',seen)
    summary=dict(time=time.time(),progress=progress,shards=len(seen),decisions=len(seen)*10,counts=counts,ages_ms=age,complete=complete)
    write(out/'audit.json',summary)
    print(time.ctime(),len(seen),complete,flush=True)
    if complete or any(x['state']=='failed' for x in progress.values()):break
    time.sleep(20)
