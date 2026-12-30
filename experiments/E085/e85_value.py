"""Train the E84 joint critics on 8 and 16 paired returns, only on the replay host."""
import sys
import time
import subprocess
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
sys.path[1:1] = [str(_REPO / folder) for folder in ("code/legacy_runs", "experiments/E084", "experiments/E080")]

import e84_value as base
from e85_data import e, np, torch, SEEDS, OUT, OLD, IS_TITAN, lock, verify
from e83_models import gpu

def targets(count):
    assert count in (4,8,16)
    keys={p.name for p in (OLD/'repeat0').glob('*_*.json')}
    ids=sorted({int(k.split('_')[0]) for k in keys})
    assert len(ids)==128 and keys=={f'{r}_{j}.json' for r in ids for j in range(8)}
    folders=[OLD/'repeat0',OLD/'repeat1']+[OUT/f'repeat{i}' for i in range(count-4)]
    with np.load(OLD/'labels/train.npz') as f:
        y=f['y'].copy()
    # E79 and E83 are already averaged at the 128 resampled states.
    y[ids]*=2
    for i,folder in enumerate(folders):
        assert e.read(folder/'done.json')['n']==len(keys)
        assert {p.name for p in folder.glob('*_*.json')}==keys
        for name in keys:
            q=e.read(folder/name)
            r,j=map(int,name[:-5].split('_'))
            assert q['index']==r and q['k']==j and q['prefix_checked']
            assert q['seed']==840000+i*10000+r
            y[r,j//2,j%2]+=[int(q['captures']==2 and q['double']<=q['t']+dt) for dt in (10,20,40,80)]
    y[ids]/=count
    assert np.all((0<=y)&(y<=1)) and np.all(np.diff(y,axis=-1)>=0)
    return y

def fit(count):
    y=targets(count)
    assert gpu()=='cuda'
    tr=base.data('train',False)
    va=base.data('valid',False)
    tr[-1]=torch.from_numpy(y).to(tr[-1])
    if count==4:
        torch.testing.assert_close(tr[-1],base.data('train',True)[-1],rtol=0,atol=0)
        for i in range(1,5):
            g=f'E{i}'
            net=base.Pair(g).cuda()
            z=net(*[x[:32] for x in tr[:-1]])
            loss=base.objective(g,z,tr[-1][:32])
            assert torch.isfinite(loss)
            loss.backward()
        print('E84 four-repeat labels identical, four objectives OK')
        return
    for i in range(1,5):
        for seed in SEEDS:
            base.train(f'E{i}',seed,tr,va,OUT/f'value{count}')
    e.save(OUT/f'value{count}/done.json',dict(repeats=count,seeds=list(SEEDS),models=12))

if __name__=='__main__':
    assert not IS_TITAN
    verify()
    if len(sys.argv)>1:
        with lock('value-fit'):fit(int(sys.argv[1]))
    else:
        from e80_gpu import cards
        with lock('value-queue'):
            for count in (8,16):
                if (OUT/f'value{count}/done.json').is_file():continue
                print(time.ctime(),'waiting for',count,'paired returns')
                while not all((OUT/f'repeat{k}/done.json').is_file() for k in range(count-4)):
                    time.sleep(60)
                while cards()[0][0]<3000:time.sleep(60)
                subprocess.run([sys.executable,'-u',__file__,str(count)],check=True)
