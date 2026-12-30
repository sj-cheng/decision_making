"""Recover direct action labels in the exact episode order of the E86 observation cache."""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))

from e86_fit import OUT, part, files, verify, cases, m, e, np, time, PREV
from e84_data import extra
from concurrent.futures import ProcessPoolExecutor

ROOT = OUT / 'direct50k'
PARTS = (5000, 20000, 50000)

def read_one(job):
    key, start, stop, path = job
    with np.load(path) as f:
        obs = f['h'][:, -1]
        if 'y' in f:
            y, ok = f['y'], f['mask']
        else:
            j = f['j']
            ok = j >= 0
            y = f['x'][np.arange(len(j)), np.maximum(j, 0)][:, [0, 1, 38, 43]]
    assert np.array_equal(obs, part(key)[start:stop, :432].numpy()), path
    assert len(y) == stop-start and np.isfinite(y[ok]).all()
    return np.column_stack((np.where(ok[:, None], y, 0), ok)).astype('f')

def prepare():
    verify()
    ROOT.mkdir(exist_ok=True)
    train = cases('train') + extra()
    for n in (10000, 20000, 50000):
        train.extend(e.read(PREV / str(n) / 'extra/cases.json'))
    hashes = {c['map_hash'] for c in train}
    assert len(hashes) == 5000 and len(train) == 50000
    assert not hashes.intersection(c['map_hash'] for k in ('valid','test') for c in cases(k))
    paths = files(50000)
    assert [p.stem for p in paths] == [c['case'] for c in train]
    print('map split OK',len(hashes),len(paths))
    with ProcessPoolExecutor(4) as pool:
        for key, ps in [('valid',[m.OUT/'valid/menus'/(c['case']+'.npz') for c in cases('valid')]),
                        (5000,paths[:5000]),(20000,paths[5000:20000]),(50000,paths[20000:])]:
            x = part(key).numpy()
            cuts = np.r_[np.flatnonzero(x[::2,432]==0)*2,len(x)]
            assert len(cuts)==len(ps)+1 and cuts[0]==0
            jobs = [(key,a,b,p) for a,b,p in zip(cuts,cuts[1:],ps)]
            out = np.empty((len(x),5),dtype='f')
            for i,v in enumerate(pool.map(read_one,jobs,chunksize=32)):
                out[cuts[i]:cuts[i+1]] = v
                if (i+1)%5000==0:print(time.ctime(),key,i+1)
            valid = out[out[:,4]>0,:4]
            print(key,len(valid),valid.min(0),valid.max(0))
            tmp = ROOT/f'{key}.tmp.npy'
            np.save(tmp,out)
            tmp.replace(ROOT/f'{key}.npy')
    e.save(ROOT/'ready.json',dict(games=50000,maps=len(hashes)))

if __name__ == '__main__':
    prepare()
