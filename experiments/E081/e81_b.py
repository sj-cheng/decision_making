"""Continue E8 PPO on fresh training draws. No writes to E80."""
import os,sys,shutil,fcntl,subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code" / "legacy_runs"))


sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "experiments/E080"))

import e80_e as E

assert not E.IS_TITAN
original=E.ROOT
from experiment_paths import output as experiment_output

E.ROOT = experiment_output("E081") / "B"
E.OWNED={8}
E.final_k=lambda i:36
E.torch.set_num_threads(1)
def main():
    (E.ROOT/'checkpoints').mkdir(exist_ok=True,parents=True)
    for s in E.SEEDS:
        dst=E.ckpt(8,s,24)
        if not dst.exists():shutil.copyfile(original/'checkpoints'/dst.name,dst)
        assert dst.read_bytes()==(original/'checkpoints'/dst.name).read_bytes()
        E.actor(8,s,24)
    with ProcessPoolExecutor(len(os.sched_getaffinity(0))) as pool:
        for k in range(25,37):
            jobs=[(8,s,k,c) for c in E.old.starts(k) for s in E.SEEDS if not E.archive(8,s,k,c).exists()]
            assert all(c['case'] in train for *_,c in jobs)
            E.batch(pool,E.rollout,jobs,f'round{k}')
            subprocess.run([sys.executable,'-u',__file__,'update',str(k)],check=True)
        E.batch(pool,E.evaluate,[(8,s,c) for c in E.m.cases('test') for s in E.SEEDS],'test')
    E.e.save(E.ROOT/'done.json',dict(rounds=36))
if __name__=='__main__':
    if len(sys.argv)>1:
        dev=E.device()
        k=int(sys.argv[2])
        for s in E.SEEDS:
            if not E.ckpt(8,s,k).exists():
                E.fit(8,s,k,E.samples(8,s,k),dev)
    else:
        train={c['case'] for c in E.m.cases('train')}
        assert not {c['map_hash'] for c in E.m.cases('train')} & {c['map_hash'] for c in E.m.cases('test')}
        E.ROOT.mkdir(exist_ok=True,parents=True)
        with (E.ROOT/'lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            main()
