"""Second-host E80 D evaluation. Worker only receives assigned case IDs on stdin."""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import tempfile

from experiment_paths import CRUISE

ROOT=Path(__file__).resolve().parents[2]

sys.path.insert(1, str(ROOT / "experiments/E080"))

# Keep the path keys in peer.json portable across hosts.
BASE = ROOT / 'current' / CRUISE
OUT=BASE/'e80/learned_hmcts32'
PACK=ROOT/'peer.json'
CASES=BASE/'e79/learned_hmcts32/test'
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def pack(dest):
    """Only copy committed code, the test worlds, and the models used by the D actor."""
    dest=Path(dest).resolve()
    rev=sp.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    # Older revisions still have all of these imports under code/e56.
    peer_sources = (
        'experiments/E056/attention_diffusion_experiment.py',
        'experiments/E056/compare_nae_1000.py',
        'experiments/E056/network_geometry_experiment.py',
        'experiments/E056/network_scale_trials.py',
        'experiments/E056/run_1000_cruise.py',
        'experiments/E057/advanced_network_runs.py',
        'experiments/E057/paired_backfill.py',
        'experiments/E057/reuse_teacher_results.py',
        'experiments/E058/direct_waypoint_rl.py',
        'experiments/E058/network_search_positions.py',
        'experiments/E059/e59_decision.py',
        'experiments/E059/e59_holdout.py',
        'experiments/E059/e59_imitation.py',
        'experiments/E059/e59_search.py',
        'experiments/E060/e60_motion.py',
        'experiments/E062/e62_followup.py',
        'experiments/E062/e62_students.py',
        'experiments/E064/e64_coordination.py',
        'experiments/E065/e65_student.py',
        'experiments/E066/e66_advantage.py',
        'experiments/E069/e69_reacquisition.py',
        'experiments/E070/e70_selective.py',
        'experiments/E071/e71_ranking.py',
        'experiments/E071/e71a_parallel.py',
        'experiments/E072/e72_cost.py',
        'experiments/E072/e72_parallel.py',
        'experiments/E073/e73_phase.py',
        'experiments/E074/e74_candidates.py',
        'experiments/E074/e74a_dual.py',
        'experiments/E074/e74b_value_campaign.py',
        'experiments/E074/e74b_value_fit.py',
        'experiments/E075/e75_value_exploration.py',
        'experiments/E076/e76_followup.py',
        'experiments/E077/e77_actor.py',
        'experiments/E079/e79_batch.py',
        'experiments/E079/e79_rl.py',
        'experiments/E080/e80_b.py',
        'experiments/E080/e80_c.py',
        'experiments/E080/e80_common.py',
        'experiments/E080/e80_d.py',
        'experiments/E080/e80_e.py',
        'experiments/E080/e80_gpu.py',
        'experiments/E080/e80_report.py',
        'experiments/E080/e80_run.sh',
        'experiments/E080/e80_share24.sh',
        'experiments/E080/e80_sim.py',
        'experiments/E081/e81_eval.py',
        'experiments/E081/e81_models.py',
        'experiments/E082/e82_eval.py',
        'experiments/E082/e82_models.py',
        'experiments/E083/e83_models.py',
        'experiments/E083/e83_status.py',
        'experiments/E084/e84_data.py',
        'experiments/E084/e84_pretrain.py',
        'experiments/E085/e85_bridge.py',
        'experiments/E085/e85_future.py',
        'experiments/E085/e85_gpu_check.py',
        'experiments/E085/e85_gpu_play.py',
        'experiments/E085/e85_pull.sh',
        'experiments/E085/e85_run.sh',
        'experiments/E085/e85_sample.cu',
        'experiments/E086/e86.sh',
        'experiments/E086/e86_data.py',
        'experiments/E086/e86_probe.sh',
        'experiments/E087/P03/e87_p3_early.py',
        'experiments/E087/P03/e87_p3_paircpu.py',
        'experiments/E087/P03/e87_p3_validate.py',
        'experiments/E087/P04/e87_p4.sh',
        'experiments/E087/P05/e87_p5.sh',
        'experiments/E087/P05/e87_p5_bench.py',
        'experiments/E087/P05/e87_p5_sync.py',
    )
    old_paths = ['code/e56/' + Path(p).name for p in peer_sources]
    tracked = set(sp.check_output(
        ['git','ls-tree','-r','--name-only',rev,'--',*peer_sources,*old_paths],cwd=ROOT,text=True
    ).splitlines())
    missing = [p for p, old in zip(peer_sources, old_paths) if p not in tracked and old not in tracked]
    if missing:
        raise FileNotFoundError(f"Missing E80 sources in {rev}: {missing}")
    extra = [p for p in peer_sources if p in tracked]
    dest.mkdir(exist_ok=False)
    with tempfile.TemporaryFile() as tmp:
        sp.run(['git','archive',rev,'code',*extra],cwd=ROOT,stdout=tmp,check=True)
        tmp.seek(0)
        sp.run(['tar','xf','-','-C',str(dest)],stdin=tmp,check=True)
    frozen=ROOT/'current/L系列实验输出/l45_corner_turn_estimator_20261025/frozen_estimator'
    paths=[frozen/'manifest.json',*(frozen/p for p in json.loads((frozen/'manifest.json').read_text())['files'])]
    paths.extend(BASE/p for p in ['e68/learned_hmcts32/cases.json','e68/learned_hmcts32/models/forecast/best.pt',
        'e71/learned_hmcts32/holdout.json','e74_a/learned_hmcts32/set_1.0_300_741.pt',
        'h80/network_scale_trials/advanced/evader.pt','h80/network_scale_trials/manifest.json',
        'h80/network_scale_trials/models/expanded_small_52/best.pt'])
    paths.extend([CASES/'cases.json',*sorted((CASES/'worlds').glob('*.json')),*sorted((OUT/'D').glob('*.pt'))])
    assert len(list((OUT/'D').glob('*.pt')))==21
    for src in paths:
        dst=dest/src.relative_to(ROOT)
        dst.parent.mkdir(parents=True,exist_ok=True)
        if src.suffix=='.json' and frozen not in src.parents:
            dst.write_text(src.read_text().replace(str(ROOT)+'/','./'))
        else:shutil.copyfile(src,dst)
    so,=(ROOT/'code/cpp/build').glob('bindings.cpython-311-*.so')
    dst=dest/so.relative_to(ROOT)
    dst.parent.mkdir(exist_ok=True,parents=True)
    sp.run(['strip','--strip-debug','-o',str(dst),str(so)],check=True)
    files={str(p.relative_to(dest)):digest(p) for p in sorted(dest.rglob('*')) if p.is_file()}
    (dest/'peer.json').write_text(json.dumps(dict(rev=rev,files=files),sort_keys=True))
    print(dest,rev,len(files),flush=True)


def setup():
    os.chdir(ROOT)
    info=json.loads(PACK.read_text())
    for path,key in info['files'].items():
        if digest(ROOT/path)!=key:raise ValueError(path)
    (BASE/'e76/learned_hmcts32/scratch').mkdir(parents=True,exist_ok=True)
    import torch
    torch.set_num_threads(1)
    from e80_common import m,SEEDS,D_KINDS
    global cases,arms
    cases={c['case']:dict(c,path=str(CASES/'worlds'/(c['case']+'.json'))) for c in m.cases('test')}
    arms={f'{k}_{s}' for s in SEEDS for k in D_KINDS}
    assert len(cases)==200 and len(arms)==21
    return digest(PACK)


def solve(key):
    from e80_sim import eval_case
    name,c=key
    if name not in arms or c not in cases:raise ValueError(key)
    eval_case(cases[c],name)
    return json.loads((OUT/'results'/name/(c+'.json')).read_text())


def serve(n):
    fingerprint=setup()
    with cf.ProcessPoolExecutor(n) as pool:
        print(json.dumps(dict(ready=fingerprint)),flush=True)
        pending={}
        def read_one():
            line=sys.stdin.readline()
            if line:
                key=json.loads(line)
                if key:pending[pool.submit(solve,key)]=key
        for _ in range(n):read_one()
        while pending:
            done,_=cf.wait(pending,return_when=cf.FIRST_COMPLETED)
            for future in done:
                key=pending.pop(future)
                print(json.dumps(dict(key=key,row=future.result()),allow_nan=False),flush=True)
                read_one()


def smoke():
    identity=setup()
    from e80_sim import Receiver,simulate
    from e80_d import actor
    from e80_common import m
    c=next(iter(cases.values()))
    ps={i:actor(c,'predict_771') for i in range(2)}
    simulate(c,ps,Receiver(7),3)
    print(json.dumps(dict(ready=identity,actions=[r[3] for r in m.records(ps)],
        features=[r[1][:,:2].round(4).tolist() for r in m.records(ps)])))


if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('mode',choices=['pack','serve','smoke'])
    arg.add_argument('value',nargs='?')
    args=arg.parse_args()
    if args.mode=='pack':pack(args.value)
    elif args.mode=='smoke':smoke()
    else:serve(int(args.value))
