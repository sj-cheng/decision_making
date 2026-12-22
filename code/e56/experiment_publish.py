"""Publish secondary evaluation records under <experiment>/<worker> in one archive."""
import argparse
import fcntl
import gzip
import json
from pathlib import Path
import re
import subprocess as sp
import time

BRANCH='experiment-results'
ROOT=Path(__file__).resolve().parents[2]
repo=ROOT/'current'/BRANCH


def git(*args):
    return sp.check_output(['git',*args],cwd=repo,text=True,timeout=90).strip()


def publish(remote,source,folder):
    if not (repo/'.git').exists():
        sp.run(['git','clone','--single-branch','--branch',BRANCH,remote,str(repo)],check=True,timeout=120)
    if git('branch','--show-current')!=BRANCH:raise RuntimeError('wrong results branch')
    target=repo/folder
    target.mkdir(exist_ok=True,parents=True)
    index=target/'index.json'
    sent=json.loads(index.read_text()) if index.exists() else {}
    update=[]
    for p in sorted(source.glob('results/*/*.json')) + sorted(source.glob('E/results/*/*.json')):
        key=p.parent.name+'/'+p.name
        if key in sent:continue
        row=json.loads(p.read_text())
        if row.get('host')!='secondary':continue
        if (row['arm'],row['case'])!=(p.parent.name,p.stem):raise ValueError(key)
        update.append((key,row))
    if update:
        path=target/f'batch_{len(sent):05d}.jsonl.gz'
        with gzip.open(path,'wt') as f:
            for key,row in update:
                print(json.dumps(row,allow_nan=False),file=f)
                sent[key]=path.name
        tmp=index.with_suffix('.tmp')
        tmp.write_text(json.dumps(sent,sort_keys=True,indent=2)+'\n')
        tmp.replace(index)
    if sent:
        git('add','--',str(folder/'index.json'),str(folder/'batch_*.jsonl.gz'))
        if git('diff','--cached','--name-only','--',str(folder)):
            git('commit','-m',f'{folder}: {len(sent)} evaluated episodes','--',str(folder))
        sha=git('rev-parse','HEAD')
        stamp=repo/'.git'/'published_sha'
        if not stamp.exists() or stamp.read_text()!=sha:
            git('push',remote,'HEAD:refs/heads/'+BRANCH)
            stamp.write_text(sha)
            print('published',folder,len(sent),sha,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('remote')
    parser.add_argument('source',type=Path)
    parser.add_argument('experiment')
    parser.add_argument('--worker',default='titan')
    parser.add_argument('--watch',action='store_true')
    parser.add_argument('--complete',type=Path,required=True,help='final completion marker relative to source')
    args=parser.parse_args()
    if not all(re.fullmatch('[a-zA-Z0-9_-]+',s) for s in (args.experiment,args.worker)):
        parser.error('invalid experiment or worker')
    folder=Path(args.experiment)/args.worker
    if args.complete.is_absolute() or '..' in args.complete.parts:
        parser.error('completion marker must be inside the experiment directory')
    if args.experiment=='E80' and args.complete!=Path('E/complete.json'):
        parser.error('E80 publication requires completion of E1 through E12')
    marker=args.source/args.complete
    if not marker.is_file():
        if not args.watch:parser.error(f'experiment unfinished: {marker}')
        print('waiting for final completion',marker,flush=True)
        while not marker.is_file():
            time.sleep(60)
    while True:
        try:
            with (repo.parent/'publish.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                publish(args.remote,args.source,folder)
            break
        except (sp.SubprocessError,OSError) as exc:
            if not args.watch:raise
            print('retry',exc,flush=True)
        time.sleep(300)
