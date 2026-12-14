"""Archive validated secondary records only, outside the source history."""
import argparse
import fcntl
import gzip
import json
import subprocess as sp
import time
from e80_peer import OUT,ROOT

BRANCH='results/e80-titan'
repo=OUT/'titan-archive'


def git(*args):
    return sp.check_output(['git',*args],cwd=repo,text=True,timeout=90).strip()


def publish(remote):
    repo.mkdir(exist_ok=True)
    if not (repo/'.git').exists():
        git('init','-q')
        git('symbolic-ref','HEAD','refs/heads/'+BRANCH)
        for field in ('name','email'):
            git('config','user.'+field,sp.check_output(['git','config','user.'+field],cwd=ROOT,text=True).strip())
    index=repo/'index.json'
    sent=json.loads(index.read_text()) if index.exists() else {}
    update=[]
    for p in sorted((OUT/'results').glob('*/*.json')):
        key=p.parent.name+'/'+p.name
        if key in sent:continue
        row=json.loads(p.read_text())
        if row.get('host')!='secondary':continue
        if (row['arm'],row['case'])!=(p.parent.name,p.stem):raise ValueError(key)
        update.append((key,row))
    if update:
        path=repo/f'batch_{len(sent):05d}.jsonl.gz'
        with gzip.open(path,'wt') as f:
            for key,row in update:
                print(json.dumps(row,allow_nan=False),file=f)
                sent[key]=path.name
        index.write_text(json.dumps(sent,sort_keys=True,indent=2)+'\n')
        (repo/'README.md').write_text('# E80 Titan results\n\nOnly secondary-host D trials are included. Group by arm and case. Do not pool latency with other hardware. Each batch is gzip-compressed JSON Lines.\n')
        git('add','--','README.md','index.json','batch_*.jsonl.gz')
        git('commit','-m',f'E80 Titan: {len(sent)} evaluated episodes')
    if sent:
        sha=git('rev-parse','HEAD')
        stamp=OUT/'published_titan.txt'
        if not stamp.exists() or stamp.read_text()!=sha:
            git('push',remote,'HEAD:refs/heads/'+BRANCH)
            stamp.write_text(sha)
            print('published',len(sent),sha,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('remote')
    parser.add_argument('--watch',action='store_true')
    args=parser.parse_args()
    with (OUT/'titan-publish.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            try:
                finished=(OUT/'dispatch_done.json').is_file() or (OUT/'sim_complete.json').is_file()
                publish(args.remote)
                if finished or not args.watch:break
            except (sp.SubprocessError,OSError) as exc:
                if not args.watch:raise
                print('retry',exc,flush=True)
            time.sleep(300 if (OUT/"published_titan.txt").exists() else 15)
