"""Collect completed Titan experiments in batches. Never schedule a simulation here."""
import fcntl
import shlex
import subprocess as sp
import sys
import time
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

import e80_e as E
from e80_peer import ROOT as REPO, digest

SSH=['ssh','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o',
     'UserKnownHostsFile='+str(Path.home()/'.ssh/e80_known_hosts'),
     '-o','ConnectTimeout=10','-o','ServerAliveInterval=30','-o','ServerAliveCountMax=3']


def files(k):
    """Explicit allowlist: no master-owned outputs or old mixed samples."""
    if k in (6,25):
        arms=(1,) if k==6 else (7,8)
        cases=E.m.cases('test')
        for i in arms:
            for s in E.SEEDS:
                for c in cases:
                    yield E.eval_folder(i,s)/(c['case']+'.json')
    else:
        for i in (7,8):
            for s in E.SEEDS:
                yield E.ckpt(i,s,k)
                yield E.ROOT/'updates'/f'E{i}_{s}_{k}.json'
                for c in E.old.starts(k):
                    yield E.archive(i,s,k,c)


def collect(host,remote,k):
    paths=list(files(k))
    names=[str(p.relative_to(E.ROOT)) for p in paths]
    if len(set(names))!=len(names):raise ValueError('duplicate output')
    # Wait on Titan without repeated SSH polling. The update file follows the checkpoint.
    marker={6:'titan6.json',25:'titan24.json'}.get(k,f'updates/E8_{E.SEEDS[-1]}_{k}.json')
    cmd=(f'cd {shlex.quote(remote)} && while ! test -f {marker}; do sleep 30; done && xargs sha256sum')
    print('waiting for',marker,flush=True)
    hashes=sp.check_output([*SSH,host,cmd],input='\n'.join(names)+'\n',text=True)
    expected={name:sha for sha,name in (line.split() for line in hashes.splitlines())}
    if set(expected)!=set(names):raise ValueError('incomplete remote manifest')
    sp.run(['rsync','-a','--ignore-existing','--files-from=-','-e',shlex.join(SSH),
            host+':'+remote+'/',str(E.ROOT)+'/'],input='\n'.join(names)+'\n',text=True,check=True)
    for name,p in zip(names,paths):
        if digest(p)!=expected[name]:raise ValueError(f'conflicting output, kept both originals: {name}')
    stage=24 if k==25 else k
    key=f'verified{stage}' if k in (6,25) else f'titan-round{k}'
    E.e.save(E.ROOT/(key+'.json'),dict(files=len(paths),hashes=expected))
    print('verified',key,len(paths),flush=True)


def main(host,repo):
    if E.IS_TITAN:raise RuntimeError('run collector on leader')
    remote=repo.rstrip('/')+'/'+str(E.ROOT.relative_to(REPO))
    for k in range(6,26):
        while True:
            try:
                collect(host,remote,k)
                break
            except sp.CalledProcessError as exc:
                print('transfer failed, retrying',exc,flush=True)
                time.sleep(60)


if __name__=='__main__':
    with (E.OUT/'E-peer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main(*sys.argv[1:])
