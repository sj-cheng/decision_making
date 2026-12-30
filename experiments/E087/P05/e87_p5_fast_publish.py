"""Publish a validated final NTE checkpoint immediately, alongside the regular minute poll."""
import os,sys,shlex,subprocess,time
from pathlib import Path

# Legacy modules still read their source lists relative to code/legacy_runs.
_CODE = Path(__file__).resolve().parents[3] / "code/legacy_runs"
sys.path.insert(1, str(_CODE))
if __name__ == "__main__":
    os.chdir(_CODE)

from e87_p5_sync import SSH,HOST,REMOTE,ROOT,source,sync,sha,read,write,torch
from concurrent.futures import ThreadPoolExecutor
def watch(seed):
    suff='train/A5F/A5/'+str(seed)
    dst=ROOT/'titan'/suff
    temp=ROOT/'boost'/('publish_'+str(seed))
    temp.mkdir(exist_ok=True,parents=True)
    cmd='cd '+shlex.quote(REMOTE+'/'+suff)+' && while ! test -f checkpoint_100000.json || ! grep -Eq '+shlex.quote('"complete": *true')+' fit.json; do sleep 1; done'
    while not (dst/'complete.json').exists():
        try:
            subprocess.run(SSH+['-oServerAliveInterval=15',HOST,cmd],check=True,timeout=4800)
            sync('--include=checkpoint_*','--include=manifest.json','--include=fit.json','--include=collect.json','--exclude=*',source(suff+'/'),str(temp)+'/')
            fit=read(temp/'fit.json')
            if not fit['complete'] or read(temp/'collect.json')['steps']!=fit['steps']:
                time.sleep(1)
                continue
            manifest=read(temp/'manifest.json')
            assert manifest['seed']==seed and manifest['goal']==100000 and manifest['level']==3
            assert sha(temp/'manifest.json')==sha(dst/'manifest.json')
            assert all(sha(Path(k))==v for k,v in manifest['sources'].items())
            for n in (30000,100000):
                info=read(temp/f'checkpoint_{n}.json')
                file=temp/f'checkpoint_{n}.pt'
                assert info['previous_steps']<n<=info['steps'] and info['seed']==seed
                assert info['manifest']==sha(dst/'manifest.json') and sha(file)==info['sha256']
                model=torch.load(file,weights_only=True,map_location='cpu')
                assert (model['arm'],model['seed'],model['steps'])==('A5',seed,info['steps'])
            assert info['steps']==fit['steps']
            for item in temp.glob('checkpoint_*'):
                dest=dst/item.name
                if not dest.exists():
                    try:os.link(item,dest)
                    except FileExistsError:pass
                assert sha(item)==sha(dest)
            proof=dict(seed=seed,sha256=info['sha256'],steps=info['steps'])
            if not (dst/'complete.json').exists():write(dst/'complete.json',proof)
            assert read(dst/'complete.json')==proof
            print(time.ctime(),seed,'delivered',proof)
            break
        except (OSError,subprocess.SubprocessError) as e:
            print(time.ctime(),seed,repr(e))
            time.sleep(5)
if __name__=='__main__':
    print(time.ctime(),'awaiting verified model releases',flush=True)
    with ThreadPoolExecutor(2) as pool:list(pool.map(watch,(772,773)))
