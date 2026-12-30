"""Stream independent trajectory checks, then build the paired P0 report."""
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(1, str(Path(__file__).resolve().parents[3] / "code/e56"))

from e87_body_replay import load_run
from e87_p0_report import ROOT, matched_keys

OUT = ROOT/'P0_screen_v1'


def verify(path):
    result = load_run(path)['summary']
    assert result['arm']==path.parent.name
    assert str(result['seed'])+'_'+result['case']==path.name
    return path.parent.name, path.name


def run():
    manifest=json.loads((OUT/'manifest.json').read_text())
    keys=matched_keys(manifest)
    waiting={OUT/'episodes'/arm/k for arm in manifest['arms'] for k in keys}
    total=len(waiting)
    live=set()
    with ProcessPoolExecutor(4) as pool:
        while waiting or live:
            for path in sorted(waiting):
                if len(live)>=12:
                    break
                if path.is_dir():
                    live.add(pool.submit(verify,path))
                    waiting.remove(path)
            if not live:
                status=json.loads((OUT/'progress.json').read_text())
                if time.time()-status['time']>600 or (status['failed'] and not status['running']):
                    raise RuntimeError('P0 batch stale or failed')
                time.sleep(3)
                continue
            complete,live=wait(live,return_when=FIRST_COMPLETED)
            for f in complete:
                print('verified',*f.result(),flush=True)
            tmp=OUT/'audit.tmp'
            tmp.write_text(json.dumps(dict(verified=total-len(waiting)-len(live),total=total,time=time.time())))
            tmp.replace(OUT/'audit.json')
    subprocess.run([sys.executable,str(Path(__file__).with_name('e87_p0_report.py')),str(OUT)],check=True)


if __name__=='__main__':
    with (OUT/'audit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
