"""Swap CPU samplers at a finished generation only. Run under e87_parallel.sh."""
import os, sys, time, signal, fcntl
from pathlib import Path

# Legacy modules still read their source lists relative to code/legacy_runs.
_CODE = Path(__file__).resolve().parents[3] / "code/legacy_runs"
sys.path.insert(1, str(_CODE))
if __name__ == "__main__":
    os.chdir(_CODE)

import e87_p3_speed as speed
import e87_ext_roll as roll

def launch(arm,pid):
    local=arm in ('A3','A4','A6')
    assert arm in roll.ARMS and local==str(roll.ROOT).startswith('/data2/')
    if local:
        from e87_p3_assist import run
    task=('help_' if local else 'roll_')+arm
    lock=roll.ROOT/(task+'.lock')
    source=roll.ROOT/arm/'771'
    if pid:
        proc=Path('/proc')/str(pid)
        if local:
            source=max((roll.ROOT/'assist'/arm).glob('run-*/'+arm+'/771'),key=lambda p:(p/'collect.json').stat().st_mtime)
        script='e87_p3_assist.py' if local else 'e87_ext_roll.py'
        def check():
            argv=(proc/'cmdline').read_bytes().split(b'\0')
            assert argv[:4]==[b'python',b'-u',script.encode(),arm.encode()]
            assert (proc/'fd/9').resolve()==lock and (proc/'cwd').resolve()==Path.cwd()
            assert proc.stat().st_uid==os.getuid()
        check()
        roll.networks(arm)[0].load_state_dict(roll.torch.load(sorted(source.glob('policy_*.pt'))[-1],
                                                weights_only=True,map_location='cpu')['actor'])
        print(time.ctime(),'waiting for boundary',arm,pid)
        for _ in range(15000):
            row=roll.read(source/'collect.json')
            if row['phase']=='complete':return
            if row['phase']=='waiting_for_update' and not (source/('policy_%05d.pt'%row['batch'])).exists():
                check()
                assert (source/'ready'/('%05d.json'%(row['batch']-1))).exists()
                os.kill(pid,signal.SIGINT)
                print(time.ctime(),'handoff',arm,row['batch'],row['steps'])
                break
            time.sleep(.04)
        else: raise TimeoutError(arm)
    with lock.open('a') as f:
        signal.alarm(60)
        fcntl.flock(f,fcntl.LOCK_EX)
        signal.alarm(0)
        print(time.ctime(),'starting optimized collection',arm)
        roll.fast=speed.fast
        if local:
            run(arm,0)
        else:
            roll.torch.set_num_threads(1)
            roll.torch.set_num_interop_threads(1)
            roll.collect(arm,771,100000)

if __name__=='__main__':
    launch(sys.argv[1],int(sys.argv[2]))
