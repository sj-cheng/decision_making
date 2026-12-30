"""Use available 4090 slots once full data exist. A busy host can fall back to Titan after R5."""
from e87_r_dispatch import OUT,SSH,PEER,save
from pathlib import Path
import subprocess,time

def free():
    result=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu',
                                    '--format=csv,noheader,nounits'],text=True)
    return {i:(m,u) for i,m,u in (map(int,row.split(',')) for row in result.strip().splitlines())
            if m>=9000 and u<25}

def main():
    pending={771,772,773}
    local={}
    remote={}
    retry={}
    while pending or local or remote:
        for gpu,(s,p) in list(local.items()):
            if p.poll() is None: continue
            if p.returncode or not (OUT/f'exports/R4_{s}.pt').exists():
                retry[s]=retry.get(s,0)+1
                pending.add(s)
            del local[gpu]
        for s in list(remote):
            if (OUT/f'exports/R4_{s}.pt').exists(): del remote[s]
        pending={s for s in pending if not (OUT/f'exports/R4_{s}.pt').exists()}
        if pending and (OUT/'cache/50000.json').exists():
            slots=free()
            for _ in range(2):
                time.sleep(4)
                slots={i:m for i,m in free().items() if i in slots and i not in local}
            for i in sorted(slots,key=lambda j:-slots[j][0]):
                options=[s for s in sorted(pending) if retry.get(s,0)<2]
                if not options: break
                s=options[0]
                pending.remove(s)
                local[i]=(s,subprocess.Popen(['bash',str(Path(__file__).with_name('e87_r.sh')),f'fitR4_{s}',str(i),'e87_r_fit.py',str(s),'R4']))
            for s in list(pending):
                if not (OUT/f'exports/R5_{s}.pt').exists(): continue
                src=str(Path(__file__).resolve().parent).replace('/data2/','/data1/')
                cmd=f"cd {src} && tmux new-session -d -s e87R5extra{s} 'bash e87_r.sh fitR4_{s} {s-771} e87_r_fit.py {s} R4'"
                if subprocess.run(SSH+[PEER,cmd]).returncode==0:
                    pending.remove(s)
                    remote[s]=s-771
        save('status/R4_pool.json',dict(time=time.time(),waiting=sorted(pending),local={i:s for i,(s,p) in local.items()},remote=remote))
        time.sleep(20)
if __name__=='__main__': main()
