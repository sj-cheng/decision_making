"""Pick by free memory at allocation, with utilization as the tiebreaker."""
import os
import subprocess

def cards():
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    parsed=[]
    for line in rows.splitlines():
        idx,uuid,free,util=map(str.strip,line.split(','))
        parsed.append((int(free),-int(util),int(idx),uuid))
    return sorted(parsed,reverse=True)


def select():
    import torch
    if torch.cuda.is_initialized():
        raise RuntimeError('select GPU before CUDA initialization')
    free,neg_util,idx,uuid=cards()[0]
    if free<2500:
        print('CPU fallback, max free MiB',free,flush=True)
        return 'cpu'
    os.environ['CUDA_VISIBLE_DEVICES']=uuid
    print('selected physical GPU',idx,'free MiB',free,'utilization',-neg_util,flush=True)
    return 'cuda' if torch.cuda.is_available() else 'cpu'


if __name__=='__main__':
    print([(k,f,-u) for f,u,k,_ in cards()])
