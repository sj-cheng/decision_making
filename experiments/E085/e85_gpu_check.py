"""Read-only GPU microbenchmark on real E85 training candidates, including data transfer."""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "code/legacy_runs"))

import ctypes as ct
import time
import e85_data as d
from e85_fast import ev,basis,optimized,trial,np,njit,safe,sampled
from e83_models import torch

@njit(cache=True,fastmath=False)
def cpu(c,b,boxes):
    out=np.empty((len(c),3,b.shape[1],2))
    bad=np.empty(len(c),np.int32)
    for i in range(len(c)):
        out[i]=sampled(c[i],b)
        bad[i]=not safe(out[i,0],boxes)
    return out,bad

def run(lib):
    rows=d.e.read(d.OUT/'10000/extra/cases.json')
    c=rows[0]
    r=[]
    with optimized(audit=True,record=r) as counts:trial(c,2)
    print('exact CPU checks',counts)
    boxes=np.ascontiguousarray(d.e.read(Path(c['path']))['map'],dtype='d').reshape(-1,2,2)
    C=np.ascontiguousarray(r)
    B=basis(2.,.02)
    print('tracks',C.shape,'boxes',boxes.shape)
    assert len(C)>=1024
    src,yy,zz,gpu=engine(lib,boxes,len(C))
    src.copy_(torch.from_numpy(C))
    def med(f,reps):
        ts=[]
        for _ in range(5):
            t=time.perf_counter()
            for i in range(reps):f()
            ts.append((time.perf_counter()-t)*1e6/reps)
        return round(float(np.median(ts)),2)
    gpu(len(C))
    out,bad=cpu(C,B,boxes)
    assert np.array_equal(yy.numpy().view('uint64'),out.view('uint64'))
    assert np.array_equal(zz.numpy(),bad)
    print('GPU vs compiled CPU exact, rejected',bad.sum())
    for n in (1,24,128,1024):
        print('batch,cpu_us,gpu_us',n,med(lambda:cpu(C[:n],B,boxes),max(2,256//n)),med(lambda:gpu(n),max(10,512//n)))

def engine(lib,boxes,size):
    B=basis(2.,.02)
    assert B.shape==(3,101,6) and boxes.shape[1:]==(2,2) and boxes.dtype==np.float64
    fn=ct.CDLL(lib).run
    P,I=ct.c_void_p,ct.c_int
    fn.argtypes=[P,P,P,I,I,P,P,I,P]
    fn.restype=I
    b=torch.from_numpy(B).cuda()
    rect=torch.from_numpy(np.ascontiguousarray(boxes)).cuda()
    stream=torch.cuda.current_stream().cuda_stream
    src=torch.empty((size,2,6),dtype=torch.float64,pin_memory=True)
    x=torch.empty_like(src,device='cuda')
    y=torch.empty((size,3,B.shape[1],2),dtype=torch.float64,device='cuda')
    z=torch.empty(size,dtype=torch.int32,device='cuda')
    yy=torch.empty_like(y,device='cpu',pin_memory=True)
    zz=torch.empty_like(z,device='cpu',pin_memory=True)
    def gpu(n):
        assert 0<n<=size
        x[:n].copy_(src[:n],non_blocking=True)
        rc=fn(x.data_ptr(),b.data_ptr(),rect.data_ptr(),len(rect),B.shape[1],y.data_ptr(),z.data_ptr(),n,stream)
        if rc:raise RuntimeError(rc)
        yy[:n].copy_(y[:n],non_blocking=True)
        zz[:n].copy_(z[:n],non_blocking=True)
        torch.cuda.synchronize()
    return src,yy,zz,gpu


def edge_cases(lib):
    """Exercise boundary contacts, segment crossings and near-parallel movement."""
    box=np.array([[[.004,.006],[-.5,.5]]],dtype=np.float64)
    c=np.zeros((10,2,6))
    c[0,0,1]=1.
    c[1,0,0]=.004
    c[2,0,0]=np.nextafter(.004,0.)
    c[3,0,0]=9.
    c[4,0,0]=np.nextafter(9.,10.)
    c[5,0,0]=.006
    c[6,0,1]=1.
    c[6,1,0]=.5
    c[7,0,1]=1.
    c[7,1,0]=np.nextafter(.5,1.)
    c[8,0,0]=-.005
    c[8,0,1]=1.e-14
    c[9,0,0]=.005
    c[9,1,0]=-1.
    c[9,1,1]=1.
    src,y,z,launch=engine(lib,box,len(c))
    src.copy_(torch.from_numpy(c))
    launch(len(c))
    a,b=cpu(c,basis(2.,.02),box)
    assert np.array_equal(y.numpy().view('uint64'),a.view('uint64'))
    assert np.array_equal(z.numpy(),b)
    assert b.tolist()==[1,1,0,0,1,1,1,0,0,1]
    print('10 boundary cases exact')

if __name__=='__main__':
    edge_cases(sys.argv[2])
    run(sys.argv[2])
