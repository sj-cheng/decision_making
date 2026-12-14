"""Check E code paths against frozen logs. No optimizer updates, new episodes or checkpoints."""
from unittest.mock import patch
from e80_e import SEEDS,torch,actor,fit,methods,policy,samples,ckpt,load,e,old,final_k


def check():
    torch.set_num_threads(1)
    s=SEEDS[0]
    assert set(methods(1))=={4,5,6,9,10,11,12}
    assert set(methods(7))==set(range(7,13))
    assert all(len(old.starts(i))==48 for i in range(1,25))
    for i in (2,3,7,8):
        assert ckpt(i,s,6).exists()
    for i in (4,5,6,7,8,9,10,11,12):
        # Shape and log probability checks only. Reuse E79 first-round records.
        arrays=samples(4,s,1,limit=2)
        if i in (6,10):
            mock=policy(i).eval()
            h,x,n,j,lp,ret,teacher=[torch.from_numpy(z) for z in arrays]
            with torch.no_grad():
                valid=torch.where((n>1)&(j>=0))[0]
                z=mock(h[valid],x[valid,:8],torch.arange(8)[None]<n[valid,None])
                lp[valid]=torch.distributions.Categorical(logits=z).log_prob(j[valid]).to(lp.dtype)
            with patch('e80_e.actor',return_value=mock):fit(i,s,1,arrays,'cpu',True)
        elif i in (7,8):
            net=actor(i,s,6)
            h,x,n,j,lp,ret,teacher=[torch.from_numpy(z) for z in arrays]
            with torch.no_grad():
                valid=torch.where((n>1)&(j>=0))[0]
                z=net(h[valid],x[valid,:8],torch.arange(8)[None]<n[valid,None])
                lp[valid]=torch.distributions.Categorical(logits=z).log_prob(j[valid]).to(lp.dtype)
            fit(i,s,7,arrays,'cpu',True)
        else:fit(i,s,1,arrays,'cpu',True)
        print('checked',i,flush=True)


if __name__=='__main__':check()
