"""Counterfactual scoring on validation menus only. No collection and no policy updates."""
import torch
from pathlib import Path
import sys

_CRUISE = Path(__file__).resolve().parents[2] / "code" / "legacy_runs"
sys.path.insert(0, str(_CRUISE))

from e82_team import dataset,load_team,SEEDS,OUT
import json
torch.set_num_threads(1)
@torch.no_grad()
def main():
    h,x,y,msg,t=dataset('valid','cpu')
    geo=x[:,:,42]
    assert (geo.argmax(1)==0).all()
    present=msg[:,:,2].sum(1)>0
    target=y[:,:,0]
    informative=(y.max(1).values.min(1).values>0) & (y.sum(2).max(1).values==1)
    print('cases',len(t),int(present.sum()),'disjoint winning sets',int(informative.sum()),'orig',int(target[:,0].sum()))
    rows=[]
    for s in SEEDS:
        net=load_team('J',s)
        j,k=[net(h,x,p) for p in (torch.zeros_like(msg),msg)]
        actual=net(h,x,msg,t)[0].sigmoid()
        err=lambda q:float(((q[1]*q[2][:,:,None]).sum(1)-t[:,0])[present].norm(dim=1).mean())
        val=lambda q:(q[0].sigmoid()*q[2][:,None]).sum(2)
        v,w=val(j),val(k)
        diff=w-v
        flips=lambda a,b:int((a.argmax(1)!=b.argmax(1)).sum())
        wins=lambda scores:int(target[torch.arange(len(t)),scores.argmax(1)].sum())
        r=dict(seed=s,j_error_m=err(j),k_error_m=err(k),mean_shift=float(diff.abs().mean()),
               mean_range_of_shift=float((diff.max(1).values-diff.min(1).values).mean()),
               pure_flips=flips(v,w),mixed_flips=flips(geo+.4*v,geo+.4*w),
               pure_j=wins(v),pure_k=wins(w),mixed_j=wins(geo+.4*v),mixed_k=wins(geo+.4*w),
               pure_actual=wins(actual[:,:,0]),mixed_actual=wins(geo+.4*actual[:,:,0]),
               best_action_changes_on_true_peer_change=flips(actual[:,:,0],actual[:,:,1]),
               forced_switches=flips(actual[informative,:,0],actual[informative,:,1]),
               both_correct=int(y.gather(1,actual.argmax(1,keepdim=True)).squeeze(1)[informative].prod(1).sum()))
        rows.append(r)
        print(r)
    (OUT/'intent_audit.json').write_text(json.dumps(dict(states=len(t),present=int(present.sum()),disjoint=int(informative.sum()),seeds=rows),indent=2))
if __name__=='__main__':main()
