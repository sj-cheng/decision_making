"""Adversarial capture geometry, memory isolation, and A5F budget regression."""
from dataclasses import replace
import numpy as np
import torch
import e87_p6_ext as ext
import e87_p6_nte_repair as fix
from e87_p1.api import LocalView,Track
from e49_rules import capture_pairs


def check():
    blank = np.empty((0,2))
    v = LocalView(0,0.,[0.,0.],[0.,0.],[0.,0.],0.,np.arange(256)*np.pi/128.,
                  np.full(256,10.),blank,blank,None,(),())
    target = Track(0,0.,[.85,0.],[0.,0.])
    seen = replace(v,targets=(target,))
    w = ext.weight('A5F',771)
    net = ext.ev.network('A5F',w)
    for i,view in enumerate((v,seen,replace(v,captured=(0,),detections=[[1.5,0.]]))):
        rng = np.random.default_rng(i)
        expected = ext.nte.base.search(view,net,rng,0.,level=3)[1]
        actual,stats = ext.nte.search(view,net,np.random.default_rng(i),32,ext.nte.base.Model(view,3))
        np.testing.assert_array_equal(actual,expected)
        assert stats['simulations']==32 and stats['depth']<=5
    print('A5F seed 771, 32 simulations, three action vectors identical to P4')

    model = fix.Factory()(seen)
    child = model.move(model.top,np.zeros((4,2)))
    assert child.s[0,5] == -1
    assert (0,2) in model.pairs
    assert model.move(child,np.zeros((4,2))).s[0,5] == -1
    policy = ext.nte.Policy(net,771000,32,fix.Factory())
    policy.propose(seen)
    assert policy.stats['predicted_hits']>0 and policy.stats['before_end']>0
    factory = fix.Factory()
    absent = replace(v,captured=(0,))
    assert not len(factory(absent).contacts)
    for t in (1,2):
        assert len(factory(replace(absent,time=t,detections=[[2.,0.]])).contacts)==1
    assert factory(replace(absent,time=3)).diagnostics['retained']==1
    assert factory(replace(absent,time=4)).diagnostics['retained']==1
    assert not len(factory(replace(absent,time=5)).contacts)
    assert not len(fix.Factory()(absent).contacts)
    print('Anonymous stationary contact retained across two missing reports then expired')

    paths = np.zeros((4,101,2))
    status = np.array([1.,0.,1.,0.])
    paths[0,:,0] = 1.
    assert fix.matches(paths,status,blank)[0][0] == -1
    paths[0,:,0] = .9
    assert fix.matches(paths,status,np.array([[.45,0.]]))[0][0] == -1
    paths[0,:,0] = np.linspace(-1.,1.,101)
    paths[0,:,1] = .8
    k = fix.matches(paths,status,blank)[0][0]
    assert 0 < k < 100
    paths[0] = [.9,0.]
    paths[1] = [-.8,0.]
    status[1] = 1.
    assert fix.matches(paths,status,blank)[0].tolist() == [1,0]
    paths[1] = [-.9,0.]
    assert fix.matches(paths,status,blank)[0].tolist() == [0,1]
    paths[3] = [-1.6,0.]
    status[3] = 1.
    assert fix.matches(paths,status,blank)[0].tolist() == [0,0]
    print('Strict threshold, local obstruction, mid-cycle, distance priority, ties, one-to-one passed')

    rng = np.random.default_rng(876)
    checked = 0
    for _ in range(150):
        p = rng.uniform(-1.8,1.8,(4,2))
        velocity = rng.uniform(-.6,.6,(4,2))
        paths = p[:,None,:]+velocity[:,None,:]*np.linspace(0,1,101)[None,:,None]
        if any(np.min(np.linalg.norm(paths[i]-paths[j],axis=1)) < .6 for i in range(4) for j in range(i)):
            continue
        live = np.ones(2,dtype=bool)
        hit, by = fix.matches(paths,status,blank)
        truth = np.full((2,2),-1,dtype=int)
        for k,xy in enumerate(paths.transpose(1,0,2)):
            for i,j in capture_pairs(xy[2:],xy[:2],[True,True],live,[]):
                live[j] = False
                truth[:,j] = k,i+2
        np.testing.assert_array_equal(np.stack([hit,by]),truth)
        checked += 1
    assert checked>30
    print(checked,'random non-overlapping unoccluded trajectories agree with E49 samples and IDs')


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    check()
