from pathlib import Path
import sys
import unittest
import numpy as np
import torch

CODE = Path(__file__).resolve().parents[2] / 'code'
sys.path[:0] = [str(CODE), str(CODE / 'legacy_runs')]

from e87_joint_teacher import Routes,choose_pair,ranking,hold,BUFFER
from e87_scale_train import Replay,objective,STAGES
from e87_body_motion import HZ
from solvers.disc_geometry import static_clear


def option(track):
    return (track,'test',[1.,1.],track[HZ,0],0.)


class JointTest(unittest.TestCase):
    def test_wall_detour(self):
        boxes=np.array([[[-.5,.5],[-2.,2.]]])
        graph=Routes(boxes)
        p=np.array([-2.,0.])
        q,d=graph.waypoint(p,np.array([2.,0.]))
        self.assertGreater(d,4.)
        self.assertTrue(static_clear(np.stack([p,q]),boxes,BUFFER))

    def test_avoid_crossing_even_with_clear_endpoints(self):
        a=hold(np.array([-1.,0.]))
        b=hold(np.array([1.,0.]))
        x=a.copy()
        y=b.copy()
        x[:,0,0]=np.linspace(-1.,1.,len(x))
        y[:,0,0]=-x[:,0,0]
        i,j,gap=choose_pair([option(x),option(a)],[option(y),option(b)],np.array([[0.,1.],[1.,3.]]))
        self.assertEqual((i,j),(1,1))
        self.assertGreater(gap,.05)

    def test_team_prefers_distinct_sides(self):
        a=option(hold([2.,0.]))
        b=option(hold([-2.,0.]))
        scores=ranking([a],[a,b],np.zeros((2,2)),[0],np.empty((0,2,2)))
        self.assertLess(scores[0,1],scores[0,0])

    def test_distinct_assignments(self):
        a=list(option(hold([2.,0.])))
        b=list(option(hold([-2.,0.])))
        a[2]=[1.,8.]
        b[2]=[8.,1.]
        scores=ranking([a],[a,b],np.zeros((2,2)),[0,1],np.empty((0,2,2)))
        self.assertLess(scores[0,1],scores[0,0])


class StreamingTest(unittest.TestCase):
    def test_history_stays_in_episode(self):
        r=Replay('cpu',2)
        r.index[:]=torch.tensor([[0,3],[3,7]])
        r.frames[:10]=torch.arange(10.)[:,None,None]
        r.future[:10].zero_()
        r.boxes.zero_()
        r.success.zero_()
        x,y,*_=r.batch(torch.tensor([1,1,1]),torch.tensor([0.,.2,.99]))
        self.assertEqual(x[::2,:,0].tolist(),[[3.,3.,3.,3.],[4.,4.,3.,4.],[6.,7.,8.,9.]])
        self.assertEqual(y.shape,(3,2,2))

    def test_success_weight_and_grad(self):
        y=torch.zeros(2,2,2)
        pred=y.clone()
        pred[0]=1.
        pred.requires_grad_(True)
        args=[pred,y,y,torch.full((2,1,2,2),8.),y+4.,torch.tensor([1.,0.])]
        self.assertGreater(objective('A3',*args).item(),objective('A2',*args).item())
        objective('A4',*args).backward()
        self.assertTrue(torch.isfinite(pred.grad).all())

    def test_schedule(self):
        self.assertEqual(STAGES[-1],(5000,50000))
        self.assertTrue(all(i<=k and j<l for (i,j),(k,l) in zip(STAGES,STAGES[1:])))


if __name__=='__main__':
    unittest.main()
