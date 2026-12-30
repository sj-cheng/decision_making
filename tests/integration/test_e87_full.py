from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

CODE = Path(__file__).resolve().parents[2] / 'code'
sys.path[:0] = [str(CODE), str(CODE / 'legacy_runs')]

from e87_full_eval import SwitchingCar, P0Car, panel, SCREEN, read
from e87_full_train import team_loss


class AdaptationTest(unittest.TestCase):
    def test_pairing_and_pilot_disjoint(self):
        items=panel()
        self.assertEqual(len({k for k,s,c in items}),120)
        self.assertEqual(len({c['case'] for k,s,c in items}),40)
        seen={k.split('_',1)[1] for k in read(SCREEN/'manifest.json')['keys']}
        self.assertFalse({c['case'] for k,s,c in items}&seen)
        for name in {c['case'] for k,s,c in items}:
            self.assertEqual({s for k,s,c in items if c['case']==name},{771,772,773})

    def test_local_switch(self):
        car=SwitchingCar.__new__(SwitchingCar)
        car.original,car.adapted=object(),object()
        car.planner=SimpleNamespace()
        with patch.object(P0Car,'propose',return_value=(None,None,{})):
            for ids in (set(),{0},{1},{0,1}):
                o=SimpleNamespace(belief=SimpleNamespace(captured=ids))
                _,_,info=car.propose(o,[])
                self.assertIs(car.planner.brain,car.adapted if len(ids)==1 else car.original)
                self.assertEqual(info['adapted'],len(ids)==1)

    def test_penalties_and_gradients(self):
        pred=torch.zeros(1,2,2,requires_grad=True)
        far=torch.tensor([[[5.,4.],[4.,3.]]])
        box=torch.tensor([[[[1.,2.],[1.,2.]]]])
        def score(x, other=far):
            return team_loss(pred,torch.zeros_like(pred),torch.tensor([x]),box,other,torch.ones(1))
        self.assertEqual(score([[0.,0.],[0.,1.]]).item(),0)
        for value in (score([[0.,0.],[0.,.5]]),score([[0.,0.],[.9,1.1]]),
                      score([[0.,0.],[9.1,1.]]),score([[5.,4.2],[0.,0.]])):
            self.assertGreater(value.item(),0)
            grad=torch.autograd.grad(value,pred)[0]
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.norm().item(),0)


if __name__=='__main__':
    unittest.main()
