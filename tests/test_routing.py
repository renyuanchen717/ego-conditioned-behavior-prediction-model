import unittest
import torch
from erd6.routing import route

class RoutingTests(unittest.TestCase):
    def test_direction_unknown_self_and_probability_bypass(self):
        native=torch.zeros(1,5,6,80,2)
        prob=torch.full((1,5,6),1/6)
        conditional={'new':torch.ones_like(native),'probability':torch.softmax(torch.arange(6.).expand(1,5,6),-1)}
        out=route(native,prob,conditional,torch.tensor([[0,1,2,-1,0]]),torch.tensor([10]),torch.tensor([[11,9,12,13,10]]))
        self.assertEqual(out['conditional_active'].tolist(),[[True,True,False,False,False]])
        self.assertTrue(torch.equal(out['trajectories'][:,2:],native[:,2:]))
        self.assertTrue(torch.equal(out['probabilities'][:,2:],prob[:,2:]))
        self.assertTrue(torch.equal(out['trajectories'][:,:2],conditional['new'][:,:2]))
if __name__=='__main__': unittest.main()
