"""CPU checks of hip alignment dead band, smooth gates, and reward units."""
import importlib.util
from pathlib import Path
import unittest
import torch

path = Path(__file__).resolve().parents[2] / 'source/B2_Lab/B2_Lab/tasks/direct/b2_modes/hip_alignment.py'
spec = importlib.util.spec_from_file_location('hip_alignment', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class HipAlignmentTests(unittest.TestCase):
    def reward(self, q, u=1., h=.85):
        q = torch.tensor(q, dtype=torch.float64)
        u = torch.as_tensor(u, dtype=q.dtype).expand(q.shape[0])
        h = torch.as_tensor(h, dtype=q.dtype).expand(q.shape[0])
        return module.hip_alignment_reward_rate(q, u, h, target=0., tolerance=.1, scale=-2.,
                                               upright_range=(.8,.95), height_range=(.65,.8))

    def test_deadband_and_both_legs(self):
        torch.testing.assert_close(self.reward([[0,0],[.1,-.1],[.5,-.5],[.5,0]]),
                                   torch.tensor([0.,0.,-.64,-.32], dtype=torch.float64))

    def test_gate_edges_and_midpoints(self):
        q = [[.5,-.5]] * 6
        actual = self.reward(q, u=[0,.8,1,1,.875,.95], h=[.85,.85,.65,.725,.725,.8])
        torch.testing.assert_close(actual, torch.tensor([0.,0.,0.,-.32,-.16,-.64],dtype=torch.float64))

    def test_monotone_and_dt(self):
        values = self.reward([[.5,-.5]] * 101, u=torch.linspace(.8,.95,101,dtype=torch.float64))
        self.assertTrue((values[1:] <= values[:-1]).all())
        torch.testing.assert_close(self.reward([[.5,-.5]]) * .02, torch.tensor([-.0128],dtype=torch.float64))


if __name__ == '__main__':
    unittest.main()
