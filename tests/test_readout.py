"""Independent unit tests of distributed greedy reduction and ties."""
import unittest
from types import SimpleNamespace
import torch
from starter.readout import local_winner, choose, GreedyHead


class Readout(unittest.TestCase):
    def test_winner(self):
        torch.manual_seed(9402)
        for n in (1, 2, 4, 8, 35):
            raw = torch.randn(n, 153600)
            for k in (1, 2, 8):
                for tie in (False, True):
                    logits = raw.clone()
                    if tie:
                        logits[:, 19] = 1000
                        logits[:, -2] = 1000
                    per = logits.shape[1] // k
                    parts = torch.stack(
                        [local_winner(x, j * per) for j, x in enumerate(logits.split(per, dim=1))]
                    )
                    self.assertTrue(torch.equal(logits.argmax(1), choose(parts)))

    def test_scaled_bias(self):
        m = SimpleNamespace(
            head=torch.randn(513, 31), world=1, rank=0, config=dict(logit_scale=0.27)
        )
        calc = GreedyHead(m)
        h = torch.rand(8, 31).bfloat16()
        calc.bias = torch.rand(513)
        z = h.float() @ m.head.t() * 0.27 + calc.bias
        self.assertTrue(torch.equal(calc(h), z.argmax(-1)))


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
