"""CPU control-flow checks. Synthetic integer logits only, no checkpoint."""
from itertools import product
from types import SimpleNamespace
import unittest
import torch
from starter.specgraph import Speculator


class TestCommit(unittest.TestCase):
    def test_all_prefix_lengths_on_both_rows(self):
        for k in (1, 2, 3):
            for n, m in product(range(k + 1), repeat=2):
                # Target predicts 1,2,... . Draft diverges at different slots.
                t = torch.arange(1, k + 2).repeat(2, 1)
                d = t[:, :k].clone()
                if n < k:
                    d[0, n] = 9
                if m < k:
                    d[1, m] = 8
                feature = torch.arange(2 * (k + 1) * 3, dtype=torch.float32).view(2, k + 1, 3)

                class MockDraft:
                    def __init__(self):
                        self.i = 0

                    def predict(self, current, previous, pos, cap):
                        res = d[:, self.i]
                        self.i += 1
                        return res, previous

                    def store(self, x, states, p):
                        self.cache = (x, states, p)

                draft = MockDraft()

                def project(x):
                    return torch.nn.functional.one_hot(t.flatten(), num_classes=10).float()

                def verify(block, pos, cap):
                    self.assertTrue(torch.equal(block[:, 1:], d))
                    self.assertEqual(cap, 128)
                    return feature

                target = SimpleNamespace(
                    device="cpu",
                    m=SimpleNamespace(project=project),
                    verify=verify,
                    rows=torch.arange(2),
                )
                start = torch.tensor([14, 70])
                spec = Speculator(target, draft)
                answer, last = spec.verify(torch.tensor([6, 7]), start, torch.zeros(2, 3), k, 128)
                self.assertEqual(answer[:, 0].tolist(), [n + 1, m + 1])
                for i, count in enumerate((n + 1, m + 1)):
                    self.assertTrue(torch.equal(t[i, :count], answer[i, 1 : count + 1]))
                    self.assertTrue(torch.equal(feature[i, count - 1], last[i]))
                self.assertTrue(torch.equal(draft.cache[0], d))
                self.assertTrue(torch.equal(draft.cache[1], feature[:, :-1]))
                self.assertTrue(torch.equal(draft.cache[2], start))


if __name__ == "__main__":
    unittest.main()
