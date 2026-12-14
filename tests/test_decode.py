"""Exercise the actual release decoder using only synthetic CPU state."""
import re
from types import SimpleNamespace
import unittest

import torch

from starter.specdecode import SpecDecode


class Format:
    OPEN, LINE = 8, 9
    steps = 40
    brace = set()
    think_end = 199
    early = True
    boxed = re.compile("never")
    tokenizer = SimpleNamespace(decode=lambda ids, skip_special_tokens=False: tuple(ids))

    def sample(self, z, states):
        return [{self.OPEN: 111, self.LINE: 200, 0: 201, 1: 202}[s] for s in states]

    def begin(self, b):
        self.values = [[] for i in range(b)]

    def advance(self, state, token):
        return 1 if state == 0 else -1

    def score(self, texts):
        return [(t, 0.5) for t in texts]


class TestBlocks(unittest.TestCase):
    def test_work_cap(self):
        for limit in (1, 5, 24, 60):
            lengths = [14, 27]
            prompts = [[30] * n for n in lengths]
            fmt = Format()
            fmt.steps = 4 * limit + 1
            calls = []

            def pre(x, pos):
                return None, None

            def verify(cur, pos, h):
                calls.append(pos.tolist())
                ids = torch.tensor([[4, 15, 16, 17, 18], [1, 31, 32, 33, 34]])
                return ids, None

            def step(cur, pos):
                return None

            dec = SimpleNamespace(device="cpu", step=step, pick=lambda obj, b, size: (obj, 512))
            spec = SimpleNamespace(prefills=pre, blocks={(2, 512, 3): verify})
            gen = SpecDecode(dec, spec, 3, limit)
            outputs = gen.batch(prompts, [327, 327], fmt)
            self.assertEqual(calls, [[lengths[0] + 4 * j, lengths[1] + j] for j in range(limit)])
            self.assertEqual(outputs[0], tuple([111] + [15, 16, 17, 18] * limit + [200, 201, 202]))
            self.assertEqual(outputs[1], tuple([111] + [31] * limit + [200, 201, 202]))


class TestCompact(unittest.TestCase):
    def test_both_directions(self):
        for remaining in (0, 1):
            inputs = [[15] * 10, [30] * 21]

            def pre(x, pos):
                return None, torch.tensor([[1.0], [2.0]])

            def pair(cur, pos, h):
                self.assertEqual(pos.tolist(), [10, 21])
                self.assertEqual(h.tolist(), [[1.0], [2.0]])
                guesses = [[1, 199, 0, 0, 0], [1, 199, 0, 0, 0]]
                guesses[remaining] = [2, 81, 82, 0, 0]
                return torch.tensor(guesses), h + 10

            steps = []

            def solo(cur, pos, h):
                j = len(steps)
                self.assertEqual(h.tolist(), [[11.0 + remaining + j]])
                self.assertEqual(pos.tolist(), [len(inputs[remaining]) + 2 + j])
                self.assertEqual(cur.tolist(), [82 + j])
                steps.append(j)
                return torch.tensor([[1, 83 + j, 0, 0, 0]]), h + 1

            def step(cur, pos):
                return None

            dec = SimpleNamespace(device="cpu", pick=lambda f, b, s: (f, 512), step=step)
            spec = SimpleNamespace(
                prefills=pre, blocks={(2, 512, 3): pair}, single={(remaining, 512, 3): solo}
            )
            runner = SpecDecode(dec, spec, 3, blocks=7)
            result = runner.batch(inputs, [80, 80], Format())
            self.assertEqual(steps, list(range(6)))
            self.assertEqual(result[1 - remaining], (111, 199, 200, 201, 202))
            self.assertEqual(
                result[remaining], tuple([111] + list(range(81, 89)) + [200, 201, 202])
            )


if __name__ == "__main__":
    unittest.main()
