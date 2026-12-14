"""Use synthetic token IDs to check independent progress and replacement."""
from types import SimpleNamespace as NS
import unittest

import torch

from starter.pipeline import Pipeline
from tests.test_decode import Format


class Stub:
    def __init__(self):
        self.device = "cpu"
        self.max_steps = 68
        self.events = []
        self.format = Format()
        self.format.steps = 45
        self.tok = NS(encode=lambda text, **kw: NS(ids=[len(text)] * len(text)))
        self.step = {(b, 512): self.step_op(list(range(b))) for b in (1, 2)}
        t = NS(
            prefills={(b, 128): self.prefill(list(range(b))) for b in (1, 2)},
            blocks={(2, 512, 3): self.block([0, 1])},
            single={(i, 512, 3): self.block([i]) for i in (0, 1)},
        )
        self.spec = NS(k=3, spec=t, max_blocks=9)
        self.pipe = Pipeline(self, max_prompt=128)

        def choices(t, p, c):
            return [[1, 200, 0, 0, 0, 0] for _ in p]

        self.pipe.left_end = NS(choices=choices)
        self.pipe.right_end = NS(choices=choices)
        self.pipe.right_pre = {(1, 128): self.prefill([1])}
        self.pipe.right_step = {(1, 512): self.step_op([1])}
        self.owners = [None, None]

    def pick(self, table, b, n):
        cap = min(size for bs, size in table if b == bs and n <= size)
        return table[b, cap], cap

    def prefill(self, slots):
        def op(x, idx):
            lengths = (idx + 1).tolist()
            self.events.append(("pre", slots, lengths))
            for j, (i, l) in enumerate(zip(slots, lengths)):
                # The count before the first verify is zero. The owner value
                # changes with each fresh request even when it reuses a slot.
                assert x[j, :l].tolist() == [l] * l
                assert not x[j, l:].any()
                self.owners[i] = [l, 0]
            return None, torch.tensor([[l, 0] for l in lengths])

        return op

    def block(self, slots):
        buf = torch.empty(len(slots), 2, dtype=torch.long)

        def op(cur, pos, prev):
            self.events.append(("verify", slots, pos.tolist()))
            picks = []
            for j, i in enumerate(slots):
                owner, k = self.owners[i]
                assert prev[j].tolist() == [owner, k]
                assert pos[j] == owner + k
                assert cur[j] == (111 if k == 0 else (20 if owner == 70 else owner + k))
                final = owner % 9 + 1
                if owner == 71:
                    picks.append([2, 51, 0, 12, 13])
                elif owner == 70:
                    picks.append([4, 17, 18, 19, 20])
                elif k + 1 >= final:
                    picks.append([2, 199, 99, 0, 0])
                else:
                    picks.append([1, owner + k + 1, 0, 0, 0])
                self.owners[i][1] += 4 if owner == 70 else 1
                buf[j] = torch.tensor(self.owners[i])
            return torch.tensor(picks), buf

        return op

    def step_op(self, slots):
        def op(x, pos):
            self.events.append(("step", slots, pos.tolist()))
            assert all(self.owners[i] for i in slots)
            return None

        return op

    def batch(self, prompts, limits):
        assert not self.pipe.live()
        return [("ordinary", len(p), n) for p, n in zip(prompts, limits)]


def expected(size):
    return (111, *range(size + 1, size + 1 + size % 9), 199, 200, 201, 202)


class TestPipeline(unittest.TestCase):
    def test_replace(self):
        for i in (0, 1):
            j = 1 - i
            dec = Stub()
            pipe = dec.pipe
            self.assertEqual(pipe.process({i: ("a" * 9, 48), j: ("b" * 35, 48)}), {i: expected(9)})
            self.assertEqual(pipe.live(), [j])
            self.assertEqual(pipe.process({i: ("c" * 10, 48)}), {i: expected(10)})
            self.assertEqual(pipe.process({i: ("d" * 26, 48)}), {j: expected(35)})
            self.assertEqual(pipe.process({}), {i: expected(26)})
            self.assertEqual(pipe.process({}), {})
            self.assertEqual(pipe.live(), [])
            self.assertIn(("pre", [i], [10]), dec.events)
            self.assertIn(("verify", [i], [32]), dec.events)

    def test_quantum_and_drain(self):
        pipe = Stub().pipe
        self.assertEqual(pipe.process({1: ("p" * 26, 48)}), {})
        self.assertEqual(pipe.rows[1].blocks, 3)
        self.assertEqual(
            pipe.process({0: ("l" * 260, 44)}), {1: expected(26), 0: ("ordinary", 260, 44)}
        )
        self.assertEqual(pipe.live(), [])
        self.assertEqual(pipe.process({0: ("", 45), 1: ("q", 8)})[1], ("ordinary", 1, 8))
        result = pipe.process({0: ("a" * 65536, 55), 1: ("r" * 18, 45)})
        self.assertIsInstance(result[0], ValueError)
        self.assertEqual(result[1], expected(18))

    def test_eos(self):
        dec = Stub()
        self.assertEqual(
            dec.pipe.process({0: ("p" * 71, 45), 1: ("r" * 18, 45)}),
            {0: (111, 51), 1: expected(18)},
        )
        self.assertTrue(all(slots == [1] for op, slots, _ in dec.events if op == "step"))

    def test_limit(self):
        pipe = Stub().pipe
        self.assertEqual(pipe.process({0: ("o" * 70, 32)}), {})
        res = pipe.process({})
        self.assertEqual(res[0], (111, *([17, 18, 19, 20] * 5), 17, 200, 201, 202))
        pipe.max_blocks = 2
        out = pipe.process({1: ("q" * 26, 48)})
        self.assertEqual(out[1], (111, 27, 28, 200, 201, 202))
        self.assertEqual(pipe.live(), [])


if __name__ == "__main__":
    unittest.main()
