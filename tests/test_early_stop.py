"""Check use, discard and replacement of optional candidates on independent rows."""
from types import SimpleNamespace as NS
import unittest
import torch
from starter.prefix import FinalPrefix, consume
from tests.test_slots import Stub
from tests.test_decode import Format


class Grammar:
    LINE = 9
    masks = (
        [torch.tensor(x) for x in ([4, 6, 8], [3], [5, 12], [16, 17, 18, 20, 22])]
        + [None] * 5
        + [torch.tensor([2])]
    )

    def advance(self, s, t):
        if s < 2:
            return s + 1
        if s == 2:
            return 4 if t == 12 else 3
        if s == 3:
            return 4 if t == 16 else 6
        raise AssertionError("bad state")


class Integer(Format):
    digit_width = {204: 1, 218: 3}

    def sample(self, logits, states):
        return [111 if t == self.OPEN else 201 + t for t in states]

    def advance(self, state, token):
        return state + 1 if state < 4 else -1


def runner(confidences, n=2):
    base = Stub().pipe
    base.checkpoints = {n: 940000}
    base.fmt = Integer()
    calls = []

    def build(offset):
        def choices(t, p, cap):
            ids = list(range(offset, offset + len(p)))
            calls.append(ids)
            out = []
            for i in ids:
                if base.rows[i].blocks == n and base.rows[i].tokens[-1] != 199:
                    amount, digit, confidence = confidences[i]
                    out.append([amount, 200, 201, 202, 203, digit, confidence])
                else:
                    out.append([1, 200, 99, 99, 99, 99, 0])
            return out

        return NS(choices=choices)

    base.left_end = build(0)
    base.right_end = build(1)
    return base, calls


def expected(size, n=None, digit=204):
    total = size % 9 + 1 if n is None else n
    tokens = list(range(size + 1, size + 1 + total - (n is None)))
    if n is None:
        tokens.append(199)
    return (111, *tokens, 200, 201, 202, 203, digit, 205)


class Branch(unittest.TestCase):
    def test_no(self):
        for bad in ((5, 204, 939999), (4, 204, 999999), (5, 588, 999999)):
            p, seen = runner([bad, bad])
            self.assertEqual(p.process({0: ("x" * 15, 48), 1: ("b" * 11, 48)}), {1: expected(11)})
            self.assertIsNone(p.rows[0].proposal)
            self.assertEqual(p.run(drain=True), {0: expected(15)})
            self.assertEqual(seen, [[0, 1], [1], [0]])

    def test_single(self):
        for i in (0, 1):
            good = (5, 218, 940000)
            bad = (5, 204, 550000)
            p, seen = runner([bad if i else good, good if i else bad])
            self.assertEqual(
                p.process({0: ("x" * 15, 48), 1: ("x" * 15, 48)}), {i: expected(15, 2, 218)}
            )
            self.assertEqual(p.live(), [1 - i])
            self.assertEqual(p.process({i: ("c" * 9, 48)}), {i: expected(9)})
            self.assertEqual(p.run(drain=True), {1 - i: expected(15)})
            self.assertEqual(seen, [[0, 1], [i], [1 - i]])

    def test_both(self):
        p, seen = runner([(5, 204, 999998), (5, 218, 999999)])
        self.assertEqual(
            p.process({0: ("x" * 15, 48), 1: ("x" * 12, 48)}),
            {0: expected(15, 2), 1: expected(12, 2, 218)},
        )
        self.assertEqual(seen, [[0, 1]])
        self.assertFalse(p.live())

    def test_partial(self):
        for i in (0, 1):
            p, seen = runner([(5, 218, 999999)] * 2)
            self.assertEqual(
                p.process({i: ("p" * 15, 48), 1 - i: ("q" * 10, 48)}),
                {i: expected(15, 2, 218), 1 - i: expected(10)},
            )
            self.assertEqual(seen, [[i], [1 - i]])

    def test_probs(self):
        m = NS(rank=0, world=1, head=torch.eye(24), config={})

        def verify(x, p, c):
            self.assertEqual(x.tolist(), [[12, 2, 6, 3, 5], [13, 2, 6, 3, 5]])
            wanted = torch.tensor([[2, 6, 3, 5, 18], [2, 6, 3, 12, 20]])
            return torch.nn.functional.one_hot(wanted, num_classes=24).float() * 8

        pol = Grammar()
        test = FinalPrefix(NS(m=m, verify=verify), pol)
        result = test.predict(torch.tensor([12, 13]), torch.tensor([16, 10]), 512).tolist()
        self.assertEqual([r[0] for r in result], [5, 4])
        self.assertTrue(998000 < result[0][6] < 999999)
        out = [[12], [13]]
        states = consume(pol, result, out, [False, False])
        self.assertEqual(out, [[12, 2, 6, 3, 5, 18], [13, 2, 6, 3, 12]])
        self.assertEqual(states, [6, 4])
