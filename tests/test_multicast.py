"""Verify the integrated two-slot dispatch and the original fallback."""
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch, Mock
import torch
from starter import specmodel
from starter.quantized import ByteTarget
from starter.multicast import AlternatingReduce


class Fusion(unittest.TestCase):
    def test_single_use(self):
        rows = 4
        slots = AlternatingReduce.__new__(AlternatingReduce)
        h = Mock()
        slots.pairs = {
            (rows, k): (torch.zeros(rows, 3072, dtype=torch.bfloat16), h) for k in (0, 1)
        }
        slots.warps = 4
        x = torch.ones_like(slots.work(rows, 0))
        z = 2 * x
        w = x[0]
        with patch("starter.multicast.reduce_normalize", return_value=(x, z)) as fn:
            slots.skip(0, x, z, w, w, 1.0, 0.001)
            h.barrier.assert_called_once()
            self.assertTrue(torch.equal(z, slots.work(rows, 0)))
            self.assertFalse(slots.work(rows, 1).any().item())
            arg = fn.call_args.args
            self.assertIs(arg[1], h)
            self.assertEqual(arg[-1], 4)

    def test_legacy(self):
        t = ByteTarget.__new__(ByteTarget)
        t.reduce = lambda x: x + 5
        t.norm_eps = 0.001
        with patch.object(specmodel.fused, "skip_norm") as op:
            t.merge(None, 1, 42, 30, None, 9, 1.0)
            op.assert_called_once_with(42, 35, None, 9, 1.0, 0.001)
            s = Mock()
            t.merge(s, 1, 42, 30, None, 9, 1.0)
            s.skip.assert_called_once_with(1, 42, 30, None, 9, 1.0, 0.001)
            op.assert_called_once()


if __name__ == "__main__":
    unittest.main()
