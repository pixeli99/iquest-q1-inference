"""Check the real six-bit encoders using small synthetic CPU tensors."""

import unittest
import torch

from starter import sixdown, sixgate


def unpack(code):
    """Invert planes6 using bytes. The GPU kernels instead unpack four lanes at a time."""
    packed = code.contiguous().view(torch.int8).reshape(len(code), 3, 3, -1)
    x, y, z = packed.unbind(2)
    tail = (x & 3) | ((y & 3) << 2) | ((z & 3) << 4)
    # Sign-extend a six-bit two's-complement value.
    tail = (tail ^ 32) - 32
    return torch.stack((x >> 2, y >> 2, z >> 2, tail), dim=2).reshape(len(code), -1)


class Packing(unittest.TestCase):
    def test_every_code(self):
        generator = torch.Generator().manual_seed(231)
        for width in (192, 3072):
            rows = torch.randint(-32, 32, (29, width), generator=generator, dtype=torch.int8)
            code = sixdown.planes6(rows, width)
            self.assertEqual(code.shape, (len(rows), width * 3 // 4))
            self.assertEqual(rows.unique().numel(), 64)
            self.assertTrue(torch.equal(unpack(code), rows))

    def test_down_tiles(self):
        generator = torch.Generator().manual_seed(23)
        weights = torch.randn(32, 192, generator=generator)
        weights[0].zero_()
        code, scale = sixdown.pack_rows(weights)
        tiled = sixdown.tile_code(code, 16)
        raw = tiled.view(-1, 9, 16, 4).transpose(1, 2).reshape_as(code)
        self.assertTrue(torch.equal(code, raw))
        decoded = unpack(raw).float() * (scale[:, None] * 4)
        self.assertTrue(((weights - decoded).abs() <= 2 * scale[:, None] + 1e-6).all())
        self.assertEqual(decoded[0].abs().max().item(), 0)

    def test_three_scales(self):
        g = torch.Generator().manual_seed(552)
        x = torch.randn(13, 3, 1024, generator=g) * torch.tensor([0.01, 1.0, 10.0])[None, :, None]
        x[0].zero_()
        x[1, 0, 15] = -5
        code, scale = sixgate._fit(x)
        pred = unpack(code).view_as(x).float() * (4 * scale[:, :, None])
        naive = x.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 31
        baseline = (x / naive).round().clamp(-31, 31) * naive
        loss = (x - pred).square().sum(-1)
        self.assertTrue(torch.all(loss <= (x - baseline).square().sum(-1) + 1e-6))
        self.assertTrue(torch.isfinite(pred).all())
        self.assertTrue(torch.equal(x[0], pred[0]))
