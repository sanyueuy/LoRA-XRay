import unittest
from importlib.util import find_spec

if find_spec("torch") is None:
    raise unittest.SkipTest("Requires torch")

import torch

from lora_xray.probe import bands, pack, score_step, unpack


class ProbeTests(unittest.TestCase):
    def test_packing(self):
        x = torch.arange(5 * 6 * 64).view(1, 5 * 6, 64)
        spatial = unpack(x, (5, 6))
        torch.testing.assert_close(pack(spatial), x)
        self.assertEqual(spatial.shape, (1, 16, 10, 12))
        self.assertEqual(spatial[0, 3, 3, 4], x[0, 8, 14])

    def test_pure_dc_and_no_change(self):
        x = torch.ones(2, 15 * 11, 64)
        y = x.clone()
        y[0] *= 1.25
        result = score_step(x, y, (15, 11))
        self.assertEqual(result[1], {"low": 0.0, "total": 0.0})
        self.assertEqual(result[0]["low"], 0.0)
        self.assertAlmostEqual(result[0]["total"], 0.25, places=5)

    def test_reconstruction(self):
        x = torch.randn(2, 16, 36, 32, generator=torch.Generator().manual_seed(1))
        dc, smooth, detail = bands(x)
        torch.testing.assert_close(dc + smooth + detail, x)
        self.assertLess(smooth.mean((-2, -1)).abs().max().item(), 1e-6)

    def test_frequency_response(self):
        y = torch.arange(64).float()
        slow = torch.cos(y * torch.pi / 63)
        fast = (-1.0) ** y
        signal = torch.stack([slow, fast]).reshape(2, 1, 1, 64).expand(-1, 1, 64, -1)
        _, low, _ = bands(signal)
        self.assertGreater(low[0].norm().item(), 20 * low[1].norm().item())

    def test_bad_input(self):
        x = torch.ones(1, 25, 64)
        with self.assertRaises(ValueError):
            score_step(x, x, (6, 5))
        with self.assertRaises(ValueError):
            score_step(x, x * float("nan"), (5, 5))
