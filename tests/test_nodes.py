import unittest
from importlib.util import find_spec

if find_spec("torch") is None:
    raise unittest.SkipTest("Requires torch")

import torch

from lora_xray.comfy_nodes import Probe, Switch, _compare, _schedule


class NodeTests(unittest.TestCase):
    def test_schedule(self):
        s = _schedule(512, 768, None)
        self.assertEqual([round(v, 4) for v in s.tolist()[:3]], [1.0, 0.9792, 0.9575])
        custom = torch.linspace(1, 0, 25)
        torch.testing.assert_close(_schedule(512, 768, custom), custom[:4])
        for invalid in (
            [1, 0.5, 0],
            [1, 0.5, 0.5, 0],
            [1, 0.9, 0.2, -0.2],
            [1, 0.9, float("nan"), 0],
            [0.9, 0.8, 0.7, 0.6],
        ):
            with self.assertRaises(ValueError):
                _schedule(512, 768, torch.tensor(invalid))
        for invalid in (0, 75, 81, 4112):
            with self.assertRaises(ValueError):
                _schedule(invalid, 512, None)

    def test_score_and_local_response(self):
        x = torch.ones(1, 16, 10, 12)
        y = x.clone()
        y[:, :, :, 6:] += 1
        scores, steps, image, mask = _compare([x] * 3, [x, y, y])
        self.assertEqual(steps[0], {"low": 0, "total": 0})
        self.assertAlmostEqual(scores["total"], 2**0.5 / 3, places=5)
        self.assertGreater(scores["low"], 0)
        self.assertEqual(image.shape, (1, 80, 96, 3))
        self.assertTrue(torch.all(mask[:, :, :32] == 0))
        self.assertTrue(torch.all(mask[:, :, -32:] == 1))
        self.assertTrue(torch.equal(mask, image[..., 0]))
        self.assertEqual(len(Probe.RETURN_TYPES), len(Probe.RETURN_NAMES))

    def test_routing(self):
        choose = Switch().choose
        self.assertEqual(choose("base", "adapter", 0.2, 0.2), ("base", True))
        self.assertEqual(choose("base", "adapter", 0.1, 0.2), ("adapter", False))
        for invalid in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                choose("base", "adapter", invalid, 0.2)
            with self.assertRaises(ValueError):
                choose("base", "adapter", 0.2, invalid)
