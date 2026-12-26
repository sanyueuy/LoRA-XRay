import unittest

from lora_xray.benchmark import auc, ranks, report, threshold


class ArchiveTests(unittest.TestCase):
    def test_ties(self):
        self.assertEqual(ranks([8, 2, 2, 9]), [3, 1.5, 1.5, 4])
        self.assertEqual(auc([1, 1, 2], [True, False, True]), 0.75)
        self.assertEqual(threshold([4, 3, 2, 1], [True, False, True, False]), 4)

    def test_one_class(self):
        with self.assertRaises(ValueError):
            auc([1], [True])

    def test_frozen_cutoff(self):
        result = report()
        self.assertEqual(result["dev_low_cutoff"], 0.19479)
        self.assertEqual(result["dev"]["n"], 18)
        held = result["holdout"]
        self.assertEqual(held["n"], 18)
        self.assertEqual(held["low_confusion"], {"tp": 12, "tn": 4, "fp": 0, "fn": 2})
        self.assertEqual(held["low"]["rho_drift"], 0.8204)
        self.assertEqual(held["low"]["rho_prompt_proxy"], -0.1187)
        self.assertEqual(held["low"]["auc_drift"], 0.9643)
        self.assertEqual(held["total"]["rho_drift"], 0.9051)
