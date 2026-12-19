import itertools
from collections import Counter
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from fused_progressive import (
    encode_order, make_profile, plans_needed, recover_block, share_block,
    threshold_for_position, tokens_to_order,
)
from shares.strict_access import get_plan, plan_from_matrix


class StrictFusedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile = make_profile(2, 4, 4, 6, 8, [10, 32, 63])
        cls.cache = tempfile.TemporaryDirectory()
        cls.plans = {threshold: get_plan(2, 4, threshold, 8, 4, cache_dir=cls.cache.name)
                     for threshold in (4, 5, 6)}

    @classmethod
    def tearDownClass(cls):
        cls.cache.cleanup()

    def test_all_authorized_and_unauthorized_coalitions_without_api_gate(self):
        # Check the actual linear information in every subset, including ones
        # which a receiver's software would refuse to submit.
        for threshold, plan in self.plans.items():
            for mask in range(1 << 8):
                ids = [index+1 for index in range(8) if mask & (1 << index)]
                expected = len(ids) >= threshold and sum(x <= 4 for x in ids) >= 2
                with self.subTest(threshold=threshold, ids=ids):
                    self.assertEqual(bool(plan.can_recover_raw(ids)), expected)

    def test_original_early_recovery_attack_is_blocked(self):
        plan = get_plan(1, 2, 3, 5, 3, cache_dir=self.cache.name)
        self.assertFalse(plan.can_recover_raw([1, 5]))
        for secret in range(8):
            values = plan.share(secret)
            self.assertEqual(plan.recover([values[x-1] for x in (1, 3, 5)], [1, 3, 5]), secret)

    def test_unauthorized_view_distribution_is_secret_independent(self):
        # Exhaust every random mask in a tiny field; equality of these
        # histograms checks actual perfect scalar secrecy, without API guards.
        plan = get_plan(1, 1, 2, 3, 2, cache_dir=self.cache.name)
        unauthorized = [ids for size in range(4) for ids in itertools.combinations(range(1, 4), size)
                        if len(ids) < 2 or 1 not in ids]
        views = {}
        for secret in range(4):
            distributions = {ids: Counter() for ids in unauthorized}
            for mask in range(4):
                with patch("shares.strict_access.secrets.randbelow", return_value=mask):
                    values = plan.share(secret)
                for ids in unauthorized:
                    distributions[ids][tuple(values[x-1] for x in ids)] += 1
            views[secret] = distributions
        for secret in range(1, 4):
            self.assertEqual(views[0], views[secret])

    def test_serialized_plan_is_certified_before_use(self):
        plan = self.plans[4]
        restored = plan_from_matrix(2, 4, 4, 8, 4, [list(row) for row in plan.matrix])
        values = plan.share(5)
        self.assertEqual(restored.recover([values[x-1] for x in (1, 2, 5, 6)], [1, 2, 5, 6]), 5)
        invalid = [list(row) for row in plan.matrix]
        invalid[4][0] = 1
        with self.assertRaises(ValueError):
            plan_from_matrix(2, 4, 4, 8, 4, invalid)

    def test_symbol_recovery_uses_all_legitimate_compositions(self):
        for threshold, plan in self.plans.items():
            values = plan.share(11)
            for size in range(threshold, 9):
                for ids in itertools.combinations(range(1, 9), size):
                    if sum(x <= 4 for x in ids) >= 2:
                        self.assertEqual(plan.recover([values[x-1] for x in ids], list(ids)), 11)

    def test_zero_dc_and_zrl_roundtrip(self):
        for position in (1, 16, 17, 32, 50, 63):
            for value in (-7, 7):
                order = [0] * 64
                order[position] = value
                self.assertEqual(tokens_to_order(encode_order(order, 8)), order)

    def test_fixed_core_total_thresholds_and_encryption_options(self):
        order = [0] * 64
        order[0], order[1], order[20], order[50], order[63] = 0, 2, -3, 1, -4
        layers = [[order]]
        for encrypt_rle, encrypt_dc in itertools.product((False, True), repeat=2):
            keys = plans_needed(layers, self.profile, encrypt_rle, encrypt_dc)
            plans = {key: get_plan(2, 4, key[0], 8, key[1], cache_dir=self.cache.name)
                     for key in keys}
            tokens = encode_order(order, 8)
            shared = share_block(tokens, self.profile, plans, encrypt_rle, encrypt_dc)
            for ids in ([1, 2, 5, 6], [1, 2, 5, 6, 7], [1, 2, 5, 6, 7, 8], [1, 2, 3, 4]):
                blocks = [shared[x-1] for x in ids]
                actual = recover_block(blocks, ids, self.profile, plans, encrypt_rle, encrypt_dc)
                expected = [value if threshold_for_position(position, self.profile) <= len(ids) else 0
                            for position, value in enumerate(order)]
                self.assertEqual(actual, expected)
            with self.assertRaises(ValueError):
                ids = [1, 5, 6, 7, 8]
                recover_block([shared[x-1] for x in ids], ids, self.profile, plans,
                              encrypt_rle, encrypt_dc)

    def test_share_symbol_bit_lengths_match_original_slots(self):
        rng = np.random.default_rng(41)
        order = rng.integers(-7, 8, size=64).tolist()
        keys = plans_needed([[order]], self.profile, True, True)
        plans = {key: get_plan(2, 4, key[0], 8, key[1], cache_dir=self.cache.name) for key in keys}
        tokens = encode_order(order, 8)
        for participant in share_block(tokens, self.profile, plans, True, True):
            self.assertEqual([len(bits) for _, bits in participant], [len(bits) for _, bits in tokens])


if __name__ == "__main__":
    unittest.main()
