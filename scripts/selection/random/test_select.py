"""CPU-only checks: python3 -B -m unittest scripts.selection.random.test_select."""

import hashlib
import json
import random
import unittest

from scripts.selection.random.select import select_ids


def old_random_v1_5pct(candidates, seed):
    selected = []
    for domain in sorted(candidates):
        identifiers = candidates[domain]
        stream_key = json.dumps(
            ["random-v1", domain, (0.05).hex(), seed], separators=(",", ":")
        ).encode("utf-8")
        stream_seed = int.from_bytes(hashlib.sha256(stream_key).digest(), "big")
        selected.extend(sorted(random.Random(stream_seed).sample(
            identifiers, round(0.05 * len(identifiers))
        )))
    return selected


class RandomSelectionTests(unittest.TestCase):
    def test_legacy_anchor_and_nested_budgets(self):
        for size in (0, 1, 5, 10, 11, 20, 30, 50, 70, 101, 930, 1000):
            candidates = {
                domain: [f"{domain.lower()}_dialog_{i}" for i in range(size)]
                for domain in ("Airline", "Retail")
            }
            pool = {sid for identifiers in candidates.values() for sid in identifiers}
            for seed in (-1, 0, 1, 2, 42):
                with self.subTest(size=size, seed=seed):
                    five = select_ids(candidates, 0.05, seed)
                    ten = select_ids(candidates, 0.10, seed)
                    self.assertEqual(five, old_random_v1_5pct(candidates, seed))
                    self.assertLessEqual(set(five), set(ten))
                    if round(0.05 * size) < round(0.10 * size):
                        self.assertLess(set(five), set(ten))
                    previous = set()
                    for ratio in (0.0, 0.01, 0.025, 0.049, 0.05, 0.051,
                                  0.075, 0.10, 0.20, 0.50, 1.0):
                        selected = select_ids(candidates, ratio, seed)
                        self.assertEqual(selected, select_ids(candidates, ratio, seed))
                        self.assertEqual(len(selected), len(set(selected)))
                        self.assertLessEqual(set(selected), pool)
                        self.assertLessEqual(previous, set(selected))
                        for domain, identifiers in candidates.items():
                            self.assertEqual(len(set(selected) & set(identifiers)),
                                             round(ratio * len(identifiers)))
                        previous = set(selected)
                    self.assertEqual(previous, pool)

    def test_domains_have_independent_budgets_and_streams(self):
        candidates = {
            "Retail": [f"retail_dialog_{i}" for i in range(101)],
            "Airline": [f"airline_dialog_{i}" for i in range(50)],
        }
        before = {domain: identifiers.copy() for domain, identifiers in candidates.items()}
        for seed in (0, 1, 2):
            for ratio in (0.0, 0.05, 0.10, 0.25, 1.0):
                combined = select_ids(candidates, ratio, seed)
                separate = [sid for domain in sorted(candidates)
                            for sid in select_ids({domain: candidates[domain]}, ratio, seed)]
                self.assertEqual(combined, separate)
                self.assertEqual(combined, select_ids(dict(reversed(list(candidates.items()))), ratio, seed))
        self.assertEqual(candidates, before)


if __name__ == "__main__":
    unittest.main()
