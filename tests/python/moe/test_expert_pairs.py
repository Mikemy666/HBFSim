"""Hand counts and conservation checks for pooled coactivation controls."""
from collections import Counter
from math import comb
from importlib.util import find_spec
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from workloads.moe.analysis.expert_pairs import concentration, curveball_snapshots, pair_counts


@unittest.skipUnless(find_spec('numpy'), 'requires the declared analysis extra (numpy)')
class ExpertPairTests(unittest.TestCase):
    def test_full_pair_population_and_denominator(self):
        counts = pair_counts([(0, 1), (1, 2), (0, 1)], 4)
        self.assertEqual(counts.tolist(), [2, 0, 0, 1, 0, 0])
        result = concentration(counts)
        self.assertEqual(result['pair_occurrences'], 3)
        self.assertEqual(result['pair_population'], 6)
        self.assertAlmostEqual(result['zero_fraction'], 4/6)
        self.assertAlmostEqual(result['top10_share'], 2/3)
        self.assertEqual(result['max_uniform_lift'], 4)

    def test_multiple_pairs_per_token_not_extra_lift(self):
        choices = [(0, 1, 2), (1, 2, 3)]
        counts = pair_counts(choices, 4)
        self.assertEqual(int(counts.sum()), 2*comb(3, 2))
        # Count(1,2)=2. Pair-occurrence probability=2/6; uniform=1/6.
        self.assertEqual(concentration(counts)['max_uniform_lift'], 2)

    def test_curveball_preserves_every_row_and_column_degree(self):
        choices = [(0, 1), (0, 2), (1, 3), (2, 3)]*4
        original = Counter(e for row in choices for e in row)
        first = curveball_snapshots(choices, seed=17)
        self.assertEqual(first, curveball_snapshots(choices, seed=17))
        for rows in first.values():
            self.assertEqual([len(row) for row in rows], [2]*len(choices))
            self.assertEqual(Counter(e for row in rows for e in row), original)
            self.assertTrue(all(len(set(row)) == len(row) for row in rows))

    def test_unmovable_degrees_are_not_forced_to_look_random(self):
        choices = [(0, 1)]*8
        snapshots = curveball_snapshots(choices, seed=3)
        self.assertEqual(snapshots[20], choices)
        self.assertTrue(concentration(pair_counts(choices, 128))['top10_forced_by_occurrences'])


if __name__ == '__main__':
    unittest.main()
