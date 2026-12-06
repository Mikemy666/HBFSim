"""Independent hand-counted conditional matrices and average-rank checks."""
from pathlib import Path
from importlib.util import find_spec
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from workloads.moe.analysis.conditionals import (
    activation_probabilities, conditional_summary, joint_counts, spearman_arrays,
)
from workloads.moe.qwen.phase_similarity import spearman


@unittest.skipUnless(find_spec('numpy'), 'requires the declared analysis extra (numpy)')
class ConditionalTests(unittest.TestCase):
    def test_counts_row_mass_and_top1_source(self):
        import numpy as np
        left = [(0, 1), (0, 2)]
        right = [(1, 2), (2, 3)]
        joint, source = joint_counts(left, right, 4)
        self.assertEqual(joint.tolist(), [[0, 1, 2, 1], [0, 1, 1, 0], [0, 0, 1, 1], [0, 0, 0, 0]])
        self.assertEqual(source.tolist(), [2, 1, 1, 0])
        probability = activation_probabilities(joint, source)
        self.assertEqual(probability[0].tolist(), [0, .5, 1, .5])
        self.assertTrue(np.isnan(probability[3]).all())
        summary = conditional_summary(joint, source)
        self.assertEqual(summary['top1_source'], 0)
        # ceil(.2*4)=1 target: mass 2/4=.5, activation probability 2/2=1.
        self.assertEqual(summary['conditional_top20_mass'], .5)
        self.assertEqual(summary['top1_cdf_at20_activation_probability'], 1)
        self.assertEqual(summary['zero_source_fraction'], .25)

    def test_top1_source_ties_choose_smallest_id(self):
        joint, source = joint_counts([(1,), (0,)], [(2,), (3,)], 4)
        self.assertEqual(conditional_summary(joint, source)['top1_source'], 0)

    def test_spearman_matches_independent_scalar_average_ranks(self):
        cases = [([0, 0, 1, 1, 3], [2, 2, 1, 0, 4]),
                 ([1, 2, 3, 4], [4, 3, 2, 1]),
                 ([0, 0, 0, 1], [0, 0, 2, 0])]
        for a, b in cases:
            self.assertAlmostEqual(spearman_arrays(a, b), spearman(a, b))
        self.assertIsNone(spearman_arrays([0, 0], [1, 2]))
        self.assertAlmostEqual(spearman_arrays([float('nan'), 1, 2], [8, 3, 1]), -1)

    def test_pair_alignment_rejected_if_lengths_differ(self):
        with self.assertRaisesRegex(ValueError, 'equal positive length'):
            joint_counts([(0,)], [(0,), (1,)], 2)


if __name__ == '__main__':
    unittest.main()
