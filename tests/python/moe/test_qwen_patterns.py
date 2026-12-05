"""Independent small-set oracles for routing statistics."""
import sys
from pathlib import Path
import unittest
from dataclasses import replace
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from workloads.moe.qwen.routing import RoutingRecord, RoutingSample
from workloads.moe.qwen.patterns import profile


class PatternTests(unittest.TestCase):
    def sample(self):
        records = tuple(RoutingRecord('a', 'decode', t+1, t, t, 0, t, e, '')
                        for t,e in enumerate(((0,1), (1,2), (0,1))))
        return RoutingSample(records, '', 0, 1, 4, 2, 0, 3)

    def test_counts_and_pair_normalization(self):
        result = profile(self.sample())
        self.assertEqual([r['activation_count'] for r in result['p1_expert_popularity']], [2,3,1,0])
        pair = next(r for r in result['p3_coactivation_pairs'] if (r['expert_i'],r['expert_j']) == (0,1))
        self.assertEqual(pair['count'], 2)
        self.assertAlmostEqual(pair['probability'], 2/3)
        self.assertEqual(result['p1_layer_summary'][0]['max_mean_ratio'], 2)

    def test_distances_and_empty_denominator(self):
        rows = profile(self.sample())['p2_cross_token_locality']
        self.assertAlmostEqual(rows[0]['jaccard'], 1/3)
        self.assertEqual(rows[0]['overlap_recall'], .5)
        self.assertEqual(rows[1]['jaccard'], 1)
        self.assertEqual(rows[2]['valid_pairs'], 0)
        self.assertIsNone(rows[2]['jaccard'])

    def test_no_cross_request_layer_or_phase_pairs(self):
        sample = self.sample()
        extra = tuple(replace(r, request_id='b', expert_ids=(2,3)) for r in sample.records)
        extra += tuple(replace(r, layer_id=1) for r in sample.records)
        extra += tuple(replace(r, phase='prefill') for r in sample.records)
        rows = profile(replace(sample, records=sample.records+extra))['p2_cross_token_locality']
        self.assertEqual(len(rows), 15)
        self.assertTrue(all(r['valid_pairs'] == 2 for r in rows if r['distance'] == 1))


if __name__ == '__main__':
    unittest.main()
