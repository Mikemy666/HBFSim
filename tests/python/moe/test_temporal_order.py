"""Independent enumeration oracles for order-vs-popularity separation."""
from collections import Counter
from dataclasses import replace
from itertools import permutations
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from workloads.moe.analysis.temporal_order import (
    bootstrap_mean, permutation_expected_recall, recall_by_distance, shuffled_layers,
)
from workloads.moe.qwen.route_transform import transform
from workloads.moe.qwen.routing import RoutingRecord, RoutingSample
from reports.moe.temporal_order import depth_effects


class TemporalOrderTests(unittest.TestCase):
    def test_hand_calculated_lags_and_finite_population_expectation(self):
        choices = [(0, 1), (1, 2), (0, 1)]
        self.assertEqual(recall_by_distance(choices, (1, 2)), {1: .5, 2: 1})
        self.assertAlmostEqual(permutation_expected_recall(choices), 2/3)
        # Explicitly average ALL permutations of row identities, including
        # duplicate-valued rows. Independent set intersections verify bit masks.
        for lag in (1, 2):
            recalls = []
            for order in permutations(range(len(choices))):
                rows = [set(choices[i]) for i in order]
                recalls.append(sum(len(rows[t] & rows[t+lag]) for t in range(len(rows)-lag)) /
                               ((len(rows)-lag)*2))
            self.assertAlmostEqual(sum(recalls)/len(recalls), permutation_expected_recall(choices))

    def test_self_pairs_are_not_in_the_null(self):
        # Disjoint token selections: with-replacement marginals would imply
        # nonzero recall, but no two DISTINCT rows overlap.
        self.assertEqual(permutation_expected_recall([(0, 1), (2, 3)]), 0)
        self.assertEqual(permutation_expected_recall([(0, 1)]*4), 1)

    def test_top1_and_high_expert_ids(self):
        self.assertEqual(recall_by_distance([(383,), (383,), (0,)], (1, 2)), {1: .5, 2: 0})
        self.assertAlmostEqual(permutation_expected_recall([(383,), (383,), (0,)]), 1/3)

    def test_short_sequences_have_no_fabricated_long_lag(self):
        self.assertEqual(recall_by_distance([(0,), (1,)], (1, 2, 16)),
                         {1: 0, 2: None, 16: None})

    def test_shuffle_matches_existing_native_route_transform(self):
        layers = {layer: [((t+layer) % 4, (t+layer+1) % 4) for t in range(8)]
                  for layer in (0, 1)}
        records = tuple(RoutingRecord('r', 'decode', t+1, t, t+1, layer, t*2+layer,
                                      row, '')
                        for layer, rows in layers.items() for t, row in enumerate(rows))
        prefill = replace(records[0], phase='prefill', source_entry=0)
        sample = RoutingSample((prefill, *records), '', 0, 2, 4, 2, 1, 8)
        for seed in (1, 2, 3):
            controls = shuffled_layers(layers, seed)
            native = transform(sample, 'shuffled', seed)
            self.assertEqual(native.records[0], prefill)
            for layer in layers:
                result = [r.expert_ids for r in native.records if r.phase == 'decode' and r.layer_id == layer]
                self.assertEqual(result, controls[layer])
                self.assertEqual(Counter(result), Counter(layers[layer]))
                self.assertEqual(permutation_expected_recall(result), permutation_expected_recall(layers[layer]))

    def test_bootstrap_uses_paired_request_effects(self):
        # 100 token rows in one request still supply ONE request effect here.
        values = [.1, -.1, 0]
        estimate = bootstrap_mean(values)
        self.assertEqual(estimate, bootstrap_mean(values))
        self.assertAlmostEqual(estimate['mean'], 0)
        self.assertLess(estimate['ci025'], 0)
        self.assertGreater(estimate['ci975'], 0)
        self.assertEqual(bootstrap_mean([.25]*3), dict(mean=.25, ci025=.25, ci975=.25))

    def test_depth_effect_keeps_raw_reuse_and_order_excess_separate(self):
        rows = [dict(model='top1', task='task', request=request, distance=1,
                     physical_layer=layer, real_recall=raw, excess_over_permutation=excess)
                for request in ('a', 'b')
                for layer, raw, excess in [(1, .2, .15), (3, .4, .13),
                                           (5, .5, .12), (7, .7, .05)]]
        requests, summary = depth_effects(rows)
        self.assertEqual(len(requests), 2)
        self.assertAlmostEqual(requests[0]['raw_late_minus_early'], .5)
        self.assertAlmostEqual(requests[0]['late_minus_early'], -.1)
        self.assertTrue(all(r['requests'] == 2 for r in summary))


if __name__ == '__main__':
    unittest.main()
