import unittest
from collections import Counter
from dataclasses import replace
import test_qwen_patterns as fixtures
from workloads.moe.qwen.route_transform import transform


class TransformTests(unittest.TestCase):
    def test_shuffle_preserves_full_sets_and_positions(self):
        sample = fixtures.PatternTests().sample()
        sample = replace(sample, records=sample.records + tuple(replace(r, phase='prefill') for r in sample.records))
        changed = transform(sample, 'shuffled', 42)
        self.assertNotEqual(sample.records[:3], changed.records[:3])
        self.assertEqual(Counter(r.expert_ids for r in sample.records), Counter(r.expert_ids for r in changed.records))
        self.assertEqual(sample.records[3:], changed.records[3:])
        self.assertEqual(changed, transform(sample, 'shuffled', 42))
        self.assertEqual([r.phase_token_index for r in sample.records], [r.phase_token_index for r in changed.records])

    def test_fixed_and_invalid(self):
        sample = fixtures.PatternTests().sample()
        self.assertTrue(all(r.expert_ids == (0,1) for r in transform(sample,'fixed').records))
        with self.assertRaises(ValueError):
            transform(sample, 'unknown')

    def test_shuffle_never_moves_sets_between_layers_or_requests(self):
        sample = fixtures.PatternTests().sample()
        others = tuple(replace(r, layer_id=1, expert_ids=(2,3)) for r in sample.records)
        others += tuple(replace(r, request_id='b', expert_ids=(0,3)) for r in sample.records)
        combined = replace(sample, records=sample.records+others)
        changed = transform(combined, 'shuffled', 7)
        def grouped(records):
            return Counter((r.request_id, r.layer_id, tuple(sorted(r.expert_ids))) for r in records)
        self.assertEqual(grouped(combined.records), grouped(changed.records))


if __name__ == '__main__':
    unittest.main()
