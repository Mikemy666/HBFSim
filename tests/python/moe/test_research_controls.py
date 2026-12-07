"""Direct finite-count tests for new research sensitivity reductions."""
from importlib.util import find_spec
from pathlib import Path
import sys
import unittest
import json
import tempfile
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from reports.moe.phase_length_sensitivity import correlate
from reports.moe.pair_request_bootstrap import top10_share
from reports.moe.conditional_crossfit import candidates, evaluate
from reports.moe.pair_rank_stability import ranked_share, rank_tie_scores
from reports.moe.phase_support_sensitivity import support_metrics
from reports.moe.phase_hotset_ties import overlap_bounds, boundary
from reports.moe.phase_label_sensitivity import relabel_pairs
from reports.moe.conditional_fold_sensitivity import fold_assignments
from reports.moe.phase_window_reliability import split_actual_pairs
from reports.moe.native_source_audit import main as audit_native_sources
from reports.moe.hotspot_window_drift import token_orders,overlap as window_overlap


@unittest.skipUnless(find_spec('numpy'),'requires declared numpy analysis extra')
class ResearchControlTests(unittest.TestCase):
    def test_window_shuffle_preserves_compared_pool_and_partial_tail(self):
        for count in (14,32,33,103,128):
            orders=token_orders(count);complete=count//32*32
            for order in orders.values():
                self.assertEqual(sorted(order[:complete]),list(range(complete)))
                self.assertEqual(order[complete:],list(range(complete,count)))
                self.assertEqual(sorted(order),list(range(count)))
        from itertools import combinations
        a,b=[2,0,0,0],[0,2,0,0]
        actual=window_overlap(a,b,3)
        choices_a=[{0}|set(c) for c in combinations((1,2,3),2)]
        choices_b=[{1}|set(c) for c in combinations((0,2,3),2)]
        expected=sum(len(x&y)/3 for x in choices_a for y in choices_b)/9
        self.assertAlmostEqual(actual['overlap_independent_random_ties'],expected)


    def test_pair_training_tie_mass_bounds_and_expectation_are_exact(self):
        import numpy as np
        from itertools import combinations
        train=np.asarray([9, 2, 2, 2, 0, 0])
        target=np.asarray([1, 2, 4, 8, 3, 2])
        result=rank_tie_scores(train,target,.5)
        possible=[(1+sum(target[list(c)]))/target.sum() for c in combinations([1,2,3],2)]
        self.assertEqual(result['lower'],min(possible))
        self.assertEqual(result['upper'],max(possible))
        self.assertAlmostEqual(result['expected'],sum(possible)/len(possible))

    def test_fold_assignment_is_balanced_deterministic_and_outcome_free(self):
        for count in (28, 29, 30):
            for seed in (0, 20261201, 20261210):
                folds = fold_assignments(count, seed)
                self.assertEqual(folds, fold_assignments(count, seed))
                self.assertEqual(folds.count(0), count//2)
                self.assertEqual(folds.count(1), count-count//2)
                self.assertEqual(set(folds), {0, 1})
        self.assertEqual(fold_assignments(6, 0), [0, 0, 0, 1, 1, 1])

    def test_phase_relabeling_preserves_actual_pairs_and_observed_phase_sizes(self):
        import numpy as np
        from collections import Counter
        a, b = [(0,), (1,)], [(1,), (2,)]
        c, d = [(3,), (4,), (5,)], [(4,), (5,), (6,)]
        x, y, z, w = relabel_pairs(a, b, c, d, np.random.default_rng(3))
        self.assertEqual((len(x), len(z)), (2, 3))
        before = Counter((u[0], v[0]) for u, v in zip(a+c, b+d))
        after = Counter((int(u[0]), int(v[0])) for u, v in [*zip(x,y), *zip(z,w)])
        self.assertEqual(before, after)
        self.assertTrue(all(v == u + 1 for u, v in after))

    def test_tie_overlap_bounds_match_exhaustive_top_sets(self):
        from itertools import combinations
        import random
        rng = random.Random(19)
        for _ in range(100):
            a = [rng.randrange(4) for _ in range(6)]
            b = [rng.randrange(4) for _ in range(6)]
            size = rng.randrange(1, 6)
            def possible(values):
                fixed, ties, needed, _, _ = boundary(values, size)
                return [fixed | set(c) for c in combinations(ties, needed)]
            sets_a, sets_b = possible(a), possible(b)
            scores = [len(x & y)/size for x in sets_a for y in sets_b]
            result = overlap_bounds(a, b, size)
            self.assertAlmostEqual(result['overlap_low'], min(scores))
            self.assertAlmostEqual(result['overlap_high'], max(scores))
            self.assertAlmostEqual(result['overlap_independent_random_ties'], sum(scores)/len(scores))
        result = overlap_bounds([0]*6, [0]*6, 2)
        self.assertEqual(result['overlap_id_ties'], 1)
        self.assertAlmostEqual(result['overlap_independent_random_ties'], 1/3)
        self.assertEqual(result['prefill_zero_rank_slots'], 2)

    def test_phase_support_masks_do_not_turn_undefined_rank_into_zero(self):
        import numpy as np
        result = support_metrics(np.asarray([0, 1, 3, 0]), np.asarray([0, 3, 1, 0]))
        self.assertEqual(result['support_jaccard'], 1)
        self.assertAlmostEqual(result['rho_both_positive'], -1)
        self.assertGreater(result['rho_all_cells'], result['rho_both_positive'])
        result = support_metrics(np.zeros(4), np.zeros(4))
        self.assertIsNone(result['rho_all_cells'])
        self.assertIsNone(result['support_jaccard'])

    def test_heldout_conditional_rank_can_lose_to_marginal_popularity(self):
        import numpy as np
        # Training source0 chooses target1, while target2 is globally most popular.
        joint = np.asarray([[0, 8, 2, 0], [0, 0, 9, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        fitted = candidates(joint, np.asarray([10, 9, 0, 0]))
        self.assertEqual(fitted[0], 0)
        self.assertEqual(fitted[1].tolist(), [1])
        self.assertEqual(fitted[2].tolist(), [2])
        test = np.asarray([[0, 1, 9, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        result = evaluate(test, fitted)
        self.assertEqual(result['conditional_mass'], .1)
        self.assertEqual(result['marginal_mass'], .9)
        self.assertAlmostEqual(result['conditional_minus_marginal'], -.8)
        test[0] = 0
        self.assertIsNone(evaluate(test, fitted)['conditional_mass'])

    def test_pair_rank_heldout_evaluation_does_not_reselect_on_test(self):
        import numpy as np
        train = np.asarray([8, 1, 0, 0, 0, 0, 0, 0, 0, 0])
        target = np.asarray([1, 9, 0, 0, 0, 0, 0, 0, 0, 0])
        score, order = ranked_share(train, target)
        self.assertEqual(order.tolist(), [0])
        self.assertEqual(score, .1)
        self.assertEqual(float(top10_share(target)), .9)

    def test_source_audit_rejects_unknown_runtime_digest(self):
        root = Path(__file__).resolve().parents[3]
        # Build only metadata, never depend on research output or mutate real code.
        from workloads.moe.qwen.closed_loop import artifact
        source = artifact(root/'workloads/moe/qwen/compiler.py')
        source['sha256'] = '0'*64
        with tempfile.TemporaryDirectory() as directory:
            matrix = Path(directory)
            (matrix/'case').mkdir()
            (matrix/'matrix.json').write_text(json.dumps({'commands': {'case': []}}))
            (matrix/'completed.json').write_text(json.dumps({'runs': ['case']}))
            (matrix/'case/workflow.json').write_text(json.dumps({'source_modules': [source], 'nonexpert_cache_bytes': 0}))
            with patch('sys.argv', ['native_source_audit.py', str(matrix), '--out', str(matrix/'audit.json')]):
                with self.assertRaisesRegex(ValueError, 'causal runtime source changed'):
                    audit_native_sources()
            self.assertFalse((matrix/'audit.json').exists())

    def test_source_audit_requires_all_declared_causal_modules(self):
        with tempfile.TemporaryDirectory() as directory:
            matrix = Path(directory)
            (matrix/'case').mkdir()
            (matrix/'matrix.json').write_text(json.dumps({'commands': {'case': []}}))
            (matrix/'completed.json').write_text(json.dumps({'runs': ['case']}))
            (matrix/'case/workflow.json').write_text(json.dumps({'source_modules': [], 'nonexpert_cache_bytes': 0}))
            with patch('sys.argv', ['native_source_audit.py', str(matrix), '--out', str(matrix/'audit.json')]):
                with self.assertRaisesRegex(ValueError, 'missing required runtime source archive'):
                    audit_native_sources()
            self.assertFalse((matrix/'audit.json').exists())

    def test_random_window_split_preserves_actual_edges_and_disjoint_pair_ids(self):
        left = list(range(10))
        right = list(range(1, 11))
        a, b, c, d = split_actual_pairs(left, right, 4, 7)
        self.assertEqual((len(a), len(c)), (4, 4))
        self.assertFalse(set(a) & set(c))
        self.assertTrue(all(y == x + 1 for x, y in zip(a + c, b + d)))
        with self.assertRaises(ValueError):
            split_actual_pairs(left, right, 6, 7)

    def test_pooled_top10_recomputed_after_request_resampling(self):
        import numpy as np
        # 10 slots => one top slot. Each request is individually 100% sparse,
        # yet combining disjoint hot pairs yields 50%, not their mean100%.
        requests=np.asarray([[4]+[0]*9,[0,4]+[0]*8],dtype=float)
        self.assertEqual(top10_share(requests).tolist(),[1,1])
        self.assertEqual(float(top10_share(requests.sum(axis=0))),.5)
        self.assertEqual(float(top10_share(np.asarray([2,0])@requests)),1)

    def test_identical_nonconstant_conditional_windows_have_unit_rank_correlation(self):
        choices=[(0,1),(1,2),(0,2),(0,1)]
        result=correlate(choices[:-1],choices[1:],choices[:-1],choices[1:],4)
        self.assertAlmostEqual(result['joint_spearman'],1)
        self.assertAlmostEqual(result['conditional_common_spearman'],1)
        self.assertEqual(result['common_source_rows'],3)

    def test_no_common_source_row_leaves_conditional_correlation_undefined(self):
        result=correlate([(0,)],[(1,)],[(2,)],[(1,)],3)
        self.assertEqual(result['common_source_rows'],0)
        self.assertIsNone(result['conditional_common_spearman'])


if __name__=='__main__':unittest.main()
