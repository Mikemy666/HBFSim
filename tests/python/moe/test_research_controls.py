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
from reports.moe.phase_window_reliability import split_actual_pairs
from reports.moe.native_source_audit import main as audit_native_sources


@unittest.skipUnless(find_spec('numpy'),'requires declared numpy analysis extra')
class ResearchControlTests(unittest.TestCase):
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
