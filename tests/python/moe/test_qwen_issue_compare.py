"""Adversarial checks for paired-comparison fairness, using archived fixtures."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from reports.moe.qwen_issue_compare import compare


class CompareTests(unittest.TestCase):
    def test_rejects_wrong_target_batch_before_reading_results(self):
        with tempfile.TemporaryDirectory() as directory:
            left=Path(directory)/'a';right=Path(directory)/'b'
            left.mkdir();right.mkdir()
            for root in (left,right):
                (root/'workflow.json').write_text(json.dumps(dict(issue_batch='4')))
            with self.assertRaisesRegex(ValueError,'requested batch'):
                compare(left,right,'1')

    def test_rejects_placement_change(self):
        with tempfile.TemporaryDirectory() as directory:
            left=Path(directory)/'a';right=Path(directory)/'b'
            for i,root in enumerate((left,right)):
                (root/'weights-hbf-staged').mkdir(parents=True)
                (root/'workflow.json').write_text(json.dumps(dict(issue_batch='1',scenarios=['weights-hbf-staged'])))
                (root/'weights-hbf-staged/placement.json').write_text(json.dumps(dict(cache_bytes=i)))
            with self.assertRaisesRegex(ValueError,'placement differs'):
                compare(left,right,'1')


if __name__=='__main__':unittest.main()
