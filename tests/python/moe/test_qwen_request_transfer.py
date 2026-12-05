import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from reports.moe.qwen_request_transfer import evaluate


class TransferTests(unittest.TestCase):
    def test_source_ranking_never_uses_target_counts(self):
        source=[SimpleNamespace(expert_ids=(0,))]*3+[SimpleNamespace(expert_ids=(1,))]
        target=[SimpleNamespace(expert_ids=(2,))]*4
        row=evaluate(source,target,4,ks=(1,))[0]
        self.assertEqual(row['recall'],0)
        self.assertEqual(row['target_oracle_recall'],1)
        self.assertEqual(row['uniform_expected'],.25)
        with self.assertRaises(ValueError):evaluate([],target,4)



class TargetComparisonTests(unittest.TestCase):
    def test_target_means_keep_groups_separate(self):
        from reports.moe.qwen_transfer_plot import target_comparisons
        rows=[dict(k='16',target_request='a',relation=relation,recall=str(value))
              for relation,value in [('same_task',.4),('cross_task',.1),('cross_task',.3)]]
        row=target_comparisons(rows)[0]
        self.assertAlmostEqual(row['difference'],.2)
        with self.assertRaises(ValueError):target_comparisons(rows[:1])

if __name__=='__main__':unittest.main()
