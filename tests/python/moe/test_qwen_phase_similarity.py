import sys
from pathlib import Path
from dataclasses import replace
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from workloads.moe.qwen.routing import RoutingRecord,RoutingSample
from workloads.moe.qwen.phase_similarity import average_ranks,spearman,phase_profile


class PhaseTests(unittest.TestCase):
    def test_tied_ranks_and_undefined(self):
        self.assertEqual(average_ranks([3,0,3,1]),[3.5,1,3.5,2])
        self.assertAlmostEqual(spearman([1,2,3],[3,2,1]),-1)
        self.assertIsNone(spearman([1,1],[2,3]))

    def test_candidates_do_not_use_future_decode_and_keep_layers_separate(self):
        records=tuple(RoutingRecord('a',p,0,t,t,l,0,(e,),'') for p,t,l,e in
                      [('prefill',0,0,0),('prefill',1,0,0),('prefill',2,0,1),
                       ('decode',0,0,1),('decode',1,0,1)])
        records+=tuple(replace(r,layer_id=1,expert_ids=(2,)) for r in records)
        sample=RoutingSample(records,'',0,2,4,1,3,2)
        rows,candidates=phase_profile(sample,ks=(1,),early_steps=1)
        self.assertEqual([r['expert'] for r in candidates],[0,2])
        row=next(r for r in rows if r['layer']==0 and r['segment']=='all')
        self.assertEqual(row['activation_recall'],0)
        self.assertEqual(row['offline_hotset_recall'],1)
        self.assertEqual(row['uniform_expected_recall'],.25)
        self.assertEqual(row['decode_activations'],2)
        self.assertEqual(next(r for r in rows if r['layer']==1)['activation_recall'],1)


if __name__=='__main__':unittest.main()
