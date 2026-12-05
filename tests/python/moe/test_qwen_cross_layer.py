import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from workloads.moe.qwen.routing import RoutingRecord,RoutingSample
from workloads.moe.qwen.cross_layer import cross_layer_profile


class CrossLayerTests(unittest.TestCase):
    def test_token_split_excludes_transition_to_first_test_target(self):
        records=tuple(RoutingRecord('r','decode',t+1,t,t,0,t,(e,),'')
                      for t,e in enumerate((0,1,2,2)))
        sample=RoutingSample(records,'',0,1,3,1,0,4)
        pairs,rows=cross_layer_profile(sample,split=2,ks=(1,),relation='token')
        self.assertEqual(rows[0]['train_tokens'],1)
        self.assertEqual(rows[0]['test_tokens'],2)
        trained=[r for r in pairs if r['joint_activations']]
        self.assertEqual([(r['source_expert'],r['target_expert']) for r in trained],[(0,1)])
        self.assertEqual(rows[0]['unseen_source_activations'],2)

    def test_set_conditional_denominator_and_no_future_training(self):
        records=[]
        for t,(a,b) in enumerate([((0,1),(2,3)),((0,2),(1,3)),((0,1),(0,1)),((0,1),(0,1))]):
            for l,e in enumerate((a,b)):
                records.append(RoutingRecord('r','decode',t+1,t,t,l,t*2+l,e,''))
        sample=RoutingSample(tuple(records),'',0,2,4,2,0,4)
        pairs,rows=cross_layer_profile(sample,split=2,ks=(1,2))
        selected=[r for r in pairs if r['source_expert']==0]
        self.assertEqual(sum(r['conditional_activation_probability'] for r in selected),2)
        self.assertEqual(next(r for r in selected if r['target_expert']==0)['conditional_activation_probability'],0)
        self.assertIsNone(next(r for r in pairs if r['source_expert']==3)['conditional_activation_probability'])
        self.assertEqual(rows[0]['train_tokens'],2)
        self.assertEqual(rows[0]['test_tokens'],2)
        self.assertEqual(rows[0]['conditional_recall'],0)


if __name__=='__main__':unittest.main()
