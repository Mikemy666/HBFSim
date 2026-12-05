import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from reports.moe.qwen_expert_contention import overlaps,classify,pair_relation,EXPERT


class ContentionTests(unittest.TestCase):
    def test_pair_relation_distinguishes_layer_and_expert(self):
        audit={'a':dict(layer=0,expert=1),'b':dict(layer=1,expert=1),'c':dict(layer=0,expert=2)}
        a=dict(operation_id='a');b=dict(operation_id='b');c=dict(operation_id='c')
        self.assertEqual(pair_relation(a,a,audit),'same_expert')
        self.assertEqual(pair_relation(a,b,audit),'cross_layer')
        self.assertEqual(pair_relation(a,c,audit),'same_layer_other_expert')

    def test_overlap_split_and_uncovered_wait(self):
        waits=[dict(start_ns=1,end_ns=9)]
        services=[dict(start_ns=0,end_ns=3),dict(start_ns=5,end_ns=8)]
        rows=list(overlaps(waits,services))
        self.assertEqual([r[2] for r in rows],[2,3,3])
        self.assertIsNone(rows[-1][1])
        self.assertEqual(sum(r[2] for r in rows),8)

    def test_rejects_overlapping_subarray_services(self):
        with self.assertRaises(ValueError):
            list(overlaps([], [dict(start_ns=0,end_ns=3),dict(start_ns=2,end_ns=4)]))

    def test_identity_is_full_object_not_expert_number(self):
        a=dict(role=EXPERT,object_id='layer/0/expert/1')
        b=dict(role=EXPERT,object_id='layer/1/expert/1')
        self.assertEqual(classify(a,a,'user/array_read'),'same_expert')
        self.assertEqual(classify(a,b,'user/array_read'),'other_expert')
        self.assertEqual(classify(a,b,'mapping/array_read'),'mapping_metadata')
        self.assertEqual(classify(a,dict(role='head',object_id='head'),'user/array_read'),'other_weight_role')


if __name__=='__main__':unittest.main()
