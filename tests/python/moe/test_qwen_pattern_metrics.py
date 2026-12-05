"""Small independent oracles for role attribution and temporal boundaries."""
import sys
from pathlib import Path
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from reports.moe.qwen_pattern_metrics import role_summary, route_locality, decode_segments


class MetricTests(unittest.TestCase):
    def test_decode_segment_latency_is_a_batch_mean_not_a_sum(self):
        batches = [dict(batch=str(b),phase=p,hbf_weight_fill_bytes=str(fill),batch_latency_ns=str(ns))
                   for b,p,fill,ns in ((0,'prefill',100,9000000),(2,'decode',8,1000000),(7,'decode',2,3000000))]
        cache = [dict(batch=b,requested_bytes=10,hit_bytes=h) for b,h in ((0,0),(2,2),(7,8))]
        result = decode_segments(batches,cache,1)
        self.assertEqual(result[0]['byte_hit_rate'],.5)
        self.assertEqual(result[0]['mean_decode_batch_ms'],2)
        self.assertEqual(result[1]['mean_decode_batch_ms'],1)
        self.assertEqual(result[2]['mean_decode_batch_ms'],3)
        self.assertEqual(result[0]['hbf_weight_fill_bytes'],10)

    def test_role_segments_exclude_prefill_and_use_order_not_batch_id(self):
        def row(batch, phase, role, requested, hit, fill):
            return dict(batch=batch,phase=phase,role=role,requested_bytes=requested,
                        hit_bytes=hit,miss_requested_bytes=requested-hit,fill_bytes=fill)
        rows = [row(0,'prefill','expert',1000,0,1000),
                row(3,'decode','expert',10,2,12),row(3,'decode','head',6,6,0),
                row(9,'decode','expert',20,18,4),row(9,'decode','head',6,6,0)]
        result = {(r['segment'],r['role']):r for r in role_summary(rows,1)}
        self.assertEqual(result['all','expert']['requested_bytes'],30)
        self.assertEqual(result['all','expert']['fill_bytes'],16)
        self.assertEqual(result['startup','expert']['byte_hit_rate'],.2)
        self.assertEqual(result['later','expert']['byte_hit_rate'],.9)
        self.assertEqual(result['all','head']['byte_hit_rate'],1)
        self.assertIsNone(role_summary(rows,5)[-1]['byte_hit_rate'])

    def test_locality_excludes_prefill_and_crosses_no_request_or_layer(self):
        routes = [dict(request_id=r,layer=l,token_index=t,experts=e)
                  for r,l,t,e in [('a',0,0,[0,1]),('a',0,1,[0,1]),
                                  ('a',0,2,[1,2]),('b',0,1,[2,3]),('a',1,1,[2,3])]]
        rows = route_locality(routes,1,distances=(1,2))
        selected = next(r for r in rows if r['request_id']=='a' and r['layer']==0 and r['distance']==1)
        self.assertEqual(selected['valid_pairs'],1)
        self.assertAlmostEqual(selected['jaccard'],1/3)
        self.assertEqual(selected['overlap_recall'],.5)
        self.assertEqual(sum(r['valid_pairs'] for r in rows),1)


if __name__=='__main__':
    unittest.main()
