import os
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import json
import tempfile
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
sys.path.insert(1,os.environ.get('SERVELOOP_ROOT',str(ROOT.parent/'ServeLoop')))
from workloads.moe.qwen.issue_policy import serial_edges,miss_only_edges
from workloads.moe.qwen.layout_control import permute_expert_extents,affinity_order,prefill_affinity
from serveloop.placement import ObjectAddress
from reports.moe.qwen_prefetch_feasibility import replay


class IssuePolicyTests(unittest.TestCase):
    def test_extent_control_conserves_slots_and_nonexpert_address(self):
        objects={str(i):SimpleNamespace(id=str(i),kind='expert_weight',layer=i//2,expert=i%2,bytes=4096) for i in range(4)}
        objects['shared']=SimpleNamespace(id='shared',kind='router',bytes=4096)
        placed={name:ObjectAddress(object_id=name,target='HBF_LOGICAL',addr=i*8192,bytes=4096) for i,name in enumerate(objects)}
        mapped,records=permute_expert_extents(objects,placed,'expert-interleaved')
        self.assertEqual([mapped[str(i)].addr for i in range(4)],[0,16384,8192,24576])
        self.assertEqual(mapped['shared'],placed['shared'])
        self.assertEqual(permute_expert_extents(objects,placed,'default')[0],placed)
        self.assertEqual(sorted(r['old_addr'] for r in records),sorted(r['new_addr'] for r in records))
        placed['1']=ObjectAddress(object_id='1',target='HBF_LOGICAL',addr=8192,bytes=2048)
        with self.assertRaises(ValueError):permute_expert_extents(objects,placed,'expert-interleaved')

    def test_affinity_control_uses_physical_overlap_and_prefill_only(self):
        import numpy as np
        from tests.python.moe.test_qwen_routing import request_fixture
        objects=[SimpleNamespace(id=str(i),layer=0,expert=i) for i in range(3)]
        slots=[SimpleNamespace(addr=i,bytes=4096) for i in range(3)]
        affinity=np.asarray([[0,2,0],[2,0,0],[0,0,0]])
        with patch('workloads.moe.qwen.physical_layout.plane_pages',side_effect=lambda addr,size:np.asarray([[10,0],[10,0],[0,10]][addr])):
            assignments=affinity_order(objects,slots,{0:affinity})
        self.assertEqual([(o.expert,p.addr) for o,p in assignments],[(0,0),(1,2),(2,1)])
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'route.json';raw=request_fixture();path.write_text(json.dumps(raw))
            before=prefill_affinity(path,layers=2,experts=4,total_layers=2,top_k=2)
            for entry in raw[1:]:
                for layer in entry:
                    entry[layer]=[[2,3]]
            path.write_text(json.dumps(raw))
            after=prefill_affinity(path,layers=2,experts=4,total_layers=2,top_k=2)
            for layer in before:np.testing.assert_array_equal(before[layer],after[layer])

    def test_prefetch_cost_includes_displacement_and_unused_reads(self):
        # Prefill leaves A,B resident. Unneeded C evicts A; demand A then B
        # loses two baseline hits. C is evicted before ever being consumed.
        base,_=replay([1,2,1,2],[4,4,4,4],2,2)
        trial,_=replay([1,2,1,2],[4,4,4,4],2,2,[(3,3)])
        self.assertEqual(base['decode_fill_bytes'],0)
        self.assertEqual(trial['decode_fill_bytes'],8)
        self.assertEqual(trial['prefetch_fill_bytes'],3)
        self.assertEqual(trial['prefetch_evicted_unused'],1)
        # Existing candidates incur no extra read; final partial chunk is exact.
        hit,_=replay([1,2,3],[4,4,3],2,3,[(1,4),(3,3)])
        self.assertEqual(hit['prefetch_fill_bytes'],3)
        self.assertEqual(hit['candidate_useful_bytes'],3)
        self.assertEqual(hit['decode_fill_bytes'],0)
        promoted,_=replay([1,2,3],[4,4,4],3,3,[(1,4),(4,4)])
        self.assertEqual(promoted['boundary_candidate_slots'],2)

    def test_miss_only_skips_hits_and_joins_all_installs(self):
        experts=[SimpleNamespace(id=x) for x in ('a','hit','b','c')]
        origins=[dict(operation_id=x,transaction_id=x+'read') for x in ('a','b','c')]
        tx=[]
        for x in ('a','b','c'):
            tx.append(SimpleNamespace(id=x+'link',target='D2D_HBF_TO_HBM',op='R',dependencies=(x+'read',)))
            for i in (0,1):
                tx.append(SimpleNamespace(id=x+str(i),target='HBM',op='W',dependencies=(x+'link','old-consumer')))
        audit={x:dict(layer=l) for x,l in (('a',0),('hit',0),('b',0),('c',1))}
        self.assertEqual(miss_only_edges(experts,origins,tx,audit),{'bread':('a0','a1')})
        self.assertEqual(miss_only_edges(experts[:2],origins,tx,audit),{})
        self.assertEqual(miss_only_edges(experts,origins,tx,audit,window=2),{})

    def test_window_uses_fixed_lanes_and_waits_all_install_fragments(self):
        experts=[SimpleNamespace(id=str(i)) for i in range(5)]
        origins=[dict(operation_id=op.id,transaction_id=op.id+'r') for op in experts]
        tx=[]
        for op in experts:
            tx.append(SimpleNamespace(id=op.id+'link',target='D2D_HBF_TO_HBM',op='R',dependencies=(op.id+'r',)))
            tx.append(SimpleNamespace(id=op.id+'write',target='HBM',op='W',dependencies=(op.id+'link',)))
        audit={op.id:dict(layer=0) for op in experts}
        self.assertEqual(miss_only_edges(experts,origins,tx,audit,2),
                         {'2r':('0write',),'3r':('1write',),'4r':('2write',)})
        self.assertEqual(miss_only_edges(experts,origins,tx,audit,4),{'4r':('0write',)})
        with self.assertRaises(ValueError):miss_only_edges(experts,origins,tx,audit,0)

    def test_layer_boundaries_cache_hits_and_multiple_fill_chunks(self):
        experts=[SimpleNamespace(id=x) for x in ('a','b','c','d')]
        origins=[dict(operation_id=x,transaction_id=y) for x,y in (('a','a0'),('c','c0'),('c','c1'),('d','d0'))]
        terminals={x:x+'ready' for x in ('a','b','c','d')}
        audit={x:dict(layer=l) for x,l in (('a',0),('b',0),('c',0),('d',1))}
        self.assertEqual(serial_edges(experts,origins,terminals,audit),{'c0':'bready','c1':'bready'})


if __name__=='__main__':unittest.main()
