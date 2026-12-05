import os
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
sys.path.insert(1,os.environ.get('SERVELOOP_ROOT',str(ROOT.parent/'ServeLoop')))
from workloads.moe.qwen.issue_policy import serial_edges,miss_only_edges


class IssuePolicyTests(unittest.TestCase):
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
