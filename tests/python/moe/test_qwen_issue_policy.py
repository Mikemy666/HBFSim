import os
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
sys.path.insert(1,os.environ.get('SERVELOOP_ROOT',str(ROOT.parent/'ServeLoop')))
from workloads.moe.qwen.issue_policy import serial_edges


class IssuePolicyTests(unittest.TestCase):
    def test_layer_boundaries_cache_hits_and_multiple_fill_chunks(self):
        experts=[SimpleNamespace(id=x) for x in ('a','b','c','d')]
        origins=[dict(operation_id=x,transaction_id=y) for x,y in (('a','a0'),('c','c0'),('c','c1'),('d','d0'))]
        terminals={x:x+'ready' for x in ('a','b','c','d')}
        audit={x:dict(layer=l) for x,l in (('a',0),('b',0),('c',0),('d',1))}
        self.assertEqual(serial_edges(experts,origins,terminals,audit),{'c0':'bready','c1':'bready'})


if __name__=='__main__':unittest.main()
