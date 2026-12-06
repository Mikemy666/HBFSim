"""Independent explicit MRU list and finite-LRU tests for exact distances."""
from pathlib import Path
from collections import OrderedDict
import random
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from workloads.moe.analysis.reuse_distance import chunk_events,stack_distances


class ReuseDistanceTests(unittest.TestCase):
    def test_hand_trace_and_stack_boundary(self):
        trace=[1,2,1,3,2,1]
        self.assertEqual(list(stack_distances(trace)),[-1,-1,1,-1,2,2])
        for slots in (1,2,3):
            resident=OrderedDict();expected=[]
            for key in trace:
                expected.append(key in resident)
                if key in resident:resident.move_to_end(key)
                else:
                    if len(resident)==slots:resident.popitem(last=False)
                    resident[key]=True
            self.assertEqual([0<=d<slots for d in stack_distances(trace)],expected)

    def test_random_trace_matches_explicit_unbounded_stack(self):
        rng=random.Random(177);trace=[rng.randrange(37) for _ in range(3000)]
        stack=[];expected=[]
        for key in trace:
            expected.append(stack.index(key) if key in stack else -1)
            if key in stack:stack.remove(key)
            stack.insert(0,key)
        self.assertEqual(list(stack_distances(trace)),expected)

    def test_partial_chunks_and_prefill_state(self):
        def op(name,offset,size,role='weights'):
            return SimpleNamespace(op='R',object_id=name,offset=offset,bytes=size,role=role)
        def batch(index,phase,operations):
            return SimpleNamespace(schedule=SimpleNamespace(batch_id=index,slices=[SimpleNamespace(phase=phase)]),operations=operations)
        events=chunk_events([batch(0,'prefill',[op('a',0,10)]),
            batch(1,'decode',[op('a',7,3),op('b',0,1),op('kv',0,2)])],{'a':10,'b':8},8)
        self.assertEqual(list(events['identities']),[0,1,0,1,2])
        self.assertEqual(list(events['requested']),[8,2,1,2,1])
        self.assertEqual(list(events['fills']),[8,2,8,2,8])
        self.assertEqual(events['prefill_events'],2)
        self.assertEqual(list(stack_distances(events['identities'])),[-1,-1,1,1,-1])


if __name__=='__main__':unittest.main()
