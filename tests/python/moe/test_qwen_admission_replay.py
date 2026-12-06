import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
sys.path.insert(1,str(Path(__file__).resolve().parents[4]/'ServeLoop'))
from collections import OrderedDict
from reports.moe.qwen_admission_replay import replay,access_chunk


class AdmissionTests(unittest.TestCase):
    def test_second_reference_requires_two_misses_before_hit(self):
        resident=OrderedDict();history=OrderedDict()
        results=[access_chunk('a',2,'second-reference',resident,history) for _ in range(3)]
        self.assertEqual(results,[(False,False),(False,True),(True,False)])

    def test_history_is_bounded_and_hits_update_resident_lru(self):
        resident=OrderedDict();history=OrderedDict()
        for key in ('a','b','c'):
            access_chunk(key,2,'second-reference',resident,history)
        self.assertEqual(list(history),['b','c'])
        self.assertEqual(access_chunk('a',2,'second-reference',resident,history),(False,False))
        resident.clear();history.clear()
        for key in ('a','b','a','c'):
            access_chunk(key,2,'lru',resident,history)
        self.assertEqual(list(resident),['a','c'])
        with self.assertRaises(ValueError):access_chunk('x',0,'lru',resident,history)

    def test_unknown_policy_rejected(self):
        with self.assertRaises(ValueError):replay(Path('/nonexistent'),'invalid')


if __name__=='__main__':unittest.main()
