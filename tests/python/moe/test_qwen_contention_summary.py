import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from reports.moe.qwen_contention_summary import summarize


class SummaryTests(unittest.TestCase):
    def test_cache_hits_and_zero_wait_are_explicit(self):
        traffic=[dict(layer='0',object_id='a',logical_demand_bytes='10',hbf_fill_bytes='10'),
                 dict(layer='0',object_id='b',logical_demand_bytes='10',hbf_fill_bytes='0'),
                 dict(layer='1',object_id='c',logical_demand_bytes='10',hbf_fill_bytes='0')]
        overlaps=[dict(expert_object='a',overlap_class='same_expert',wait_work_ns='3'),
                  dict(expert_object='a',overlap_class='uncovered_by_recorded_service',wait_work_ns='1')]
        rows=summarize(traffic,overlaps,[])
        self.assertEqual(rows[0]['experts_with_hbf_fill'],1)
        self.assertEqual(rows[0]['subarray_wait_work_ns'],4)
        self.assertEqual(rows[0]['uncovered_work_ns'],1)
        self.assertEqual(rows[0]['other_expert_share'],0)
        self.assertIsNone(rows[1]['other_expert_share'])


if __name__=='__main__':unittest.main()
