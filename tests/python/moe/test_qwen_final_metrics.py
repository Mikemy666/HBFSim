import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from reports.moe.qwen_final_metrics import reduce_reads


class FinalMetricTests(unittest.TestCase):
    def test_empty_read_batches_have_no_fabricated_latency_or_bandwidth(self):
        row=dict(transactions=0,logical_bytes=0,latency_work_ns=0,active_span_ns=None)
        result=reduce_reads([row],[10])
        self.assertIsNone(result['parent_mean_latency_ns'])
        self.assertIsNone(result['read_active_bandwidth_GBps'])
        self.assertEqual(result['decode_window_bandwidth_GBps'],0)
        with self.assertRaises(ValueError):
            reduce_reads([dict(row,transactions=1)],[10])

    def test_pooled_mean_and_distinct_time_denominators(self):
        reads=[dict(transactions=1,logical_bytes=20,latency_work_ns=10,active_span_ns=2),
               dict(transactions=3,logical_bytes=60,latency_work_ns=90,active_span_ns=6)]
        result=reduce_reads(reads,[10,30])
        self.assertEqual(result['parent_mean_latency_ns'],25)
        self.assertEqual(result['read_active_bandwidth_GBps'],10)
        self.assertEqual(result['decode_window_bandwidth_GBps'],2)
        self.assertIsNone(result['parent_p95_latency_ns'])


if __name__=='__main__':unittest.main()
