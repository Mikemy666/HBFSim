import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from reports.moe.qwen_resource_events import union_duration


class ResourceEventTests(unittest.TestCase):
    def test_busy_union_counts_overlapping_service_once(self):
        self.assertEqual(union_duration([(3,7),(0,5),(8,10),(2,4)]),9)
        self.assertEqual(union_duration([]),0)
        self.assertEqual(union_duration([(0,1),(1,2)]),2)


if __name__=='__main__':unittest.main()
