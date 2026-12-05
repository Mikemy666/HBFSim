import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from reports.moe.qwen_plane_load import resource_loads


class PlaneLoadTests(unittest.TestCase):
    def test_physical_plane_order_and_zero_resources(self):
        h=dict(stacks=2,channels_per_stack=2,dies_per_channel=2,planes_per_die=2,bins=16)
        loads=resource_loads(h,[0]*11+[4096]+[0]*4)
        self.assertEqual(loads['plane',(1,0,1,1)],4096)
        self.assertEqual(loads['channel',(1,0,-1,-1)],4096)
        self.assertEqual(loads['stack',(0,-1,-1,-1)],0)
        self.assertEqual(sum(v for (level,_),v in loads.items() if level=='plane'),4096)
        self.assertEqual(len([k for k in loads if k[0]=='plane']),16)

    def test_rejects_coarse_bins_and_invalid_deltas(self):
        h=dict(stacks=1,channels_per_stack=1,dies_per_channel=1,planes_per_die=2,bins=1)
        with self.assertRaises(ValueError): resource_loads(h,[4096])
        h['bins']=2
        with self.assertRaises(ValueError): resource_loads(h,[-1,1])


if __name__=='__main__': unittest.main()
