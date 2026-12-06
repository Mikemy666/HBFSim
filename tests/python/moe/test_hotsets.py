"""Hand-computed hotset ranking, unequal request lengths and held-out targets."""
from importlib.util import find_spec
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from workloads.moe.analysis.hotsets import coverage,ranked_experts,request_mean_frequency


class HotsetTests(unittest.TestCase):
    def test_ties_and_coverage_are_deterministic(self):
        self.assertEqual(ranked_experts([.2,.4,.4,0]),[1,2,0,3])
        self.assertEqual(coverage([1,2,3,4],[1,3]),.6)

    @unittest.skipUnless(find_spec('numpy'),'requires declared numpy analysis extra')
    def test_long_request_does_not_dominate_request_mean(self):
        frequencies=request_mean_frequency([[[100,0]],[[0,1]]])
        self.assertEqual(frequencies.tolist(),[[.5,.5]])
        self.assertEqual(ranked_experts(frequencies[0]),[0,1])
        # A request-held-out target not used in ranks can disagree completely.
        self.assertEqual(coverage([0,4],ranked_experts(frequencies[0])[:1]),0)

    def test_empty_target_is_not_given_zero_coverage(self):
        with self.assertRaises(ValueError):coverage([0,0],[0])


if __name__=='__main__':unittest.main()
