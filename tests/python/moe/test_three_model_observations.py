import unittest
from reports.moe.three_model_observations import MODELS, TASKS, request_summary


class RequestSummaryTests(unittest.TestCase):
    def test_top1_pair_metrics_remain_undefined_in_summary(self):
        rows = [dict(model=model, task=task, pair=None)
                for model in MODELS for task in TASKS for _ in range(30)]
        for row in request_summary(rows, ['pair'], draws=100):
            self.assertEqual(row['defined_requests'], 0)
            self.assertIsNone(row['mean'])
            self.assertIsNone(row['ci025'])
            self.assertIsNone(row['ci975'])

    def test_strata_and_prefixes_do_not_pool_requests(self):
        rows = [dict(model=model, task=task, value=offset + i)
                for offset, model in enumerate(MODELS)
                for task in TASKS for i in range(30)]
        result = request_summary(rows, ['value'], draws=100)
        self.assertEqual(len(result), 45)
        for row in result:
            expected = MODELS.index(row['model']) + (row['requests'] - 1) / 2
            self.assertEqual(row['mean'], expected)
            self.assertLessEqual(row['ci025'], row['mean'])
            self.assertGreaterEqual(row['ci975'], row['mean'])
        self.assertEqual(result, request_summary(rows, ['value'], draws=100))

    def test_constant_requests_have_zero_width_interval(self):
        rows = [dict(model=model, task=task, value=7)
                for model in MODELS for task in TASKS for _ in range(28)]
        for row in request_summary(rows, ['value'], draws=100):
            self.assertEqual((row['mean'], row['ci025'], row['ci975']), (7, 7, 7))
            self.assertIn(row['requests'], (2, 5, 10, 20, 28))
