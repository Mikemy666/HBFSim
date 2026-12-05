import sys
from pathlib import Path
import json
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from reports.moe.qwen_multirequest import load_samples


class MultiRequestTests(unittest.TestCase):
    def test_rejects_incomplete_or_replaced_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            manifest=dict(config=dict(samples=[dict(task='a',id='0')]),sources=[])
            (root/'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError,'incomplete'):load_samples(root)
            manifest['sources']=[dict(task='b',id='0')]
            (root/'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError,'identities'):load_samples(root)

    def test_changed_input_rejected_before_parsing(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'a.json').write_text('[]')
            manifest=dict(config=dict(samples=[dict(task='a',id='0')]),
                sources=[dict(task='a',id='0',key='a',artifact=dict(sha256='bad'))])
            (root/'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError,'digest'):load_samples(root)


if __name__=='__main__':unittest.main()
