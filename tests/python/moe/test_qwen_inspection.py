#!/usr/bin/env python3
"""Exercise offline inspection/export with synthetic, explicitly local fixtures."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from tests.python.moe.test_qwen_model_bytes import model_fixture  # noqa: E402
from tests.python.moe.test_qwen_routing import request_fixture  # noqa: E402
from workloads.moe.qwen.inspect_routing import inspect_request  # noqa: E402


class QwenInspectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.raw = self.root/'input.json'
        self.raw.write_text(json.dumps(request_fixture()))
        self.metadata = self.root/'metadata'
        self.metadata.mkdir()
        names = ('config.json', 'model.safetensors.index.json', 'first_shard.header.json')
        sources = []
        for name, value in zip(names, model_fixture()):
            payload = json.dumps(value).encode()
            (self.metadata/name).write_bytes(payload)
            sources.append({
                'file': name, 'bytes': len(payload), 'sha256': hashlib.sha256(payload).hexdigest(),
                'url': f'https://huggingface.co/Qwen/Qwen3-235B-A22B-FP8/resolve/fixture-revision/{name}',
            })
        (self.metadata/'source.json').write_text(json.dumps({
            'repository': 'Qwen/Qwen3-235B-A22B-FP8', 'revision': 'fixture-revision', 'files': sources[:2],
        }))
        sources[2]['shard'] = 'first.safetensors'
        (self.metadata/'header_source.json').write_text(json.dumps(sources[2]))

    def test_export_can_be_traced_back_to_all_original_rows(self) -> None:
        before = self.raw.read_bytes()
        out = self.root/'inspection'
        report = inspect_request(self.raw, self.metadata, out, request_id='sample-0',
                                 source_url='local synthetic test fixture')
        self.assertEqual(self.raw.read_bytes(), before)
        self.assertEqual(report['summary']['total_expert_activations'], 16)
        self.assertEqual(report['source']['sha256'], hashlib.sha256(before).hexdigest())
        with (out/'routing.csv').open(newline='') as stream:
            records = list(csv.DictReader(stream))
        self.assertEqual(len(records), 8)
        for row in records:
            entry, layer, token = (int(row[k]) for k in ('source_entry', 'layer_id', 'phase_token_index'))
            token_row = token if row['phase'] == 'prefill' else 0
            self.assertEqual(json.loads(row['expert_ids']), request_fixture()[entry][str(layer)][token_row])
        with (out/'expert_counts.csv').open(newline='') as stream:
            counts = list(csv.DictReader(stream))
        self.assertEqual(len(counts), 16)  # two phases, two layers, four experts
        self.assertEqual(sum(int(row['activation_count']) for row in counts), 16)
        repeated = self.root/'repeated'
        inspect_request(self.raw, self.metadata, repeated, request_id='sample-0',
                        source_url='local synthetic test fixture')
        for path in out.iterdir():
            self.assertEqual(path.read_bytes(), (repeated/path.name).read_bytes())
        with self.assertRaises(FileExistsError):
            inspect_request(self.raw, self.metadata, out, request_id='sample-0', source_url='local')
        self.assertEqual(self.raw.read_bytes(), before)

    def test_invalid_data_fails_before_creating_output_directory(self) -> None:
        data = request_fixture()
        data[1]['0'] = [[0, 0]]
        self.raw.write_text(json.dumps(data))
        out = self.root/'invalid'
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            inspect_request(self.raw, self.metadata, out, request_id='0', source_url='local')
        self.assertFalse(out.exists())

    def test_cli_works_outside_checkout(self) -> None:
        command = [sys.executable, '-B', str(ROOT/'workloads/moe/qwen/inspect_routing.py'),
                   '--input', str(self.raw), '--model-metadata', str(self.metadata),
                   '--source-url', 'local synthetic fixture', '--out', str(self.root/'cli')]
        result = subprocess.run(command, cwd=self.root, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue((self.root/'cli/model_bytes.json').is_file())

    def test_metadata_digest_and_revision_drift_are_rejected(self) -> None:
        source = json.loads((self.metadata/'source.json').read_text())
        source['files'][0]['url'] = source['files'][0]['url'].replace('fixture-revision', 'other-revision')
        (self.metadata/'source.json').write_text(json.dumps(source))
        with self.assertRaisesRegex(ValueError, 'revision'):
            inspect_request(self.raw, self.metadata, self.root/'bad', request_id='0', source_url='local')


if __name__ == '__main__':
    unittest.main()
