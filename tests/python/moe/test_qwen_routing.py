#!/usr/bin/env python3
"""Qwen dataset-format tests; fixtures are synthetic, not research evidence."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from workloads.moe.qwen.routing import parse_routing  # noqa: E402


def request_fixture() -> list:
    return [
        {"0": [[3, 1], [0, 2]], "1": [[1, 0], [2, 3]]},
        {"0": [[2, 1]], "1": [[3, 0]]},
        {"0": [[0, 3]], "1": [[1, 2]]},
    ]


class QwenRoutingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "sample.json"

    def parse(self, data: object):
        self.path.write_text(json.dumps(data), encoding="utf-8")
        return parse_routing(self.path, request_id="request-0", num_layers=2, num_experts=4, top_k=2)

    def test_phase_counts_order_identities_and_no_input_mutation(self) -> None:
        sample = self.parse(request_fixture())
        self.assertEqual(sample.summary(), {
            "requests": 1, "source_entries": 3, "prefill_tokens": 2, "decode_tokens": 2,
            "moe_layers": 2, "experts_per_layer": 4, "top_k": 2, "routing_records": 8,
            "prefill_expert_activations": 8, "decode_expert_activations": 8,
            "total_expert_activations": 16, "unique_layer_expert_pairs": 8,
        })
        self.assertEqual([(r.phase, r.phase_token_index, r.layer_id, r.layer_execution_id)
                          for r in sample.records], [
            ("prefill", 0, 0, 0), ("prefill", 1, 0, 0),
            ("prefill", 0, 1, 1), ("prefill", 1, 1, 1),
            ("decode", 0, 0, 2), ("decode", 0, 1, 3),
            ("decode", 1, 0, 4), ("decode", 1, 1, 5),
        ])
        self.assertEqual(sample.records[0].expert_ids, (3, 1))
        self.assertEqual(sample.records[4].model_token_index, 2)
        self.assertEqual(sample.records[6].model_token_index, 3)
        self.assertEqual(sample.records[4].source_location, '$[1]["0"][0]')
        self.assertEqual(sample.source_sha256, hashlib.sha256(self.path.read_bytes()).hexdigest())

    def test_layer_dictionary_order_is_not_execution_identity(self) -> None:
        data = request_fixture()
        for index, layers in enumerate(data):
            data[index] = dict(reversed(list(layers.items())))
        sample = self.parse(data)
        self.assertEqual([r.layer_id for r in sample.records], [0, 0, 1, 1, 0, 1, 0, 1])

    def test_invalid_root_and_layer_coverage(self) -> None:
        for value in ([], {}, [None], [{"0": [[0, 1]]}], [{"0": [[0, 1]], "2": [[0, 1]]}]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.parse(value)

    def test_null_empty_and_inconsistent_prefill_are_rejected(self) -> None:
        for rows in (None, [], [[0, 1]], [0, 1]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                data = request_fixture()
                data[0]["1"] = rows
                self.parse(data)

    def test_decode_cannot_have_multiple_tokens_or_flat_expert_list(self) -> None:
        for rows in ([[0, 1], [2, 3]], [0, 1], []):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                data = request_fixture()
                data[1]["0"] = rows
                self.parse(data)

    def test_expert_validation_rejects_duplicates_ranges_types_and_counts(self) -> None:
        for experts in ([0], [0, 1, 2], [0, 0], [-1, 0], [0, 4], [True, 1], [0.0, 1], ["0", 1], None):
            with self.subTest(experts=experts), self.assertRaises(ValueError):
                data = request_fixture()
                data[1]["0"] = [experts]
                self.parse(data)

    def test_duplicate_json_keys_are_not_silently_overwritten(self) -> None:
        self.path.write_text('[{"0":[[0,1]],"0":[[2,3]],"1":[[0,1]]}]')
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            parse_routing(self.path, request_id="0", num_layers=2, num_experts=4, top_k=2)

    def test_missing_later_layer_is_not_renumbered(self) -> None:
        data = request_fixture()
        del data[-1]["0"]
        with self.assertRaisesRegex(ValueError, "entry 2"):
            self.parse(data)


if __name__ == "__main__":
    unittest.main()
