#!/usr/bin/env python3
"""Independent expert matrix/scale arithmetic and evidence rejection tests."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from workloads.moe.qwen.model_bytes import audit_model, load_model_audit  # noqa: E402


def model_fixture() -> tuple[dict, dict, dict]:
    config = {
        "model_type": "qwen3_moe", "num_hidden_layers": 2, "num_experts": 4,
        "num_experts_per_tok": 2, "hidden_size": 4096, "moe_intermediate_size": 1536,
        "num_key_value_heads": 4, "head_dim": 128,
        "decoder_sparse_step": 1, "mlp_only_layers": [],
        "quantization_config": {"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128]},
    }
    index = {"weight_map": {
        f"model.layers.{layer}.mlp.experts.{expert}.{projection}.{suffix}": "first.safetensors"
        for layer in range(2) for expert in range(4)
        for projection in ("gate_proj", "up_proj", "down_proj")
        for suffix in ("weight", "weight_scale_inv")
    }}
    header = {}
    offset = 0
    for projection in ("gate_proj", "up_proj", "down_proj"):
        weight_shape = [4096, 1536] if projection == "down_proj" else [1536, 4096]
        scale_shape = [32, 12] if projection == "down_proj" else [12, 32]
        for suffix, dtype, shape, size in (
            ("weight", "F8_E4M3", weight_shape, 6291456),
            ("weight_scale_inv", "F32", scale_shape, 1536),
        ):
            header[f"model.layers.0.mlp.experts.0.{projection}.{suffix}"] = {
                "dtype": dtype, "shape": shape, "data_offsets": [offset, offset + size],
            }
            offset += size
    return config, index, header


class QwenModelBytesTests(unittest.TestCase):
    def test_fp8_matrices_and_fp32_scales_have_exact_distinct_byte_counts(self) -> None:
        report = audit_model(*model_fixture())
        self.assertEqual(report["expert_weight_bytes"], 18874368)
        self.assertEqual(report["expert_scale_bytes"], 4608)
        self.assertEqual(report["expert_payload_bytes"], 18878976)
        self.assertEqual(report["candidate_layouts"], {
            "packed_expert_4KiB": {"bytes": 18882560, "requests": 4610, "padding_bytes": 3584},
            "separate_tensors_4KiB": {"bytes": 18886656, "requests": 4611, "padding_bytes": 7680},
        })
        self.assertEqual(report["kv_bytes_per_token_per_layer_bf16"], 2048)
        self.assertEqual(report["evidence"]["indexed_expert_tensors"], 48)
        self.assertFalse(report["evidence"]["all_shard_shapes_verified"])

    def test_bf16_scales_cannot_be_silently_assumed(self) -> None:
        config, index, header = model_fixture()
        header['model.layers.0.mlp.experts.0.up_proj.weight_scale_inv']['dtype'] = 'BF16'
        with self.assertRaisesRegex(ValueError, "dtype/shape"):
            audit_model(config, index, header)

    def test_missing_or_extra_expert_index_entries_are_rejected(self) -> None:
        for extra in (False, True):
            config, index, header = model_fixture()
            if extra:
                index['weight_map']['model.layers.0.mlp.experts.4.up_proj.weight'] = 'first.safetensors'
            else:
                del index['weight_map']['model.layers.1.mlp.experts.3.up_proj.weight']
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, "coverage"):
                audit_model(config, index, header)

    def test_shape_and_tensor_byte_extent_must_agree(self) -> None:
        for field, value in (("shape", [1536, 4095]), ("data_offsets", [0, 10]),
                             ("data_offsets", [True, 6291457])):
            config, index, header = model_fixture()
            header['model.layers.0.mlp.experts.0.up_proj.weight'][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                audit_model(config, index, header)

    def test_dense_shared_and_excluded_experts_need_explicit_support(self) -> None:
        for mode in ("dense", "shared", "excluded"):
            config, index, header = model_fixture()
            if mode == "dense":
                config['mlp_only_layers'] = [1]
            elif mode == "shared":
                index['weight_map']['model.layers.0.mlp.shared_expert.up_proj.weight'] = 'first.safetensors'
            else:
                config['quantization_config']['modules_to_not_convert'] = ['model.layers.1.mlp.experts.3']
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                audit_model(config, index, header)

    def test_sample_header_must_cover_a_complete_expert(self) -> None:
        config, index, header = model_fixture()
        del header['model.layers.0.mlp.experts.0.gate_proj.weight']
        with self.assertRaisesRegex(ValueError, "six tensors"):
            audit_model(config, index, header)

    def test_corrupt_snapshot_is_rejected_before_audit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'config.json').write_text('{}')
            (root/'source.json').write_text(json.dumps({
                'repository': 'Qwen/Qwen3-235B-A22B-FP8', 'revision': 'abc',
                'files': [{'file': 'config.json', 'bytes': 2, 'sha256': '0'*64,
                           'url': 'https://huggingface.co/repo/resolve/abc/config.json'}],
            }))
            (root/'header_source.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'digest/size'):
                load_model_audit(root)


if __name__ == "__main__":
    unittest.main()
