#!/usr/bin/env python3
"""Exact and adversarial checks for the Experiment 3B routing/address contract."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from workloads.moe.toy.generate_toy_moe_trace import (  # noqa: E402
    ToyMoeConfig, expert_base, generate_trace, manifest_path, validate_file,
    validate_trace, write_trace,
)


class ToyMoeTraceTests(unittest.TestCase):
    def test_default_census_regions_and_cross_token_reuse(self) -> None:
        config = ToyMoeConfig()
        text = generate_trace(config)
        self.assertEqual(validate_trace(text), {
            "read_count": 3072, "read_bytes": 12 * (1 << 20),
            "unique_pages": 2048, "unique_bytes": 8 * (1 << 20),
            "layer_executions": 6,
        })
        regions = [(expert_base(config, layer, expert),
                    expert_base(config, layer, expert) + config.expert_bytes)
                   for layer in range(2) for expert in range(4)]
        self.assertTrue(all(left[1] <= right[0] for left, right in zip(regions, regions[1:])))
        records = [line.split() for line in text.splitlines() if not line.startswith("#")]
        # Layer 0/expert 0 is first in token 0 and token 2: identical 256 pages.
        self.assertEqual([row[0] for row in records[:256]],
                         [row[0] for row in records[2048:2304]])
        # Token 0, layer 0 activates experts 0 and 2, leaving expert 1 untouched.
        self.assertEqual({(int(row[0], 0) - config.base) // config.expert_bytes
                          for row in records[:512]}, {0, 2})
        self.assertEqual([records[i * 512][4] for i in range(6)],
                         [f"layer={i}" for i in range(6)])
        # Independent of config.routes: preserve the complete requested schedule.
        region_ids = [(int(records[i * 256][0], 0) - 0x10000000) // (1 << 20)
                      for i in range(12)]
        self.assertEqual([region % 4 for region in region_ids],
                         [0, 2, 1, 3, 1, 2, 0, 3, 0, 3, 1, 2])
        self.assertEqual([region // 4 for region in region_ids],
                         [0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1])
        self.assertTrue(all(int(row[0], 0) % 4096 == 0 for row in records))

    def test_validator_rejects_corrupt_traffic(self) -> None:
        original = generate_trace().splitlines()
        changes = {
            "missing_page": lambda lines: lines.pop(),
            "extra_page": lambda lines: lines.append(lines[-1]),
            "write": lambda lines: lines.__setitem__(1, lines[1].replace(" R ", " W ")),
            "wrong_size": lambda lines: lines.__setitem__(1, lines[1].replace("4096", "8192")),
            "wrong_kind": lambda lines: lines.__setitem__(1, lines[1].replace("model_weights", "scratch")),
            "wrong_execution": lambda lines: lines.__setitem__(1, lines[1].replace("layer=0", "layer=1")),
            "unaligned": lambda lines: lines.__setitem__(1, lines[1].replace("0x10000000", "0x10000001")),
            "inactive_expert": lambda lines: lines.__setitem__(1, lines[1].replace("0x10000000", "0x10100000")),
            "page_order": lambda lines: lines.__setitem__(slice(1, 3), lines[1:3][::-1]),
            "remapped_reuse": lambda lines: lines.__setitem__(2049, lines[2049].replace("0x10000000", "0x10100000")),
        }
        for name, mutate in changes.items():
            with self.subTest(name=name):
                lines = original.copy()
                mutate(lines)
                with self.assertRaises(ValueError):
                    validate_trace("\n".join(lines))

    def test_invalid_routes_and_geometry_are_rejected(self) -> None:
        for config in (
            replace(ToyMoeConfig(), tokens=2),
            replace(ToyMoeConfig(), layers=3),
            replace(ToyMoeConfig(), base=1),
            replace(ToyMoeConfig(), base=1 << 64),
            replace(ToyMoeConfig(), expert_bytes=4097),
            replace(ToyMoeConfig(), request_bytes=8192),
            replace(ToyMoeConfig(), routes=(((0, 0), (1, 3)),) * 3),
            replace(ToyMoeConfig(), routes=(((0, 4), (1, 3)),) * 3),
            replace(ToyMoeConfig(), routes=(((0, -1), (1, 3)),) * 3),
            replace(ToyMoeConfig(), routes=(((0,), (1, 3)),) * 3),
        ):
            with self.subTest(config=config), self.assertRaises(ValueError):
                generate_trace(config)

    def test_manifest_determinism_and_no_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "moe.trace"
            manifest = write_trace(trace)
            self.assertEqual(validate_file(trace), manifest)
            self.assertEqual(manifest["trace_sha256"], hashlib.sha256(trace.read_bytes()).hexdigest())
            other = Path(directory) / "other.trace"
            self.assertEqual(write_trace(other), manifest)
            self.assertEqual(trace.read_bytes(), other.read_bytes())
            with self.assertRaises(FileExistsError):
                write_trace(trace)
            self.assertEqual(validate_file(trace), manifest)
            # Existing sidecar alone must also be protected.
            blocked = Path(directory) / "blocked.trace"
            manifest_path(blocked).write_text("preserve me", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                write_trace(blocked)
            self.assertFalse(blocked.exists())
            self.assertEqual(manifest_path(blocked).read_text(), "preserve me")
            trace.write_text(trace.read_text().replace("0x10000000", "0x10100000", 1))
            with self.assertRaisesRegex(ValueError, "digest"):
                validate_file(trace)

    def test_cli_and_optimized_validation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "toy.trace"
            command = [sys.executable, "-B", str(ROOT / "workloads/moe/toy/generate_toy_moe_trace.py"),
                       "--output", str(trace)]
            subprocess.run(command, check=True, capture_output=True, text=True)
            subprocess.run(command + ["--validate-only"], check=True, capture_output=True, text=True)
            repeated = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(repeated.returncode, 0)
            # No assert statements are used in the validator: -O keeps checks.
            trace.write_text(trace.read_text().replace(" R ", " W ", 1))
            failed = subprocess.run([sys.executable, "-O", "-B", command[2],
                                     "--output", str(trace), "--validate-only"],
                                    capture_output=True, text=True)
            self.assertNotEqual(failed.returncode, 0)


if __name__ == "__main__":
    unittest.main()
