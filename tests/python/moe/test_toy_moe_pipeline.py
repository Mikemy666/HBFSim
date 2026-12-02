#!/usr/bin/env python3
"""Exercise the generator, native text parser, three placements and CSV export."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
BUILD = ROOT / "build"


class ToyMoePipelineTests(unittest.TestCase):
    def test_all_scenarios_consume_the_same_validated_trace(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            trace = out / "input.trace"
            env = dict(os.environ, HBFSIM_BUILD_DIR=str(BUILD))
            for script, arguments in (
                ("generate_toy_moe_trace.py", ["--output", str(trace)]),
                ("toy_moe_experiment.py", ["--trace", str(trace), "--out", str(out / "experiment")]),
            ):
                executed = subprocess.run(
                    [sys.executable, "-B", str(ROOT / "workloads/moe/toy" / script), *arguments],
                    cwd=ROOT, env=env, capture_output=True, text=True,
                )
                self.assertEqual(executed.returncode, 0, executed.stdout + executed.stderr)
            experiment = out / "experiment"
            summary = json.loads((experiment / "replay/summary.json").read_text())
            self.assertEqual(summary["sanity"], "PASS")
            self.assertEqual(summary["workload"]["trace_digest"]["value"],
                             hashlib.sha256(trace.read_bytes()).hexdigest())
            self.assertEqual([row["name"] for row in summary["scenarios"]],
                             ["all-hbm", "all-hbf", "direct-read"])
            for row in summary["scenarios"]:
                self.assertEqual((row["reads"], row["writes"], row["logical_bytes"]),
                                 (3072, 0, 12 * (1 << 20)))
            self.assertEqual(summary["scenarios"][2]["hbf_user_accesses"], 3072)
            self.assertEqual(summary["scenarios"][2]["hbm_user_accesses"], 0)
            with (experiment / "comparison.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 3)
            self.assertTrue(all(int(row["read_bytes"]) == 12 * (1 << 20) for row in rows))
            # A repeated run must fail without changing archived evidence.
            summary_before = (experiment / "replay/summary.json").read_bytes()
            repeated = subprocess.run(
                [sys.executable, "-B", str(ROOT / "workloads/moe/toy/toy_moe_experiment.py"),
                 "--trace", str(trace), "--out", str(experiment)],
                cwd=ROOT, env=env, capture_output=True, text=True,
            )
            self.assertNotEqual(repeated.returncode, 0)
            self.assertEqual((experiment / "replay/summary.json").read_bytes(), summary_before)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", type=Path, default=BUILD)
    options, remaining = parser.parse_known_args()
    BUILD = options.build_dir.resolve()
    unittest.main(argv=[sys.argv[0], *remaining])
