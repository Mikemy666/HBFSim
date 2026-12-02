#!/usr/bin/env python3
"""Check read-only summary accounting and exact CSV metric sources."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import hbfsim  # noqa: E402
from hbfsim.results import SUMMARY_SCHEMA  # noqa: E402
from hbfsim.workspace import HbfsimError  # noqa: E402
from reports.moe.toy_moe_summary import CSV_FIELDS, records, write_summary  # noqa: E402


def summary() -> dict:
    rows = []
    for index, name in enumerate(("all-hbm", "all-hbf", "direct-read"), 1):
        rows.append({
            "name": name, "ops": 3072, "reads": 3072, "writes": 0,
            "logical_bytes": 12 * 1024 * 1024,
            "user_completion_throughput_GBps": 100.25 / index,
            "makespan_throughput_GBps": 80.5 / index,
            "time_breakdown": {
                "wall_clock_ns": {
                    "user_completion_span_ns": (12 * 1024 * 1024) / (100.25 / index),
                    "makespan_ns": (12 * 1024 * 1024) / (80.5 / index),
                },
                "latency_work": {
                    "user_count": 3072,
                    "average_ns": 500.25 * index,
                    "p95_ns": 900.75 * index,
                    "service_average_ns": 50.5 * index,
                    "service_p95_ns": 90.25 * index,
                },
            },
        })
    return {"schema": dict(SUMMARY_SCHEMA), "sanity": "PASS", "scenarios": rows}


class ToyMoeSummaryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.source = self.root / "summary.json"
        self.destination = self.root / "metrics.csv"

    def write_input(self, value: dict) -> None:
        self.source.write_text(json.dumps(value), encoding="utf-8")

    def test_records_use_native_offered_and_service_fields(self) -> None:
        self.write_input(summary())
        rows = records(hbfsim.load_summary(self.source))
        self.assertEqual([row["scenario"] for row in rows],
                         ["all-hbm", "all-hbf", "direct-read"])
        self.assertEqual(rows[0], {
            "scenario": "all-hbm", "read_count": 3072, "read_bytes": 12582912,
            "avg_latency_ns": 500.25, "p95_latency_ns": 900.75,
            "effective_bw_GBps": 100.25,
            "service_avg_latency_ns": 50.5, "service_p95_latency_ns": 90.25,
            "makespan_bw_GBps": 80.5,
        })

    def test_csv_preserves_numeric_values_and_units(self) -> None:
        self.write_input(summary())
        self.assertEqual(write_summary(self.source, self.destination), self.destination)
        with self.destination.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            rows = list(reader)
            self.assertEqual(reader.fieldnames, list(CSV_FIELDS))
        self.assertEqual(int(rows[1]["read_count"]), 3072)
        self.assertEqual(int(rows[1]["read_bytes"]), 12582912)
        self.assertEqual(float(rows[1]["avg_latency_ns"]), 1000.5)
        self.assertEqual(float(rows[1]["p95_latency_ns"]), 1801.5)
        self.assertEqual(float(rows[1]["effective_bw_GBps"]), 50.125)
        self.assertEqual(float(rows[1]["service_avg_latency_ns"]), 101.0)
        self.assertEqual(float(rows[1]["service_p95_latency_ns"]), 180.5)
        self.assertEqual(float(rows[1]["makespan_bw_GBps"]), 40.25)

    def test_missing_metric_rejects_before_creating_csv(self) -> None:
        for path in (("reads",), ("logical_bytes",),
                     ("time_breakdown", "latency_work", "p95_ns"),
                     ("time_breakdown", "latency_work", "service_average_ns"),
                     ("user_completion_throughput_GBps",)):
            with self.subTest(path=path):
                value = summary()
                row = value["scenarios"][0]
                for key in path[:-1]:
                    row = row[key]
                del row[path[-1]]
                self.write_input(value)
                with self.assertRaisesRegex(ValueError, "missing required"):
                    write_summary(self.source, self.destination)
                self.assertFalse(self.destination.exists())

    def test_mixed_write_trace_is_rejected(self) -> None:
        value = summary()
        value["scenarios"][0].update(reads=3071, writes=1)
        self.write_input(value)
        with self.assertRaisesRegex(ValueError, "read-only"):
            write_summary(self.source, self.destination)
        self.assertFalse(self.destination.exists())

    def test_user_count_must_match_read_operations(self) -> None:
        value = summary()
        value["scenarios"][0]["time_breakdown"]["latency_work"]["user_count"] = 3071
        self.write_input(value)
        with self.assertRaisesRegex(ValueError, "user_count"):
            write_summary(self.source, self.destination)

    def test_scenarios_must_have_the_same_workload(self) -> None:
        value = summary()
        value["scenarios"][1]["logical_bytes"] -= 4096
        self.write_input(value)
        with self.assertRaisesRegex(ValueError, "same workload"):
            write_summary(self.source, self.destination)

    def test_invalid_numeric_metrics_reject(self) -> None:
        for invalid in (None, "900", True, -1, float("nan"), float("inf")):
            with self.subTest(invalid=invalid):
                value = summary()
                value["scenarios"][0]["time_breakdown"]["latency_work"]["p95_ns"] = invalid
                self.write_input(value)
                with self.assertRaisesRegex(ValueError, "invalid summary field"):
                    write_summary(self.source, self.destination)

    def test_invalid_schema_is_rejected_by_native_loader(self) -> None:
        value = summary()
        value["schema"]["version"] = -1
        self.write_input(value)
        with self.assertRaises(HbfsimError):
            write_summary(self.source, self.destination)

    def test_bandwidth_must_conserve_read_bytes_and_native_wall_time(self) -> None:
        value = summary()
        value["scenarios"][0]["user_completion_throughput_GBps"] += 1.0
        self.write_input(value)
        with self.assertRaisesRegex(ValueError, "bandwidth does not conserve"):
            write_summary(self.source, self.destination)

    def test_existing_csv_is_preserved(self) -> None:
        self.write_input(summary())
        self.destination.write_text("previous result\n", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            write_summary(self.source, self.destination)
        self.assertEqual(self.destination.read_text(encoding="utf-8"), "previous result\n")

    def test_cli_writes_the_same_metrics(self) -> None:
        self.write_input(summary())
        result = subprocess.run([
            sys.executable, "-B", str(ROOT / "reports/moe/toy_moe_summary.py"),
            str(self.source), "--output", str(self.destination),
        ], cwd=self.root, text=True, capture_output=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        with self.destination.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(float(rows[0]["p95_latency_ns"]), 900.75)


if __name__ == "__main__":
    unittest.main()
