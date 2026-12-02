#!/usr/bin/env python3
"""Export comparable read-only toy MoE metrics from a native summary."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import sys
from typing import Any, Mapping

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import hbfsim  # noqa: E402
from hbfsim.results import RunResult  # noqa: E402
from hbfsim.workspace import HbfsimError  # noqa: E402


CSV_FIELDS = (
    "scenario", "read_count", "read_bytes", "avg_latency_ns", "p95_latency_ns",
    "effective_bw_GBps", "service_avg_latency_ns", "service_p95_latency_ns",
    "makespan_bw_GBps",
)


def _number(row: Mapping[str, Any], *path: str, integer: bool = False) -> int | float:
    value: Any = row
    try:
        for key in path:
            value = value[key]
    except (KeyError, TypeError) as error:
        raise ValueError(f"missing required summary field {'.'.join(path)}") from error
    expected = isinstance(value, int) if integer else isinstance(value, (int, float))
    if isinstance(value, bool) or not expected or not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid summary field {'.'.join(path)}: {value!r}")
    return value


def records(result: RunResult) -> list[dict[str, Any]]:
    """Read counts and timing fields for read-only scenarios of one workload.

    Average/P95 use offered arrival to user completion, including admission
    waiting. Effective bandwidth uses the native user-completion interval;
    the separate makespan bandwidth also includes terminal drain.
    """

    if not result.scenarios:
        raise ValueError("summary has no scenarios")
    rows = []
    workload_size = None
    names = set()
    for scenario in result.scenarios:
        raw = scenario.raw
        if not isinstance(raw.get("name"), str) or not raw["name"]:
            raise ValueError("scenario has no name")
        if scenario.name in names:
            raise ValueError(f"duplicate scenario {scenario.name}")
        names.add(scenario.name)
        reads = _number(raw, "reads", integer=True)
        writes = _number(raw, "writes", integer=True)
        ops = _number(raw, "ops", integer=True)
        user_count = _number(raw, "time_breakdown", "latency_work", "user_count", integer=True)
        if writes != 0 or reads == 0 or reads != ops or reads != user_count:
            raise ValueError(
                f"{scenario.name}: expected nonempty read-only workload with "
                "reads == ops == latency user_count and writes == 0"
            )
        # With no writes, logical_bytes is exactly the user read-byte count.
        read_bytes = _number(raw, "logical_bytes", integer=True)
        if read_bytes == 0:
            raise ValueError(f"{scenario.name}: read_bytes must be positive")
        if workload_size is not None and workload_size != (reads, read_bytes):
            raise ValueError("scenario read counts/bytes differ; expected the same workload")
        workload_size = (reads, read_bytes)
        latency = ("time_breakdown", "latency_work")
        bandwidth = _number(raw, "user_completion_throughput_GBps")
        makespan_bandwidth = _number(raw, "makespan_throughput_GBps")
        wall = ("time_breakdown", "wall_clock_ns")
        user_span = _number(raw, *wall, "user_completion_span_ns")
        makespan = _number(raw, *wall, "makespan_ns")
        if user_span <= 0 or makespan < user_span:
            raise ValueError(f"{scenario.name}: invalid user-completion/makespan intervals")
        for name, native, interval in (
            ("user-completion", bandwidth, user_span),
            ("makespan", makespan_bandwidth, makespan),
        ):
            if not math.isclose(native, read_bytes / interval, rel_tol=1e-10, abs_tol=1e-9):
                raise ValueError(f"{scenario.name}: {name} bandwidth does not conserve read bytes/time")
        rows.append({
            "scenario": scenario.name,
            "read_count": reads,
            "read_bytes": read_bytes,
            "avg_latency_ns": _number(raw, *latency, "average_ns"),
            "p95_latency_ns": _number(raw, *latency, "p95_ns"),
            "effective_bw_GBps": bandwidth,
            "service_avg_latency_ns": _number(raw, *latency, "service_average_ns"),
            "service_p95_latency_ns": _number(raw, *latency, "service_p95_ns"),
            "makespan_bw_GBps": makespan_bandwidth,
        })
    return rows


def write_summary(summary_path: str | Path, output_path: str | Path) -> Path:
    """Validate a native summary and create a new CSV without overwriting."""

    rows = records(hbfsim.load_summary(summary_path))
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        destination = write_summary(args.summary, args.output)
    except (HbfsimError, ValueError, OSError) as error:
        parser.error(str(error))
    print(destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
