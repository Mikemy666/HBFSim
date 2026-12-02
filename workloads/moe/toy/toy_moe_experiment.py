#!/usr/bin/env python3
"""Validate and replay the Toy MoE trace under three reference placements.

Generate out/moe_toy.trace first with generate_toy_moe_trace.py. Every run
archives its own trace, routing manifest, commands, resolved config and CSV.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import hbfsim  # noqa: E402
from hbfsim.runner import prepare_output_directory  # noqa: E402
from workloads.moe.toy.generate_toy_moe_trace import manifest_path, validate_file  # noqa: E402
from reports.moe.toy_moe_summary import write_summary  # noqa: E402


SCENARIOS = "all-hbm,all-hbf,direct-read"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trace", type=Path, default=Path("out/moe_toy.trace"))
    parser.add_argument("--system", default="server-hbm128-hbf512")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    manifest = validate_file(args.trace)
    out = prepare_output_directory(args.out, "experiment-3b")
    trace = out / "moe_toy.trace"
    trace.write_bytes(args.trace.read_bytes())
    manifest_path(trace).write_bytes(manifest_path(args.trace).read_bytes())
    # Validate the archived input too: the run must use the audited bytes.
    validate_file(trace)
    generator = Path(__file__).with_name("generate_toy_moe_trace.py")
    generation_command = [sys.executable, "-B", str(generator), "--output", "NEW_TRACE_PATH"]
    replay_command = [sys.executable, "-B", str(Path(__file__).resolve()),
                      "--trace", str(trace.resolve()), "--system", args.system]
    (out / "workflow.json").write_text(json.dumps({
        "invocation": {"argv": [sys.executable, *sys.argv], "working_directory": str(Path.cwd())},
        "generator_command_template": shlex.join(generation_command),
        "generator_command_note": "Replace NEW_TRACE_PATH with a new path; existing inputs are protected.",
        "reproduce_replay_command": shlex.join(replay_command),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "original_trace": str(args.trace.resolve()),
        "trace_sha256": manifest["trace_sha256"],
        "system": args.system,
        "scenarios": SCENARIOS.split(","),
        "timing": "open-loop; 1 ns per request; layer labels are not phase barriers",
    }, indent=2) + "\n", encoding="utf-8")

    result = hbfsim.run(
        system=args.system,
        trace=trace,
        scenarios=SCENARIOS,
        options={"interarrival-ns": 1, "max-outstanding-requests": 0,
                 "static-direct-hbm-bytes": 0},
        out_dir=out / "replay",
    )
    if not result.ok:
        raise RuntimeError(f"simulation sanity failed; inspect {result.summary_path}")
    if result.summary["workload"]["trace_digest"]["value"] != manifest["trace_sha256"]:
        raise ValueError("simulator consumed a different trace")
    expected = manifest["validation"]
    for scenario in result.scenarios:
        if (scenario.raw["reads"], scenario.raw["writes"], scenario.raw["logical_bytes"]) != (
            expected["read_count"], 0, expected["read_bytes"],
        ):
            raise ValueError(f"{scenario.name}: simulator traffic differs from validated input")
    csv_path = write_summary(result.summary_path, out / "comparison.csv")
    print(result.table())
    print(f"\nvalidated: {expected['read_count']} reads, {expected['read_bytes']} bytes")
    print(f"summary: {result.summary_path}\nCSV: {csv_path}")
    print("Memory-only synthetic experiment; these are not end-to-end MoE token timings.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
