# SPDX-License-Identifier: Apache-2.0
"""Reject missing, incomplete or fallback-only P02 graph evidence."""

import argparse
import json
from pathlib import Path


def validate(receipt, require_graph=False):
    if receipt.get("schema") != "h3.vae_execution.v1" or not receipt.get("request_id"):
        raise ValueError("Missing P02 execution receipt identity")
    if not receipt.get("coverage_complete"):
        raise ValueError("Incomplete tile/window receipt coverage")
    if receipt.get("decode_error"):
        raise ValueError("Decoder execution failed; inspect retained error evidence")
    counters = receipt["graph_counters"]
    if any(
        counters.get(name, 0)
        for name in ("parity_failures", "capture_failures", "replay_failures")
    ):
        raise ValueError("Graph correctness/capture/replay failure retained in receipt")
    active = bool(receipt["groups"])
    if (
        require_graph
        and active
        and (
            not receipt.get("graph_api_available")
            or counters.get("replays", 0) < 1
            or receipt.get("eager_group_calls", 0)
        )
    ):
        raise ValueError(
            "Active rank has no complete graph result; eager fallback is not graph evidence"
        )
    return dict(
        rank=receipt["rank"],
        active=active,
        counters=counters,
        diagnostic=receipt["graph_diagnostic"],
    )


def compare_raw(eager, candidate):
    if (
        eager.get("schema") != "h3.vae_raw.v1"
        or candidate.get("schema") != "h3.vae_raw.v1"
    ):
        raise ValueError("Missing raw pre-encoding AV receipts")
    for name in ("video", "pcm"):
        for key in ("shape", "dtype", "sha256", "chunk_axis", "ordering"):
            if eager[name][key] != candidate[name][key]:
                raise ValueError(f"Raw {name} exactness failed: {key}")
    if eager["sample_rate"] != candidate["sample_rate"]:
        raise ValueError("PCM sample-rate mismatch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("execution", type=Path)
    parser.add_argument("--require-graph", action="store_true")
    parser.add_argument("--raw-eager", type=Path)
    parser.add_argument("--raw-candidate", type=Path)
    args = parser.parse_args()
    rows = (
        sorted(args.execution.glob("*.json"))
        if args.execution.is_dir()
        else [args.execution]
    )
    if not rows:
        parser.error("Missing execution receipts")
    reports = [
        validate(json.loads(path.read_text()), args.require_graph) for path in rows
    ]
    if args.require_graph and not any(row["active"] for row in reports):
        parser.error("No active graph rank")
    if bool(args.raw_eager) != bool(args.raw_candidate):
        parser.error("Both raw AV receipts are required")
    if args.raw_eager:
        compare_raw(
            json.loads(args.raw_eager.read_text()),
            json.loads(args.raw_candidate.read_text()),
        )
    print(json.dumps(reports, indent=2))
