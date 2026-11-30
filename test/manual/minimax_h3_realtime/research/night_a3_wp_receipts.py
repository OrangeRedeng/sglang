# SPDX-License-Identifier: Apache-2.0
"""Verify unique logical windows and every participating rank's WP ownership."""

import argparse
import json
from pathlib import Path
import re


def validate(root):
    root = Path(root)
    comparison = json.loads((root / "comparison.json").read_text())
    wp = comparison["window_parallel_groups"]
    count = comparison["window_count"]
    policy = comparison["window_policy"]
    samples = [
        json.loads(line) for line in (root / "samples.jsonl").read_text().splitlines()
    ]
    requests = {row["response"]["id"] for row in samples}
    ranks = len(comparison["visible_devices"])
    if comparison.get("r5"):
        expected = set()
        owners = {}
        for path in root.glob("geometry-*-rank-*.json"):
            receipt = json.loads(path.read_text())
            request, rank = receipt["request_id"], receipt["rank"]
            if request not in requests:
                continue
            topology = next(
                json.loads(p.read_text())
                for p in root.glob(f"topology-*-rank-{rank}.json")
                if json.loads(p.read_text())["request_id"] == request
            )
            for step, plan in receipt["geometry"]["plans"].items():
                for window, owner in enumerate(plan["owners"]):
                    owners[request, int(step), window] = owner
                    if topology["owner"] == owner:
                        expected.add((request, rank, int(step), window))
    else:
        expected = {
            (request, rank, step, window)
            for request in requests
            for step, kind in enumerate(policy)
            for window in range({"G": 1, "L": count, "P": 2, "R": 3}[kind])
            for rank in range(ranks)
            if rank // (ranks // wp) == window % wp
        }
        owners = {
            (request, step, window): window % wp
            for request, _, step, window in expected
        }
    seen = set()
    pattern = re.compile(
        r"H3 WP execution request=(\S+) rank=(\d+) group=(\d+) step=(\d+) window=(\d+) execution_id=(\S+)"
    )
    for line in (root / "server.log").read_text().splitlines():
        match = pattern.search(line)
        if match and match[1] in requests:
            request, rank, group, step, window, ident = match.groups()
            rank, group, step, window = map(int, (rank, group, step, window))
            key = request, rank, step, window
            if (
                key in seen
                or key not in expected
                or group != owners.get((request, step, window))
                or ident != f"{request}:{step}:{window}"
            ):
                raise ValueError("Invalid/duplicate WP rank ownership receipt")
            seen.add(key)
    if seen != expected:
        raise ValueError(
            "Missing HTTP warmup or measured all-rank WP ownership receipts"
        )
    return dict(
        wp=wp,
        rank_receipts=len(seen),
        logical_windows=len({(r, s, w) for r, _, s, w in seen}),
        actual_device_peak_hbm="pending device measurement",
        group_latency="pending separate diagnostic",
        group_idle="pending separate diagnostic",
        hccl_volume="pending actual HCCL diagnostic",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    print(json.dumps(validate(parser.parse_args().output), indent=2))
