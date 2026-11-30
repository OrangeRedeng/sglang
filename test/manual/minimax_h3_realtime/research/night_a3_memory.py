# SPDX-License-Identifier: Apache-2.0
"""Require measured all-rank memory evidence and explicit budget review."""

import argparse
import json
import os
from pathlib import Path

from night_a3_contract import digest


def validate(receipt, source, checkpoint, devices, tp, sp, wp):
    recipe = receipt["contract"]
    if (
        recipe["source_sha"] != source
        or recipe["manifest_sha256"] != checkpoint
        or recipe["devices"] != devices
        or (recipe["tp"], recipe["sp"], recipe["wp"]) != (tp, sp, wp)
        or recipe["precision"] != "BF16"
        or receipt.get("basis") != "observed_full_request"
        or receipt.get("contract_sha256") != digest(recipe)
        or {row["rank"] for row in receipt["ranks"]} != set(range(len(devices)))
        or len(receipt["ranks"]) != len(devices)
    ):
        raise ValueError(
            "Memory receipt source/topology/precision/measurement mismatch"
        )
    review = receipt.get("budget_review") or {}
    observed = receipt["observed_required_free_bytes"]
    budgets = review.get("required_free_bytes", [])
    if (
        not review.get("reviewer")
        or len(budgets) != len(devices)
        or len(observed) != len(devices)
        or any(type(x) is not int or x <= 0 for x in observed + budgets)
        or any(a > b for a, b in zip(observed, budgets))
    ):
        raise ValueError(
            "Measured lower bounds need explicit reviewed budgets; never infer safe budgets"
        )
    return dict(zip(devices, budgets))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("receipt", "source", "checkpoint", "devices", "tp", "sp", "wp"):
        parser.add_argument(name)
    parser.add_argument("--check-live", action="store_true")
    args = parser.parse_args()
    receipt = json.loads(Path(args.receipt).read_text())
    devices = list(map(int, args.devices.split(",")))
    budgets = validate(
        receipt,
        args.source,
        args.checkpoint,
        devices,
        int(args.tp),
        int(args.sp),
        int(args.wp),
    )
    if receipt["contract"] != json.loads(os.environ["SGLANG_H3_NIGHT_CONTRACT"]):
        raise ValueError("Memory receipt runtime contract mismatch")
    if args.check_live:
        from night_a3_run import device_state

        states = device_state(os.environ.copy())
        if any(
            row["free_bytes"] <= budgets[device] for row, device in zip(states, devices)
        ):
            raise ValueError("Live free HBM is below reviewed admission")
    print(json.dumps(budgets))