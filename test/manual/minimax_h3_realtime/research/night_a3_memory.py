# SPDX-License-Identifier: Apache-2.0
"""Validate measured BF16 replica budgets before WP server admission."""

import argparse
import json


def validate(receipt, source, checkpoint, devices, tp, sp, wp):
    expected = dict(
        source_sha=source,
        manifest_sha256=checkpoint,
        devices=devices,
        tp=tp,
        sp=sp,
        wp=wp,
        precision="BF16",
        basis="measured_allocations",
    )
    if any(receipt.get(key) != value for key, value in expected.items()):
        raise ValueError("WP memory receipt identity/topology/measurement mismatch")
    ranks = receipt["ranks"]
    if len(ranks) != 8 or {row["device"] for row in ranks} != set(devices):
        raise ValueError("Require budgets for all eight allocated devices")
    budgets = {}
    for row in ranks:
        values = [
            row[key]
            for key in (
                "dit_resident_bytes",
                "other_resident_bytes",
                "scratch_budget_bytes",
                "free_bytes",
            )
        ]
        if (
            any(type(x) is not int or x <= 0 for x in values)
            or sum(values[:3]) >= values[3]
        ):
            raise ValueError(
                "Insufficient measured free HBM or missing resident/scratch budget"
            )
        budgets[row["device"]] = sum(values[:3])
    return budgets


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("receipt", "source", "checkpoint", "devices", "tp", "sp", "wp"):
        parser.add_argument(name)
    parser.add_argument("--check-live", action="store_true")
    args = parser.parse_args()
    devices = list(map(int, args.devices.split(",")))
    budgets = validate(
        json.load(open(args.receipt)),
        args.source,
        args.checkpoint,
        devices,
        int(args.tp),
        int(args.sp),
        int(args.wp),
    )
    if args.check_live:
        import torch
        import torch_npu  # noqa: F401

        if torch.npu.device_count() != 8:
            raise ValueError("WP requires exactly eight visible A3 NPUs")
        for local, physical in enumerate(devices):
            if not torch.npu.get_device_name(local).startswith("Ascend910_93"):
                raise ValueError("WP only supports Ascend A3")
            free, _ = torch.npu.mem_get_info(local)
            if free <= budgets[physical]:
                raise ValueError(
                    f"WP residency/scratch budget exceeds live free HBM on {physical}"
                )
    print(json.dumps(budgets))
