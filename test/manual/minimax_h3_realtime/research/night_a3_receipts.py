# SPDX-License-Identifier: Apache-2.0
"""Fail closed on missing eight-rank selected W8A8 NZ consumer receipts."""

import argparse
import ast
import json
from pathlib import Path
import re


def validate(root, ranks=8):
    root = Path(root)
    selection = json.loads((root / "quantization-selection.json").read_text())
    if selection["method"] == "bf16":
        return
    selected = set(selection["selected"])
    if selection["method"] != "w8a8_int" or not selected:
        raise ValueError("Require explicit protected W8A8 selection")
    samples = [
        json.loads(line) for line in (root / "samples.jsonl").read_text().splitlines()
    ]
    requests = {row["response"]["id"] for row in samples}
    seen = set()
    pattern = re.compile(
        r"H3 W8A8 consumer request=(\S+) rank=(\d+) operator=npu_quant_matmul receipts=(\{.*\})"
    )
    for line in (root / "server.log").read_text().splitlines():
        match = pattern.search(line)
        if match and match[1] in requests:
            key = (match[1], int(match[2]))
            rows = ast.literal_eval(match[3])
            if (
                key in seen
                or set(rows) != selected
                or any(
                    row["weight_format"] != 29 or row["dispatches"] <= 0
                    for row in rows.values()
                )
            ):
                raise ValueError(f"Invalid/duplicate W8A8 NZ dispatch receipt: {key}")
            seen.add(key)
    if seen != {(request, rank) for request in requests for rank in range(ranks)}:
        raise ValueError("Missing all-rank warmup or measured W8A8 consumer receipts")
    for rank in range(ranks):
        receipt = json.loads((root / f"precision-rank-{rank}.json").read_text())
        if receipt["rank"] != rank or receipt["method"] != "w8a8_int":
            raise ValueError("Incorrect rank precision map")
        for name, row in receipt["layers"].items():
            if name in selected:
                if (
                    row["precision"] != "w8a8_int"
                    or row["weight_format"] != "FRACTAL_NZ"
                ):
                    raise ValueError(f"Selected layer not W8A8 NZ: {rank}/{name}")
            elif row["precision"] not in ("bfloat16", "float32"):
                raise ValueError(f"Unselected layer changed precision: {rank}/{name}")
    return dict(
        requests=sorted(requests), ranks=ranks, selected=sorted(selected), actual_nz=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--ranks", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(validate(args.output, args.ranks), indent=2))