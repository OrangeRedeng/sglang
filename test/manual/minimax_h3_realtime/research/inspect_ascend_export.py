# SPDX-License-Identifier: Apache-2.0
"""Inspect real Ascend export fields without inventing a CUDA-schema mapping."""

import argparse
import csv
import json
from pathlib import Path


def inspect(path):
    path = Path(path)
    if path.stat().st_size > 256 * 1024**2:
        raise ValueError("Export exceeds 256 MiB; provide one bounded export partition")
    if path.suffix.lower() == ".csv":
        with path.open(newline="") as f:
            reader = csv.DictReader(f)
            rows = []
            for _, row in zip(range(3), reader):
                rows.append(row)
            return dict(
                file=str(path), fields=reader.fieldnames, examples=rows, converted=False
            )
    data = json.loads(path.read_text())
    if isinstance(data, dict):
        result = dict(file=str(path), top_level=list(data), converted=False)
        if isinstance(data.get("traceEvents"), list):
            result["event_fields"] = sorted(
                {k for row in data["traceEvents"][:100] for k in row}
            )
            result["examples"] = data["traceEvents"][:3]
        return result
    if isinstance(data, list):
        return dict(
            file=str(path),
            event_fields=sorted({k for row in data[:100] for k in row}),
            examples=data[:3],
            converted=False,
        )
    raise ValueError("Expected a JSON object/array or CSV")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    print(json.dumps(inspect(parser.parse_args().export), indent=2))
