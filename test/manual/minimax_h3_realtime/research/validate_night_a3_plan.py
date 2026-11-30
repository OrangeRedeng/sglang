#!/usr/bin/env python3
"""Validate only the static proposed matrix; not model/device compatibility."""

import csv
from pathlib import Path

p = Path(__file__).with_name("night_a3_matrix.csv")
rows = list(csv.DictReader(p.open(encoding="utf-8")))
seen = set()
for r in rows:
    ident = r["id"]
    assert ident not in seen, ident
    seen.add(ident)
    c = int(r["chunks"])
    tp, sp, wp = (int(r[k]) for k in ("tp", "sp", "wp"))
    assert tp * sp * wp == (16 if r["lane"] == "R5" else 8), ident
    assert r["precision"] in ("BF16", "Q2_W8A8", "Q3_W8A8"), ident
    assert int(r["expected_updates"]) == 4 * c, ident
    if r["windows"].isdigit():
        n = int(r["windows"])
        policy = r["policy"]
        f = c * sum(
            {"P": 2, "R": 3, "L": n}[x] for x in policy.replace("+B", "")
        ) + int(policy.endswith("+B"))
        assert int(r["expected_logical_forwards"]) == f, ident
        assert wp <= n, ident
    else:
        assert r["windows"] == "best_w" and not r["expected_logical_forwards"], ident
    if r["chunk_frames"]:
        frames = list(map(int, r["chunk_frames"].split(",")))
        guide = int(r["guide_frames"])
        assert len(frames) == c and all(
            x >= 5 and x % 17 == 5 for x in frames + [guide]
        ), ident
        assert all(x > guide for x in frames), ident
        assert sum(frames) - (c - 1) * guide == 362, ident
    assert r["duration_s"] == "15", ident
    assert r["gate"], ident
print(
    f"PASS: {len(rows)} proposed cases, 8/16-device topology, static counts and frame coverage. No hardware validation."
)
