# SPDX-License-Identifier: Apache-2.0
"""Certify runtime geometry; keep timing selection separate from human acceptance."""

import json
import hashlib
import re
import subprocess
from pathlib import Path
import statistics

from night_a3_contract import digest


def read_rank_receipts(root, kind, requests, ranks):
    rows = {}
    for path in root.glob(f"{kind}-*-rank-*.json"):
        row = json.loads(path.read_text())
        if row["request_id"] in requests:
            key = (row["request_id"], row["rank"])
            if key in rows:
                raise ValueError("Duplicate all-rank receipt")
            rows[key] = row
    if set(rows) != {(request, rank) for request in requests for rank in range(ranks)}:
        raise ValueError(f"Missing all-rank {kind} receipts")
    return rows


def finalize(result, root, prelaunch):
    root = Path(root)
    ranks = len(result["contract"]["devices"])
    samples = [
        json.loads(line) for line in (root / "samples.jsonl").read_text().splitlines()
    ]
    if not any(row["warmup"] for row in samples) or not any(
        not row["warmup"] for row in samples
    ):
        raise ValueError("Require a real HTTP warmup and measured full-AV request")
    media_hashes = {}
    for index, sample in enumerate(samples):
        path = root / f"sample-{index}.mp4"
        rate = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=sample_rate",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            text=True,
            timeout=120,
        ).strip()
        if rate != "32000":
            raise ValueError("Require native 32kHz audio in saved full AV")
        with path.open("rb") as stream:
            media_hashes[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    requests = {row["response"]["id"] for row in samples}
    execution = {}
    pattern = re.compile(
        r"H3 denoise execution request=(\S+) rank=(\d+) scheduler_updates=(\d+) dit_evaluations=(\d+)"
    )
    for line in (root / "server.log").read_text().splitlines():
        match = pattern.search(line)
        if match and match[1] in requests:
            key = (match[1], int(match[2]))
            if key in execution:
                raise ValueError("Duplicate execution receipt")
            execution[key] = tuple(map(int, match.group(3, 4)))
    count = int(result["resolved"]["windows"])
    chunks = int(result["resolved"]["chunks"])
    wp = int(result["resolved"]["wp"])
    rows = read_rank_receipts(root, "geometry", requests, ranks)
    geometries = [row["geometry"] for row in rows.values()]
    if not geometries or any(row != geometries[0] for row in geometries):
        raise ValueError("Warmup/measured or rank geometry disagrees")
    geometry = geometries[0]
    r5 = result["env"].get("SGLANG_H3_R5") == "1"
    topologies = read_rank_receipts(root, "topology", requests, ranks) if r5 else {}
    if r5:
        for (_, rank), topology in topologies.items():
            if (
                any(
                    len(topology[name]) != int(result["resolved"][name])
                    or rank not in topology[name]
                    for name in ("tp", "sp", "wp")
                )
                or topology["ulysses"] != int(result["resolved"]["sp"])
                or topology["ring"] != 1
            ):
                raise ValueError(
                    "Actual TP/SP/WP group membership differs from requested topology"
                )
    for request in requests:
        for rank in range(ranks):
            owner = rank // (ranks // wp)
            if r5:
                owner = topologies[request, rank]["owner"]
                if len(geometry["plans"]) != 4:
                    raise ValueError("R5 requires four prepared step plans")
                physical = sum(
                    plan["owners"].count(owner) for plan in geometry["plans"].values()
                )
            else:
                physical = chunks * sum(
                    len(range(owner, {"G": 1, "L": count, "P": 2, "R": 3}[kind], wp))
                    for kind in result["resolved"]["policy"]
                )
            if execution.get((request, rank)) != (4 * chunks, physical):
                raise ValueError(
                    "Missing/incorrect scheduler or physical ownership receipt"
                )
    if (
        result["expected_geometry"] is not None
        and geometry != result["expected_geometry"]
    ):
        raise ValueError("Actual quantized geometry differs from BF16/Q0 control")
    for path in root.glob("precision-rank-*.json"):
        value = json.loads(path.read_text())
        if value.get("night_contract") != result["contract"]:
            raise ValueError("Loader precision map runtime identity mismatch")
        value.update(night_geometry=geometry, night_geometry_sha256=digest(geometry))
        path.write_text(json.dumps(value, indent=2) + "\n")
    tile_rows = {}
    for path in root.glob("tiles-*-rank-*.json"):
        value = json.loads(path.read_text())
        if value["request_id"] in requests:
            tile_rows.setdefault(value["rank"], []).append(value["local_tiles"])
    if set(tile_rows) == set(range(ranks)):
        # One receipt per rank is the minimum across all temporal decode invocations.
        counts = [min(tile_rows[rank]) for rank in range(ranks)]
        tile = dict(
            contract=result["contract"],
            basis="all_rank_runtime_ownership",
            ranks=list(range(ranks)),
            local_tile_counts=counts,
            active_local_tile_counts=[x for x in counts if x > 0],
        )
        (root / "tile-receipt.json").write_text(json.dumps(tile, indent=2) + "\n")
    quant = result["env"].get("H3_QUANT_CASE")
    actual_nz = False
    if quant in ("Q2", "Q3"):
        import night_a3_receipts

        actual_nz = night_a3_receipts.validate(root, ranks)["actual_nz"]
    diagnostic = result["memory_probe"] or quant == "Q0"
    if result["memory_probe"]:
        memory = read_rank_receipts(root, "memory", requests, ranks)
        observed = []
        for rank in range(ranks):
            rank_rows = [row for (request, r), row in memory.items() if r == rank]
            if any(
                not row["succeeded"]
                or row.get("physical_device") != result["contract"]["devices"][rank]
                for row in rank_rows
            ):
                raise ValueError("Memory probe failed on a participating rank")
            observed.append(
                max(
                    max(
                        prelaunch[rank]["free_bytes"] - row["sampled_min_free_bytes"],
                        row["allocator_peak_reserved_bytes"],
                    )
                    for row in rank_rows
                )
            )
        receipt = dict(
            version=2,
            contract=result["contract"],
            contract_sha256=digest(result["contract"]),
            basis="observed_full_request",
            observed_required_free_bytes=observed,
            ranks=[
                dict(rank=rank, physical_device=result["contract"]["devices"][rank])
                for rank in range(ranks)
            ],
            measurement_scope="Allocator reserved peak plus 50ms device free samples; observed lower bound, not true device HBM peak; startup excluded",
            budget_review=None,
        )
        (root / "memory-admission.json").write_text(
            json.dumps(receipt, indent=2) + "\n"
        )
    measured = [row["e2e_s"] for row in samples if not row["warmup"]]
    if not measured:
        raise ValueError("No measured full-AV request")
    value = dict(
        case_id=result["case"],
        contract=result["contract"],
        geometry=geometry,
        geometry_verified=True,
        geometry_sha256=digest(geometry),
        status="passed",
        quality_status="pending",
        quality_review=None,
        media_sha256=media_hashes,
        performance_candidate=not diagnostic,
        diagnostic=diagnostic,
        actual_nz=actual_nz,
        median_e2e_s=statistics.median(measured),
        samples_s=measured,
        output=str(root),
        recovery_healthy=True,
    )
    (root / "night-result.json").write_text(json.dumps(value, indent=2) + "\n")
    return value
