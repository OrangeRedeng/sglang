# SPDX-License-Identifier: Apache-2.0
"""Consolidate immutable receipts and make review media without running a model."""

import json
from pathlib import Path
import re
import shutil
import subprocess

from night_a3_contract import latest_records, quality_accepted


def read_rows(path):
    return (
        [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if path.exists()
        else []
    )


def previews(root, geometry):
    if not shutil.which("ffmpeg"):
        return dict(blocker="ffmpeg unavailable")
    media = root / "sample-1.mp4"
    if not media.exists():
        return dict(blocker="No measured full-AV media")
    target = root / "review"
    target.mkdir(exist_ok=True)
    errors = []
    sheet = target / "contact.jpg"
    commands = []
    if not sheet.exists():
        commands.append(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(media),
                "-vf",
                "fps=12/15.083333,scale=320:-2,tile=4x3",
                "-frames:v",
                "1",
                str(sheet),
            ]
        )
    seams = set()
    frames = geometry.get("native_shape", [107])[0]
    for plan in geometry.get("plans", {}).values():
        ranges = plan["blend_ranges"]
        seams.update(
            round((left[1] + right[0]) / 2 / frames * (362 / 24), 3)
            for left, right in zip(ranges, ranges[1:])
        )
    seams.update(
        round(left["frames"][1] / 24, 3)
        for left, right in zip(
            geometry.get("chunks", []), geometry.get("chunks", [])[1:]
        )
    )
    for i, center in enumerate(sorted(seams)):
        path = target / f"seam-{i:02d}.mp4"
        if not path.exists():
            commands.append(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-ss",
                    str(max(0, center - 0.4)),
                    "-i",
                    str(media),
                    "-t",
                    ".8",
                    "-c:v",
                    "libx264",
                    "-c:a",
                    "aac",
                    str(path),
                ]
            )
    for cmd in commands:
        try:
            subprocess.run(cmd, check=True, capture_output=True, timeout=120)
        except (OSError, subprocess.SubprocessError) as error:
            errors.append(str(error))
            Path(cmd[-1]).unlink(missing_ok=True)
    return dict(
        contact_sheet=str(sheet) if sheet.exists() else None,
        seam_times_s=sorted(seams),
        errors=errors,
    )


def extract(root, geometry):
    samples = read_rows(root / "samples.jsonl")
    result = dict(samples=samples, memory=[], communication=[], performance_stages=[])
    for name in ("execution_counts.json", "window_parallel.json"):
        path = root / name
        if path.exists():
            result[name.removesuffix(".json")] = json.loads(path.read_text())
    for kind in ("memory", "communication-s"):
        for path in sorted(root.glob(kind + "*.json")):
            result["memory" if kind == "memory" else "communication"].append(
                json.loads(path.read_text())
            )
    result["stage_metrics"] = read_rows(root / "stage-metrics" / "performance.log")
    result["dit_vae_timings"] = [
        dict(
            request_id=row.get("request_id"),
            stages=[
                stage
                for stage in row.get("stages", [])
                if any(
                    name in stage.get("name", "").lower()
                    for name in ("denois", "vae", "decod")
                )
            ],
        )
        for row in result["stage_metrics"]
    ]
    log = root / "server.log"
    if log.exists():
        # Retain request-scoped stage records; absent stage timing is explicitly unmeasured.
        result["performance_stages"] = [
            line
            for line in log.read_text(errors="replace").splitlines()
            if re.search(
                r"(stage.*(ms|seconds|duration)|DiT.*(ms|seconds)|VAE.*(ms|seconds))",
                line,
                re.I,
            )
        ]
    result["stage_timing_status"] = (
        "raw records available"
        if result["performance_stages"] or result["stage_metrics"]
        else "not emitted; no timing inferred from E2E"
    )
    result["review_media"] = previews(root, geometry)
    return result


def generate(state_path, context=None):
    from r5_campaign import atomic

    state_path = Path(state_path)
    state = json.loads(state_path.read_text())
    reviews = {}
    if context:
        for name in [*context.get("reuse_ledgers", []), context["ledger"]]:
            for row in latest_records(read_rows(Path(name))):
                reviews[row.get("output")] = row
    rows = []
    for name, entry in state["cases"].items():
        row = dict(id=name, **entry)
        if entry.get("memory_admission") and Path(entry["memory_admission"]).exists():
            row["observed_memory_admission"] = json.loads(
                Path(entry["memory_admission"]).read_text()
            )
        if entry.get("output"):
            root = Path(entry["output"])
            path = root / "night-result.json"
            if path.exists():
                result = reviews.get(str(root), json.loads(path.read_text()))
                row["result"] = result
                row["human_quality_accepted"] = quality_accepted(result)
                row["quality_dimensions"] = [
                    "local seams and AV synchronization",
                    "global identity, scene and motion consistency",
                ]
                row["receipts"] = extract(root, result.get("geometry", {}))
        rows.append(row)
    final = dict(
        complete=state.get("complete", False),
        topology_winners=state.get("topology_winners", {}),
        cases=rows,
        acceptance="Performance candidates remain pending unless an exact-contract human media review accepts them. W8 LLLL is prohibited.",
    )
    atomic(state_path.parent / "FINAL_REPORT.json", final)
    lines = [
        "# R5 campaign report",
        "",
        "| Case | Stage | Status | Median E2E | Human quality |",
        "|---|---:|---|---:|---|",
    ]
    for row in rows:
        result = row.get("result", {})
        lines.append(
            f"| {row['id']} | {row['stage']} | {row['status']} | {result.get('median_e2e_s', 'unmeasured')} | {'accepted' if row.get('human_quality_accepted') else result.get('quality_status', 'unreviewed')} |"
        )
        if row.get("blocker"):
            lines.append(f"\n{row['id']}: {row['blocker']}\n")
    lines += [
        "",
        "Raw samples, execution counters, geometry, observed memory, communication enqueue/control measurements and preview paths are in FINAL_REPORT.json.",
        "Allocator/sample memory observations are lower bounds. Host communication timings do not establish device bandwidth or isolated idle time.",
    ]
    (state_path.parent / "FINAL_REPORT.md").write_text("\n".join(lines) + "\n")
    return final
