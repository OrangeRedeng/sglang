#!/usr/bin/env python3
"""Compile the A3 case matrix and validate offline campaign artifacts."""

import argparse
import csv
import fcntl
import json
import subprocess
import sys
from fractions import Fraction
from hashlib import sha256
from math import isfinite, prod
from pathlib import Path
from statistics import mean, median
from tempfile import NamedTemporaryFile, TemporaryDirectory
from threading import Event
from time import perf_counter

MATRIX = Path(__file__).with_name("EXPERIMENT_MATRIX.csv")
VIDEO_GRID = [107, 24, 42]
AUDIO_T = 603
FRAMES = 362
MARKERS = {
    "sparse": "H3_ASCEND_SPARSE_RECEIPT ",
    "chunk": "H3_CONTINUATION_RECEIPT ",
    "window": "H3_WINDOW_RECEIPT ",
}
OPTIONAL = {"S3", "S4", "C3-A0-o39", "C3-A1-o39", "C2-A0-o22", "C4-A0-o22", "C5-A0-o22"}
SOURCES = {
    "quality": "58859cd81a40909faa7fdf85aa1ac00dbbb32d3b",
    "sparse": "58859cd81a40909faa7fdf85aa1ac00dbbb32d3b",
    "chunk": "4ce684af12cfa2d99db222c67b9588f0f86ed180",
    "window": "dbbb35fc895a1a3d93a0efd24f600e5a0c3d625a",
}
DIAGNOSTICS = {
    "sparse": "SPARSE_RECEIPTS",
    "chunk": "SGLANG_H3_CONTINUATION_RECEIPTS",
    "window": "WINDOW_RECEIPTS",
}
PHASES = (
    ("preflight", 40, (), "source, checkpoint, LightVAE12 and software verified"),
    ("quality", 70, ("quality",), "trusted eager baseline and numerical parity"),
    (
        "sparse",
        60,
        ("sparse",),
        "operator inventory, wrapper receipts and native device trace",
    ),
    ("chunking", 150, ("chunk",), "quality screening before optional cases"),
    ("windowing", 160, ("window",), "quality screening before optional cases"),
    ("finalists", 80, ("final",), "three seeds and at least two prompts"),
    ("review", 40, (), "complete comparable evidence and blind AV review"),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_plan():
    cases = {}
    with MATRIX.open(newline="") as stream:
        for row in csv.DictReader(stream):
            case_id, track = row["ID"], row["track"]
            require(case_id not in cases, f"duplicate case {case_id}")
            values = dict(
                item.strip().split("=", 1)
                for item in row["required_flags_or_values"].split(";")
                if "=" in item
            )
            case = dict(
                id=case_id,
                track=track,
                configuration=row["configuration"],
                notes=row["notes"],
                repeats=int(row["screening_repeats"]),
            )
            if track == "final":
                case.update(
                    state="select-finalist", seeds=[1101, 1102, 1103], minimum_prompts=2
                )
            elif case_id == "W7":
                case.update(state="deferred-implementation")
            else:
                case.update(
                    lane=track,
                    state="conditional" if case_id in OPTIONAL else "planned",
                    source_base=SOURCES[track],
                    devices=8 if track == "sparse" else 16,
                    tp=2,
                    ulysses=4 if track == "sparse" else 8,
                    ring=1,
                    seed=1101,
                    quality=values.get("quality", "lossless"),
                )
                if case_id == "Q0":
                    case.update(
                        state="historical-control",
                        source_base="3400b40b343e390db91cf565868d7953ca34cf7d",
                        quality="exact",
                    )
                if track == "sparse":
                    case["backend_options"] = dict(
                        sparse_type=values["sparse_type"],
                        precision=values["precision"],
                        sparsity=float(values["sparsity"]),
                        block_size=int(values.get("block_size", 128)),
                        skip_first_steps=int(values["skip_first_steps"]),
                        skip_last_steps=int(values["skip_last_steps"]),
                    )
                    case["env"] = dict(
                        SPARSE_CONFIG=json.dumps(
                            case["backend_options"], separators=(",", ":")
                        )
                    )
                    case["sparse_steps"] = list(
                        range(
                            case["backend_options"]["skip_first_steps"],
                            4 - case["backend_options"]["skip_last_steps"],
                        )
                    )
                if track == "chunk":
                    count = int(case_id.split("-")[0][1:])
                    case["env"] = dict(
                        COUNT=count,
                        MEMORY_VARIANT=values["memory"],
                        OVERLAP=int(values["overlap_frames"]),
                    )
                    case["expected_updates"] = case["expected_forwards"] = 4 * count
                    case["window_frames"] = int(values["window_frames"])
                if track == "window":
                    case["env"] = dict(
                        COUNT=int(values["window_count"]),
                        POLICY=values["policy"],
                        SEAM=values["seam"],
                        FUSION=values.get("fusion", "linear"),
                    )
                    case["expected_updates"] = 4
                    case["expected_forwards"] = sum(
                        1 if mode == "G" else case["env"]["COUNT"]
                        for mode in values["policy"]
                    )
                if track in DIAGNOSTICS:
                    case["diagnostic_env"] = {DIAGNOSTICS[track]: "1"}
            cases[case_id] = case
    return cases


def read_receipts(path, marker, request_id):
    records = []
    with path.open() as stream:
        for line in stream:
            if marker in line:
                record = json.loads(line.split(marker, 1)[1])
                if record["request_id"] == request_id:
                    records.append(record)
    return records


def check_sparse(case, records):
    keys = [(row["rank"], row["step"]) for row in records]
    world_keys = {(rank, step) for rank in range(case["devices"]) for step in range(4)}
    require(
        len(keys) == len(set(keys)) and set(keys) == world_keys,
        "expected one receipt per rank and step",
    )
    layouts = []
    for row in records:
        label = f"rank {row['rank']} step {row['step']}"
        require(
            row["status"] == "returned" and row["num_steps"] == 4,
            f"{label}: failed or incomplete forward",
        )
        require(
            all(
                row.get(key) == value for key, value in case["backend_options"].items()
            ),
            f"{label}: backend options mismatch",
        )
        dense = row["calls"]["dense_executor"]
        sparse = row["calls"]["mindiesd.sparse_attention"]
        expected_sparse = row["step"] in case["sparse_steps"]
        require(
            type(dense) is int
            and type(sparse) is int
            and (
                (dense == 0 and sparse > 0)
                if expected_sparse
                else (sparse == 0 and dense > 0)
            ),
            f"{label}: missing dispatch or unexpected dense/sparse call",
        )
        layout = row["layout"]
        span = layout["video_span"]
        require(
            span["latent_shape"] == VIDEO_GRID
            and layout["audio_rows"] == 2 * AUDIO_T
            and layout["text_rows"] > 0
            and span["start"] == layout["audio_rows"] + layout["text_rows"]
            and layout["live_rows"] == span["start"] + prod(VIDEO_GRID)
            and 0 <= layout["padded_rows"] - layout["live_rows"] < 64
            and layout["padded_rows"] % 64 == 0,
            f"{label}: packed AV span mismatch",
        )
        layouts.append(layout)
    require(
        all(layout == layouts[0] for layout in layouts),
        "packed layout differs between ranks or steps",
    )
    for step in range(4):
        calls = [row["calls"] for row in records if row["step"] == step]
        require(
            all(value == calls[0] for value in calls),
            f"step {step}: rank dispatch counts differ",
        )


def check_chunk(case, row):
    chunks = row["chunks"]
    require(len(chunks) == case["env"]["COUNT"], "chunk count mismatch")
    overlap = case["env"]["OVERLAP"]
    stride = case["window_frames"] - overlap
    history = []
    for index, chunk in enumerate(chunks):
        start = index * stride
        stop = min(start + case["window_frames"], FRAMES)
        frontier = (stop - 5) // 17 * 5 + 2
        audio_range = [round(Fraction(bound * 5, 3)) for bound in (start, stop)]
        guide_v = (overlap - 5) // 17 * 5 + 2 if index else 0
        guide_a = history[-1]["committed_audio_t"] - audio_range[0] if index else 0
        require(
            chunk["chunk"] == index
            and chunk["frames"] == [start, stop]
            and chunk["audio_grid"] == audio_range
            and (chunk["committed_video_t"], chunk["committed_audio_t"])
            == (frontier, audio_range[-1])
            and (chunk["guide_video_t"], chunk["guide_audio_t"]) == (guide_v, guide_a),
            f"chunk {index}: AV grid mismatch",
        )
        require(
            chunk["scheduler_updates"] == chunk["dit_evaluations"] == 4
            and chunk["memory_variant"] == case["env"]["MEMORY_VARIANT"],
            f"chunk {index}: update count or memory mismatch",
        )
        refs = chunk["persistent_references"]
        memory = int(case["env"]["MEMORY_VARIANT"][1]) if index else 0
        roles = [ref["role"] for ref in refs]
        require(
            roles[: min(memory, 2)] == ["G0", "G1"][: min(memory, 2)]
            and roles[min(memory, 2) :]
            in ([[], ["bridge"]] if memory == 3 and index >= 2 else [[]]),
            f"chunk {index}: invalid anchor roles",
        )
        require(
            chunk["persistent_reference_tokens"] == len(refs) * prod(VIDEO_GRID[1:]),
            f"chunk {index}: anchor token count mismatch",
        )
        for ref in refs:
            source = index - 2 if ref["role"] == "bridge" else 0
            require(
                ref["source_chunk"] == source
                and 0
                <= ref["latent_index"]
                < history[-1]["committed_video_t"] - guide_v
                and isfinite(ref["absolute_temporal_position"])
                and 0 <= ref["absolute_temporal_position"] < chunk["media_origin"],
                f"chunk {index}: anchor is outside committed history",
            )
        history.append(chunk)
    require(chunks[-1]["frames"][-1] == FRAMES, "incomplete output coverage")
    return chunks


def expected_video_seams(params):
    frames, count = VIDEO_GRID[0], params["COUNT"]
    overlap = max(1, round(frames * 0.08 / (1 if count == 2 else count)))
    starts = [
        min(
            max(round(i * frames / count) - overlap // 2, 1 + (i - 1) * overlap),
            frames - 1 - (count - i) * overlap,
        )
        for i in range(1, count)
    ]
    if count == 2:
        starts = [(frames - overlap) // 2]
    radius = {
        "fixed": 0,
        "half-overlap": max(1, overlap // 2),
        "half-window": (frames + (count - 1) * overlap) // (2 * count),
        "shifted": min(
            max(1, frames // 20), starts[0] - 1, frames - starts[-1] - overlap - 1
        ),
    }[params["SEAM"]]
    return [
        (
            offset,
            [
                list(pair)
                for pair in zip(
                    [0, *(start + offset for start in starts)],
                    [*(start + offset + overlap for start in starts), frames],
                    strict=True,
                )
            ],
        )
        for offset in (0, radius, -radius, 0)
    ]


def check_window(case, row):
    steps = row["steps"]
    params = case["env"]
    require(len(steps) == 4, "expected four window steps")
    geometry = []
    expected = expected_video_seams(params)
    for index, (step, mode) in enumerate(zip(steps, params["POLICY"], strict=True)):
        local = mode == "L"
        require(
            step["step"] == index
            and step["mode"] == mode
            and step["dit_evaluations"] == (params["COUNT"] if local else 1),
            f"step {index}: G/L count mismatch",
        )
        if not local:
            geometry.append(step)
            continue
        require(step["fusion"] == params["FUSION"], f"step {index}: fusion mismatch")
        offset, ranges = expected[index]
        require(
            step["offset"] == offset and step["video_ranges"] == ranges,
            f"step {index}: video offset or boundaries differ from {params['SEAM']} geometry",
        )
        for modality, limit in (("video", VIDEO_GRID[0]), ("audio", AUDIO_T)):
            ranges = step[f"{modality}_ranges"]
            weights = step[f"{modality}_right_weights"]
            require(
                len(ranges) == params["COUNT"]
                and len(weights) == len(ranges) - 1
                and ranges[0][0] == 0
                and ranges[-1][-1] == limit,
                f"step {index}: missing {modality} coverage",
            )
            for i, ((a, b), (c, d)) in enumerate(zip(ranges, ranges[1:])):
                require(
                    a < c < b < d
                    and (i == 0 or ranges[i - 1][1] < c)
                    and len(weights[i]) == b - c
                    and all(isfinite(x) and 0 <= x <= 1 for x in weights[i]),
                    f"step {index}: invalid {modality} overlap or weights",
                )
        geometry.append(
            {k: v for k, v in step.items() if not k.endswith("_disagreement")}
        )
    return geometry


def validate_receipts(case, path, request_id):
    track = case["track"]
    require(
        track in MARKERS and case.get("state") != "deferred-implementation",
        "case has no supported receipt format",
    )
    records = read_receipts(path, MARKERS[track], request_id)
    if track == "sparse":
        check_sparse(case, records)
    else:
        require(
            sorted(row["rank"] for row in records) == list(range(case["devices"])),
            "expected one receipt per rank",
        )
        check = check_chunk if track == "chunk" else check_window
        layouts = [check(case, row) for row in records]
        require(
            all(layout == layouts[0] for layout in layouts),
            "geometry differs across ranks",
        )
    return dict(
        case=case["id"],
        request_id=request_id,
        receipt_check="passed",
        native_profile_required=track == "sparse",
        records=records,
    )


def compile_plan(cases):
    phases = []
    start = 0
    for name, minutes, tracks, gate in PHASES:
        phases.append(
            dict(
                phase=name,
                start_minute=start,
                end_minute=start + minutes,
                exit_gate=gate,
                cases=[
                    case_id
                    for case_id, case in cases.items()
                    if case["track"] in tracks
                ],
            )
        )
        start += minutes
    return dict(
        launch_authorized=False,
        device_budget_minutes=start,
        phases=phases,
        cases=list(cases.values()),
    )


def summarize(root, cases):
    metrics = (
        "client_e2e_s",
        "server_e2e_s",
        "dit_s",
        "vae_s",
        "audio_postprocess_s",
        "peak_hbm_gib",
        "communication_s",
    )
    result = {}
    for case_id in cases:
        path = root / "cases" / case_id / "timing.json"
        if not path.is_file():
            result[case_id] = {"status": "pending"}
            continue
        artifact = json.loads(path.read_text())
        samples = [
            sample for sample in artifact["samples"] if sample["phase"] == "measured"
        ]
        if not samples:
            result[case_id] = {"status": "awaiting-measurement"}
            continue
        require(
            all("client_e2e_s" in sample for sample in samples),
            f"{case_id}: missing measured client samples",
        )
        stats = {}
        for metric in metrics:
            values = [sample[metric] for sample in samples if metric in sample]
            require(
                all(
                    type(value) in (float, int) and isfinite(value) and value >= 0
                    for value in values
                ),
                f"{case_id}: invalid {metric}",
            )
            if values:
                stats[metric] = dict(
                    n=len(values),
                    median=median(values),
                    mean=mean(values),
                    max=max(values),
                    samples=values,
                )
        result[case_id] = dict(
            status="timings-present", contract=artifact["contract"], timings=stats
        )
    return result


def check_media(streams):
    video_streams = [stream for stream in streams if stream["codec_type"] == "video"]
    audio_streams = [stream for stream in streams if stream["codec_type"] == "audio"]
    require(
        len(video_streams) == len(audio_streams) == 1,
        "expected one video and one audio stream",
    )
    video, audio = video_streams[0], audio_streams[0]
    require(
        (video["width"], video["height"]) == (1344, 768)
        and Fraction(video["avg_frame_rate"]) == 24
        and int(video["nb_read_frames"]) == FRAMES,
        "video frame count, resolution or rate differs from the contract",
    )
    require(
        int(audio["sample_rate"]) == 32000 and int(audio["nb_read_frames"]) > 0,
        "expected readable 32 kHz audio",
    )
    video_time = float(video["duration"])
    audio_time = float(audio["duration"])
    av_offset = float(audio["start_time"]) - float(video["start_time"])
    frame_time = 1 / 24
    require(
        abs(video_time - FRAMES * frame_time) <= frame_time
        and abs(audio_time - video_time) <= frame_time
        and abs(av_offset) <= frame_time,
        "stream duration or AV start-time offset exceeds one frame",
    )
    return dict(
        media_check="passed",
        frames=FRAMES,
        sample_rate=32000,
        video_s=video_time,
        audio_s=audio_time,
        audio_start_offset_s=av_offset,
    )


def probe_media(path):
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-show_entries",
            "stream=codec_type,width,height,avg_frame_rate,nb_read_frames,sample_rate,duration,start_time",
            "-of",
            "json",
            str(path.resolve(strict=True)),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return check_media(json.loads(probe.stdout)["streams"])


def run_client(case, args, client):
    contract = json.loads(args.contract.read_text())
    require(
        bool(contract.get("source_sha"))
        and bool(contract.get("checkpoint_manifest_sha256")),
        "timing contract requires source_sha and checkpoint_manifest_sha256",
    )
    case_dir = args.artifact_root / "cases" / case["id"]
    case_dir.mkdir(parents=True, exist_ok=True)
    with (case_dir / ".timing.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return record_client_sample(case, args, client, contract, case_dir)


def record_client_sample(case, args, client, contract, case_dir):
    timing = case_dir / "timing.json"
    artifact = (
        json.loads(timing.read_text())
        if timing.exists()
        else dict(contract=contract, samples=[])
    )
    require(
        artifact["contract"] == contract,
        "timing contract differs from existing case samples",
    )
    media = case_dir / "video"
    media.mkdir(exist_ok=True)
    output = media / f"{args.phase}-{len(artifact['samples']) + 1:03d}.mp4"
    require(not output.exists(), f"output already exists: {output}")
    payload = dict(
        prompt=args.prompt,
        task="t2va",
        conditions=[],
        target=dict(short_edge=768, aspect_ratio="16:9", duration_seconds=15),
        num_outputs_per_prompt=1,
        num_inference_steps=4,
        seed=args.seed,
        flow_shift=12.0,
        audio_flow_shift=3.0,
        vae_decoder="light",
        quality=args.quality or case.get("quality", "lossless"),
    )
    # Keep partial downloads and JSON writes from becoming successful samples.
    with TemporaryDirectory(dir=media) as staging:
        partial = Path(staging) / "output.mp4"
        started = perf_counter()
        job_id = client.generate(payload, partial, Event())["id"]
        elapsed = perf_counter() - started
        require(partial.stat().st_size > 0, "client returned an empty media file")
        partial.replace(output)
    sample = dict(
        phase=args.phase,
        client_e2e_s=elapsed,
        job_id=job_id,
        media=str(output.relative_to(case_dir)),
        seed=args.seed,
        quality=payload["quality"],
        prompt_sha256=sha256(args.prompt.encode()).hexdigest(),
    )
    artifact["samples"].append(sample)
    with NamedTemporaryFile(dir=case_dir, mode="w", delete=False) as pending:
        json.dump(artifact, pending, indent=2, allow_nan=False)
        pending_path = Path(pending.name)
    pending_path.replace(timing)
    return sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("plan")
    check = commands.add_parser("check-receipts")
    check.add_argument("case")
    check.add_argument("log", type=Path)
    check.add_argument("request_id")
    commands.add_parser("summarize").add_argument("artifact_root", type=Path)
    commands.add_parser("check-media").add_argument("media", type=Path)
    client = commands.add_parser(
        "run-client", help="Send one request to an already authorized running server"
    )
    client.add_argument("case")
    client.add_argument("artifact_root", type=Path)
    client.add_argument("contract", type=Path)
    client.add_argument(
        "--client-dir",
        required=True,
        type=Path,
        help="Phase 10 directory containing h3_chunks.py",
    )
    client.add_argument(
        "--phase", required=True, choices=("warmup", "diagnostic", "measured")
    )
    client.add_argument("--url", default="http://127.0.0.1:30104")
    client.add_argument("--timeout", type=int, default=1800)
    client.add_argument(
        "--prompt",
        default="A curious raccoon explores a quiet forest in one continuous shot.",
    )
    client.add_argument("--seed", type=int, default=1101)
    client.add_argument("--quality", choices=("exact", "lossless"))
    args = parser.parse_args()
    try:
        cases = load_plan()
        if args.command == "plan":
            result = compile_plan(cases)
        elif args.command == "check-receipts":
            result = validate_receipts(cases[args.case], args.log, args.request_id)
        elif args.command == "check-media":
            result = probe_media(args.media)
        elif args.command == "run-client":
            require(args.timeout > 0, "timeout must be positive")
            case = cases[args.case]
            require(
                case["state"] not in {"deferred-implementation", "select-finalist"},
                "select an implemented case before running",
            )
            require(
                (args.client_dir / "h3_chunks.py").is_file(),
                "missing Phase 10 client module",
            )
            sys.path.insert(0, str(args.client_dir))
            from h3_chunks import Client

            result = run_client(case, args, Client(args.url, args.timeout))
        else:
            result = summarize(args.artifact_root, cases)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
        parser.exit(1, f"{error}\n")
    except subprocess.CalledProcessError as error:
        parser.exit(1, f"ffprobe failed: {error.stderr}\n")


if __name__ == "__main__":
    main()
