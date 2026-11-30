# SPDX-License-Identifier: Apache-2.0
"""Generate one H3 video through native FL2VA HTTP chunk requests."""

import argparse
from dataclasses import asdict, replace
from fractions import Fraction
import json
import math
from pathlib import Path
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request

from checkpoint_contract import assert_endpoint, model_id, validate_request
from prototypes import execute_chunks, windows
from runner import probe_media, save


DEVICE_BUDGET_BY_MODE = {"continuation": 16, "anchor_parallel": 8}
AUDIO_SAMPLE_RATE = 32000


def plan(config):
    canvas = config.get("expected_canvas", [1344, 768])
    if len(canvas) != 2 or any(
        type(size) is not int or size <= 0 or size % 32 for size in canvas
    ):
        raise ValueError(
            "expected_canvas must contain two positive 32-aligned dimensions"
        )
    mode = config["mode"]
    if mode not in DEVICE_BUDGET_BY_MODE:
        raise ValueError("mode must be continuation or anchor_parallel")
    budget = DEVICE_BUDGET_BY_MODE[mode]
    if not math.isfinite(config["duration_s"]) or config["duration_s"] <= 0:
        raise ValueError("duration_s must be positive and finite")
    total = round(config["duration_s"] * 24)
    total = max(5, total + (5 - total) % 17)
    window = config.get("window_frames", 124)
    overlap = config.get("overlap_frames", 1)
    if not 107 <= window <= 362:
        raise ValueError("Native H3 requests require 4–15 seconds per window")
    if mode == "continuation" and overlap < 1:
        raise ValueError("Continuation needs at least one overlapping boundary frame")
    if mode == "anchor_parallel" and overlap != 1:
        raise ValueError("Anchor-parallel requires one shared boundary frame")
    tasks = windows(total, window, overlap, sequential=mode == "continuation")
    tasks = [
        replace(task, sampled_frames=max(107, task.sampled_frames)) for task in tasks
    ]
    if type(config.get("stitch_raw", False)) is not bool:
        raise ValueError("stitch_raw must be a boolean")
    if config.get("first_frame") and not Path(config["first_frame"]).is_file():
        raise ValueError("first_frame must exist on the shared filesystem")
    deployment = config.get("deployment", {})
    if deployment.get("family") not in ("flashgen4", "turbo8"):
        raise ValueError(
            "Chunk endpoints require a verified merged research checkpoint"
        )
    validate_request(
        config["request"], deployment["family"], model_id(deployment["manifest_sha256"])
    )
    endpoints = config["endpoints"]
    if any(endpoint.get("deployment") != deployment for endpoint in endpoints):
        raise ValueError("All endpoints must declare the identical deployment")
    groups = [endpoint["devices"] for endpoint in endpoints]
    devices = [device for group in groups for device in group]
    urls = [endpoint["url"].rstrip("/") for endpoint in endpoints]
    if (
        not groups
        or any(not group for group in groups)
        or len(devices) > budget
        or len(set(devices)) != len(devices)
        or len(set(urls)) != len(urls)
    ):
        raise ValueError(
            f"Endpoints need unique URLs and disjoint nonempty groups within {budget} NPUs"
        )
    if any(type(device) is not int or device < 0 for device in devices):
        raise ValueError("Device IDs must be nonnegative integers")
    if mode == "anchor_parallel":
        anchors = config["anchors"]
        if len(anchors) != len(tasks) + 1:
            raise ValueError("Provide one shared boundary anchor per chunk boundary")
        if any(not Path(path).is_file() for path in anchors):
            raise ValueError("Every anchor must be an existing shared-filesystem image")
        if config.get("anchor_source") not in ("user", "oracle", "timed_draft"):
            raise ValueError("Declare anchor_source as user, oracle, or timed_draft")
        if config["anchor_source"] == "timed_draft":
            raise ValueError(
                "Generate draft anchors inside the timed system; precomputed drafts are oracle inputs"
            )
    request = config["request"]
    if request.get("conditions") or request.get("num_outputs_per_prompt", 1) != 1:
        raise ValueError(
            "The orchestrator owns conditions and requires one output per request"
        )
    if request.get("num_inference_steps") != 4 or type(request.get("seed")) is not int:
        raise ValueError("Supply the existing four-step request with an integer seed")
    if any(key not in request for key in ("model", "prompt", "target")):
        raise ValueError("request requires model, prompt, and target")
    prompts = config.get("continuation_prompts")
    if prompts is not None and (
        len(prompts) != len(tasks) or any(not p for p in prompts)
    ):
        raise ValueError(
            "continuation_prompts must contain one nonempty prompt per chunk"
        )
    return tasks


def run_media(argv, timeout):
    subprocess.run(
        argv,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        timeout=timeout,
    )


def extract_frame(video, index, image, timeout):
    run_media(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(video),
            "-vf",
            f"select=eq(n\\,{index})",
            "-frames:v",
            "1",
            "-y",
            str(image),
        ],
        timeout,
    )
    if not image.is_file():
        raise RuntimeError("Boundary frame extraction produced no image")


def payload(config, task, conditions):
    result = dict(config["request"])
    for field in ("seconds", "fps", "num_frames"):
        result.pop(field, None)
    target = dict(result["target"])
    # Ask for the native frame bin without exceeding the public 15-second cap.
    duration = min(15, max(4, (task.sampled_frames - 1) / 24))
    target.update(duration_seconds=duration)
    result.update(
        target=target,
        task="fl2va" if conditions else "t2va",
        conditions=conditions,
        num_outputs_per_prompt=1,
        seed=result["seed"] + task.index,
    )
    if config.get("continuation_prompts"):
        result["prompt"] = config["continuation_prompts"][task.index]
    return result


def keyframe(path, index):
    return dict(
        type="image",
        role="keyframe",
        frame_index=index,
        uri=Path(path).resolve().as_uri(),
    )


class Client:
    def __init__(self, url, timeout):
        self.url, self.timeout = url.rstrip("/"), timeout

    def json(self, method, path, body=None):
        request = urllib.request.Request(
            self.url + path,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Content-Type": "application/json"},
            method=method,
        )
        try:
            with urllib.request.urlopen(
                request, timeout=min(30, self.timeout)
            ) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            with error:
                detail = error.read(4096).decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"{method} {path} returned HTTP {error.code}: {detail or error.reason}"
            ) from error

    def generate(self, request, destination, cancelled):
        submitted_at = time.perf_counter()
        job = self.json("POST", "/v1/videos", request)
        accepted_at = time.perf_counter()
        path = "/v1/videos/" + urllib.parse.quote(job["id"], safe="")
        deadline = time.monotonic() + self.timeout
        try:
            while job["status"] != "completed":
                if job["status"] in ("failed", "cancelled"):
                    raise RuntimeError(
                        f"H3 generation failed: {job.get('error', job['status'])}"
                    )
                if cancelled.wait(0.1) or time.monotonic() > deadline:
                    raise TimeoutError("Chunk generation cancelled or timed out")
                job = self.json("GET", path)
            completed_at = time.perf_counter()
            with urllib.request.urlopen(
                self.url + path + "/content", timeout=self.timeout
            ) as response:
                with destination.open("wb") as output:
                    shutil.copyfileobj(response, output)
            self.last_timing = dict(
                submit_s=accepted_at - submitted_at,
                completion_wait_s=completed_at - accepted_at,
                download_s=time.perf_counter() - completed_at,
            )
            return job
        except BaseException:
            try:
                self.json("DELETE", path)
            except Exception:
                pass
            raise


def audio_boundary(frame):
    return round(Fraction(frame * AUDIO_SAMPLE_RATE, 24))


def trim_filters(task, index=0):
    first = task.commit_start - task.start
    stop = task.stop - task.start
    # Round absolute boundaries before subtracting the source origin, so
    # adjacent committed intervals cover exactly round(total_frames * SR / FPS).
    origin = audio_boundary(task.start)
    audio_first = audio_boundary(task.commit_start) - origin
    audio_stop = audio_boundary(task.stop) - origin
    return (
        f"[{index}:v]trim=start_frame={first}:end_frame={stop},setpts=PTS-STARTPTS",
        f"[{index}:a]atrim=start_sample={audio_first}:end_sample={audio_stop},asetpts=N/SR/TB",
    )


def trim_chunk(source, task, destination, timeout):
    video, audio = trim_filters(task)
    graph = f"{video}[v];{audio}[a]"
    run_media(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(source),
            "-filter_complex",
            graph,
            "-map",
            "[v]",
            "-map",
            "[a]",
            "-c:v",
            "ffv1",
            "-c:a",
            "pcm_s16le",
            "-y",
            str(destination),
        ],
        timeout,
    )


def concatenate(parts, directory, timeout):
    # Generated fixed filenames contain no quoting-sensitive characters.
    listing = directory / "concat.txt"
    listing.write_text("".join(f"file '{part.name}'\n" for part in parts))
    destination = directory / "output.mp4"
    run_media(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "concat",
            "-safe",
            "1",
            "-i",
            str(listing),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ar",
            "32000",
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            "-y",
            str(destination),
        ],
        timeout,
    )
    return destination


def concatenate_raw(records, tasks, directory, timeout):
    command = ["ffmpeg", "-v", "error"]
    filters = []
    for index, (record, task) in enumerate(zip(records, tasks)):
        command.extend(["-i", record["raw"]])
        video, audio = trim_filters(task, index)
        filters.extend([f"{video}[v{index}]", f"{audio}[a{index}]"])
    count = len(tasks)
    # Separate timelines avoid AV concat's per-segment silence padding and
    # container-duration rounding; each RGB frame and PCM sample is kept once.
    filters.extend(
        [
            "".join(f"[v{i}]" for i in range(count))
            + f"concat=n={count}:v=1:a=0,setpts=N/(24*TB)[v]",
            "".join(f"[a{i}]" for i in range(count))
            + f"concat=n={count}:v=0:a=1,asetpts=N/SR/TB[a]",
        ]
    )
    destination = directory / "output.mp4"
    command.extend(
        [
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[v]",
            "-map",
            "[a]",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-movflags",
            "+faststart",
            "-y",
            str(destination),
        ]
    )
    run_media(command, timeout)
    return destination


def generate(config, directory):
    tasks = plan(config)
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("ffmpeg and ffprobe are required")
    directory.mkdir(parents=True, exist_ok=False)
    directory = directory.resolve()
    save(directory / "config.json", config)
    save(directory / "windows.json", [asdict(task) for task in tasks])
    timeout = config.get("timeout_s", 600)
    by_group = {
        tuple(endpoint["devices"]): endpoint for endpoint in config["endpoints"]
    }
    clients = {
        group: Client(endpoint["url"], timeout) for group, endpoint in by_group.items()
    }
    for client in clients.values():
        assert_endpoint(client, model_id(config["deployment"]["manifest_sha256"]))
    started = time.perf_counter()

    def adapter(task, group, dependencies, cancelled):
        conditions = []
        if config["mode"] == "continuation" and task.index:
            previous = dependencies[task.index - 1]
            previous_task = tasks[task.index - 1]
            image = directory / f"boundary-{task.index:04d}.png"
            extract_frame(
                previous["raw"], task.start - previous_task.start, image, timeout
            )
            conditions = [keyframe(image, 0)]
        elif config["mode"] == "continuation" and config.get("first_frame"):
            conditions = [keyframe(config["first_frame"], 0)]
        elif config["mode"] == "anchor_parallel":
            conditions = [keyframe(config["anchors"][task.index], 0)]
            # A padded final request is cropped; its generated final frame is not
            # the requested timeline endpoint, so do not impose a misplaced anchor.
            if task.sampled_frames == task.stop - task.start:
                conditions.append(keyframe(config["anchors"][task.index + 1], -1))
        request = payload(config, task, conditions)
        save(directory / f"request-{task.index:04d}.json", request)
        raw = directory / f"raw-{task.index:04d}.mp4"
        begin = time.perf_counter()
        response = clients[group].generate(request, raw, cancelled)
        observed = probe_media(raw, require_stream_durations=True)
        if [observed["width"], observed["height"]] != config.get(
            "expected_canvas", [1344, 768]
        ):
            raise ValueError("Conditioning changed the requested output canvas")
        if observed["fps"] != 24 or observed["frames"] != task.sampled_frames:
            raise ValueError("Server output violates requested native frame geometry")
        if (
            observed["audio_sample_rate"] != AUDIO_SAMPLE_RATE
            or observed["audio_channels"] != 2
        ):
            raise ValueError(
                "Chunk audio must be native 32 kHz stereo; resampling is prohibited"
            )
        if observed["audio_duration_s"] + 1 / AUDIO_SAMPLE_RATE < (
            audio_boundary(task.stop) - audio_boundary(task.start)
        ) / AUDIO_SAMPLE_RATE:
            raise ValueError("Chunk audio does not cover the committed interval")
        committed = None
        if not config.get("stitch_raw", False):
            committed = directory / f"committed-{task.index:04d}.mkv"
            trim_chunk(raw, task, committed, timeout)
        record = dict(
            window=asdict(task),
            devices=list(group),
            response=response,
            media=observed,
            elapsed_s=time.perf_counter() - begin,
            raw=str(raw),
            committed=str(committed) if committed is not None else None,
            committed_frames=[task.commit_start, task.stop],
            committed_time_s=[task.commit_start / 24, task.stop / 24],
            committed_audio_samples=[
                audio_boundary(task.commit_start),
                audio_boundary(task.stop),
            ],
            source_audio_samples=[
                audio_boundary(task.commit_start) - audio_boundary(task.start),
                audio_boundary(task.stop) - audio_boundary(task.start),
            ],
            seed=request["seed"],
        )
        save(directory / f"chunk-{task.index:04d}.json", record)
        return record

    records = execute_chunks(
        tasks,
        [endpoint["devices"] for endpoint in config["endpoints"]],
        adapter,
        budget=DEVICE_BUDGET_BY_MODE[config["mode"]],
    )
    if config.get("stitch_raw", False):
        output = concatenate_raw(records, tasks, directory, timeout)
    else:
        output = concatenate(
            [Path(record["committed"]) for record in records], directory, timeout
        )
    observed = probe_media(output)
    if observed["frames"] != tasks[-1].stop or observed["fps"] != 24:
        raise ValueError("Muxed output lost or duplicated committed frames")
    if abs(observed["duration_s"] - observed["audio_duration_s"]) > 0.1:
        raise ValueError("Muxed AV duration mismatch")
    canvases = {
        (record["media"]["width"], record["media"]["height"]) for record in records
    }
    if len(canvases) != 1 or (observed["width"], observed["height"]) not in canvases:
        raise ValueError("Chunk canvases differ")
    elapsed = time.perf_counter() - started
    result = dict(
        status="completed",
        mode=config["mode"],
        output_path=str(output),
        client_e2e_s=elapsed,
        rtf=elapsed / observed["duration_s"],
        media=observed,
        stitch_raw=config.get("stitch_raw", False),
        target_audio_samples=audio_boundary(tasks[-1].stop),
        requested_steps_per_chunk=4,
        executed_nfe="unverified",
        chunks=records,
        classification="oracle"
        if config.get("anchor_source") == "oracle"
        else "approximate",
        limitations=[
            "RGB endpoint conditioning, no latent-tail or global RoPE reuse",
            "Per-window seed offsets, not global-coordinate noise",
            "Generated audio is trimmed/concatenated; continuity and lip-sync require review",
            "Device group assignments are declarations for externally managed servers",
        ],
    )
    save(directory / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.plan_only:
        print(json.dumps([asdict(task) for task in plan(config)], indent=2))
    else:
        existed = args.output.exists()
        try:
            print(json.dumps(generate(config, args.output), indent=2))
        except Exception as error:
            if not existed and args.output.is_dir():
                save(
                    args.output / "failure.json",
                    dict(status="failed", error=str(error)),
                )
            raise


if __name__ == "__main__":
    main()
