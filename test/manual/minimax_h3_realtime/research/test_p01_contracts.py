# SPDX-License-Identifier: Apache-2.0
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

CORE = (
    Path(__file__).resolve().parents[4]
    / "python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3"
)


def module(name):
    spec = importlib.util.spec_from_file_location(name, CORE / f"{name}.py")
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


replay = module("latent_replay")
timing = module("research_timing")
IDENTITY = dict(
    checkpoint="verified-merged-flashgen-sha256",
    video_decoder="verified-lightvae-sha256",
    audio_decoder="verified-native-audio-sha256",
)
GEOMETRY = dict(
    latent_t=2,
    latent_h=4,
    latent_w=6,
    audio_t=5,
    fps=24,
    num_frames=22,
    origin=[0, 0, 0],
)


def export(tmp_path):
    tensors = {
        "video": torch.randn(1, 3, 2, 6, 4).transpose(-1, -2).bfloat16(),
        "audio": torch.randn(2, 3, 10),
    }
    path = tmp_path / "artifact"
    replay.export_latents(
        path,
        tensors,
        identity=IDENTITY,
        geometry=GEOMETRY,
        request_id="r",
        source={"sha": "a" * 40},
    )
    return path, tensors


def test_cpu_owned_round_trip_preserves_av_bytes_and_layout(tmp_path):
    path, original = export(tmp_path)
    loaded, manifest = replay.load_latents(path, identity=IDENTITY, geometry=GEOMETRY)
    for name in original:
        assert torch.equal(loaded[name], original[name])
        assert loaded[name].is_contiguous()
        original[name].zero_()
        assert loaded[name].count_nonzero()
    assert (
        manifest["tensors"]["video"]["source_stride"]
        != manifest["tensors"]["video"]["stride"]
    )
    with pytest.raises(FileExistsError):
        replay.export_latents(
            path,
            original,
            identity=IDENTITY,
            geometry=GEOMETRY,
            request_id="r",
            source={},
        )


def test_replay_rejects_geometry_decoder_order_and_corruption(tmp_path):
    path, _ = export(tmp_path)
    for identity, geometry in [
        (dict(IDENTITY, video_decoder="other"), GEOMETRY),
        (IDENTITY, dict(GEOMETRY, fps=30)),
    ]:
        with pytest.raises(ValueError, match="mismatch"):
            replay.load_latents(path, identity=identity, geometry=geometry)
    with (path / "audio.pt").open("ab") as f:
        f.write(b"corruption")
    with pytest.raises(ValueError, match="checksum"):
        replay.load_latents(path, identity=IDENTITY, geometry=GEOMETRY)


def test_export_limit_prevents_cpu_copy(tmp_path, monkeypatch):
    def fail(*a, **kw):
        pytest.fail("must reject before CPU copy")

    monkeypatch.setattr(torch.Tensor, "to", fail)
    with pytest.raises(ValueError, match="byte limit"):
        replay.export_latents(
            tmp_path / "x",
            {"video": torch.ones(1, 1, 1, 1, 1), "audio": torch.ones(1, 1, 1)},
            identity=IDENTITY,
            geometry=GEOMETRY,
            request_id="r",
            source={},
            max_bytes=1,
        )


def test_disabled_export_replay_do_not_copy_or_inspect_batch(monkeypatch):
    monkeypatch.delenv("SGLANG_H3_LATENT_EXPORT", raising=False)
    monkeypatch.delenv("SGLANG_H3_LATENT_REPLAY", raising=False)
    batch = object()
    assert replay.maybe_replay(batch) is False
    replay.maybe_export(batch)


def test_host_union_excludes_nested_and_overlapping_intervals():
    rows = [
        dict(name="stage", start_ns=0, end_ns=10),
        dict(name="child", start_ns=2, end_ns=6),
        dict(name="parallel", start_ns=5, end_ns=12),
    ]
    assert timing.host_intervals(rows) == dict(
        union_ns=12, exclusive_ns={"stage": 2, "parallel": 2}
    )


def test_timing_host_has_no_device_barrier_and_is_bounded(tmp_path, monkeypatch):
    def fail(*args):
        pytest.fail("host timing must not touch device API")

    monkeypatch.setattr(torch, "get_device_module", fail)
    timer = timing.Timeline("r", tmp_path, limit=1)
    with timer.span("stage", "npu:0"):
        pass
    with timer.span("overflow"):
        pass
    receipt = json.loads(timer.flush().read_text())
    assert receipt["dropped"] == 1 and not receipt["diagnostic"]
    assert receipt["client_delivery_included"] is False
    assert receipt["spans"][0]["end_ns"] >= receipt["spans"][0]["start_ns"]


def test_timing_events_wait_only_at_explicit_diagnostic_flush(tmp_path, monkeypatch):
    calls = []

    class Event:
        def __init__(self, **kw):
            pass

        def record(self, stream):
            calls.append("record")

        def synchronize(self):
            calls.append("wait")

        def elapsed_time(self, end):
            return 7.5

    module = SimpleNamespace(Event=Event, current_stream=lambda _: "s0")
    monkeypatch.setattr(torch, "get_device_module", lambda _: module)
    timer = timing.Timeline("r", tmp_path, mode="events")
    with timer.span("decode", "cuda:0"):
        pass
    assert calls == ["record", "record"]
    receipt = json.loads(timer.flush().read_text())
    assert calls[-1] == "wait" and receipt["diagnostic"]
    assert receipt["spans"][0]["device_elapsed_ms"] == 7.5
