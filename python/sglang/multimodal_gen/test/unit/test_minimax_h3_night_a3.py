# SPDX-License-Identifier: Apache-2.0
"""CPU contract checks only; no accelerator or quality claims."""

import importlib.util
from pathlib import Path

import pytest
import torch

from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.packed_sequence import (
    minimax_h3_packed_sequence,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.windowing import (
    boundary_offsets,
    n_window_ranges,
    prepare_windows,
)


@pytest.mark.parametrize("count", [4, 5, 6, 8])
@pytest.mark.parametrize("frames", [103, 107, 111])
@pytest.mark.parametrize("overlap", [0.05, 0.08, 0.15, 0.5])
def test_normalized_av_coverage(count, frames, overlap):
    for offset in boundary_offsets(frames, overlap, count):
        packed = minimax_h3_packed_sequence(
            text_len=3,
            latent_t=frames,
            latent_h=4,
            latent_w=4,
            audio_t=603,
            include_keyframe_cond=False,
        )
        plan = prepare_windows(
            packed,
            packed["token_tags"],
            torch.zeros(3, 8),
            latent_shape=(frames, 4, 4),
            audio_t=603,
            sigmas={name: [1.0, 0.7, 0.4, 0.15, 0.0] for name in ("video", "audio")},
            overlap=overlap,
            device=torch.device("cpu"),
            offset=offset,
            window_count=count,
            reuse_workspace=True,
        )
        video, audio = torch.randn(frames * 4, 96), torch.randn(1206, 32)
        for step in range(2):
            outputs = [
                (video[w.video].clone(), audio[w.audio.flatten()].clone())
                for w in plan.windows
            ]
            v, a = plan._fuse_normalized(outputs, video, audio)
            torch.testing.assert_close(v, video)
            torch.testing.assert_close(a, audio)
            assert torch.isfinite(v).all() and torch.isfinite(a).all()
        assert plan.workspace.allocations == 2


def test_empty_and_triple_geometry_rejected():
    for args in [(7, 0.08, 8), (107, float("nan"), 4), (107, 0.08, 4, 100)]:
        with pytest.raises(ValueError):
            n_window_ranges(*args)


def test_eight_device_mask_rejected_before_source_or_manifest(monkeypatch):
    path = (
        Path(__file__).resolve().parents[5]
        / "test/manual/minimax_h3_realtime/research/night_a3_case.py"
    )
    monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location("night_a3_case", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for devices in [list(range(7)), list(range(9)), [0] * 8, ["0"] * 8]:
        with pytest.raises(ValueError, match="eight"):
            module.resolve("B01", dict(devices=devices), "/tmp/unused")


def test_missing_nz_dispatch_receipts_fail_closed(tmp_path):
    import sys

    research = (
        Path(__file__).resolve().parents[5] / "test/manual/minimax_h3_realtime/research"
    )
    sys.path.insert(0, str(research))
    from night_a3_receipts import validate
    import json

    (tmp_path / "quantization-selection.json").write_text(
        json.dumps(dict(method="w8a8_int", selected=["blocks.1.mlp.fc1"]))
    )
    (tmp_path / "samples.jsonl").write_text(json.dumps(dict(response=dict(id="r1"))))
    (tmp_path / "server.log").write_text("")
    with pytest.raises(ValueError, match="Missing all-rank"):
        validate(tmp_path)
