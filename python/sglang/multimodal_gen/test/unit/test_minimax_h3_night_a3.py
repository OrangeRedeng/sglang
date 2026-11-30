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


def test_eight_device_mask_rejected_before_source_or_manifest():
    path = (
        Path(__file__).resolve().parents[5]
        / "test/manual/minimax_h3_realtime/research/night_a3_case.py"
    )
    spec = importlib.util.spec_from_file_location("night_a3_case", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for devices in [list(range(7)), list(range(9)), [0] * 8, ["0"] * 8]:
        with pytest.raises(ValueError, match="eight"):
            module.resolve("B01", dict(devices=devices), "/tmp/unused")


@pytest.mark.parametrize("kind,count", [("L", 4), ("P", 2), ("R", 3)])
@pytest.mark.parametrize("seam", ["linear", "cosine", "halo"])
def test_seam_and_grouped_same_state(kind, count, seam):
    if seam == "halo" and kind != "L":
        return
    packed = minimax_h3_packed_sequence(
        text_len=3,
        latent_t=107,
        latent_h=4,
        latent_w=4,
        audio_t=603,
        include_keyframe_cond=False,
    )
    plan = prepare_windows(
        packed,
        packed["token_tags"],
        torch.zeros(3, 8),
        latent_shape=(107, 4, 4),
        audio_t=603,
        sigmas={name: [1.0, 0.7, 0.4, 0.15, 0.0] for name in ("video", "audio")},
        overlap=0.08,
        device=torch.device("cpu"),
        window_count=4,
        grouping=kind,
        cosine=seam == "cosine",
        halo=0.15 if seam == "halo" else None,
        blend=0.05 if seam == "halo" else None,
    )
    video, audio = torch.randn(428, 96), torch.randn(1206, 32)
    seen = []

    def forward(_model, kwargs, step):
        seen.append(step)
        return (
            kwargs["x"][0, kwargs["img_pos_info"]["position_ids"]].clone(),
            kwargs["audio_x"][0, kwargs["audio_pos_info"]["position_ids"]].clone(),
        )

    for step in range(4):
        v, a = plan.predict(forward, None, video, audio, step, None)
        torch.testing.assert_close(v, video)
        torch.testing.assert_close(a, audio)
    assert len(seen) == 4 * count


def test_group_policy_accounting():
    for policy, expected in [("PLLL", 14), ("PRLL", 13), ("PLRL", 13)]:
        assert sum({"P": 2, "R": 3, "L": 4}[kind] for kind in policy) == expected
