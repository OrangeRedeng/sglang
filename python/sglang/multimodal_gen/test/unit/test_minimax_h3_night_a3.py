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


@pytest.mark.parametrize("policy,expected", [("PLLL", 14), ("PRLL", 13), ("PLRL", 13)])
def test_grouped_step_policy_uses_four_native_updates(policy, expected):
    from types import SimpleNamespace
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.denoise_loop import (
        MiniMaxH3DenoiseBranch,
        minimax_h3_denoise_loop,
    )

    packed = minimax_h3_packed_sequence(
        text_len=3,
        latent_t=107,
        latent_h=4,
        latent_w=4,
        audio_t=603,
        include_keyframe_cond=False,
    )
    embeddings = torch.zeros(3, 8)
    sigmas = {name: [1.0, 0.7, 0.4, 0.15, 0.0] for name in ("video", "audio")}
    positive = MiniMaxH3DenoiseBranch(
        packed=packed,
        text_embeddings=embeddings,
        token_tags=packed["token_tags"],
        device=torch.device("cpu"),
    )
    plans = {
        kind: prepare_windows(
            packed,
            packed["token_tags"],
            embeddings,
            latent_shape=(107, 4, 4),
            audio_t=603,
            sigmas=sigmas,
            overlap=0.08,
            device=torch.device("cpu"),
            window_count=4,
            grouping=kind,
        )
        for kind in "LPR"
    }
    calls = []
    updates = []

    def forward(_model, kwargs, step):
        calls.append(step)
        return kwargs["x"][
            0, kwargs["img_pos_info"]["position_ids"]
        ].clone() * 0.25, kwargs["audio_x"][
            0, kwargs["audio_pos_info"]["position_ids"]
        ].clone() * 0.5

    def window_forward(model, video, audio, step, slot):
        return plans[policy[step]].predict(forward, model, video, audio, step, slot)

    minimax_h3_denoise_loop(
        model=SimpleNamespace(prepare_adaln_plans=lambda _: None),
        model_forward=forward,
        window_forward=window_forward,
        window_policy=policy,
        positive=positive,
        keyframe_cond_rows=None,
        initial_video_rows=torch.randn(428, 96),
        initial_audio_rows=torch.randn(1206, 32),
        sigmas_video=sigmas["video"],
        sigmas_audio=sigmas["audio"],
        device=torch.device("cpu"),
        on_step=lambda step, *_: updates.append(step),
    )
    assert len(calls) == expected
    assert updates == list(range(4))
