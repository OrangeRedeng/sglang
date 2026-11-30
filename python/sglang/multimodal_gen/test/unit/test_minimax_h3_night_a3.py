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


@pytest.mark.parametrize("count", [1, 2, 3, 4])
@pytest.mark.parametrize("guided", [False, True])
def test_hierarchical_target_fusion_and_w1_native_parity(count, guided):
    from functools import partial
    from types import SimpleNamespace
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.denoise_loop import (
        MiniMaxH3DenoiseBranch,
        minimax_h3_denoise_loop,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.hierarchical import (
        HierarchicalPredictions,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.packed_sequence import (
        minimax_h3_packed_sequence_ref2va_blocks,
    )

    geometry = dict(text_len=3, latent_t=41, latent_h=4, latent_w=4, audio_t=235)
    gv, ga = (7, 36) if guided else (0, 0)
    if guided:
        packed = minimax_h3_packed_sequence_ref2va_blocks(
            **geometry,
            ref_blocks=[
                dict(
                    kind="latent_guide",
                    latent_t=gv,
                    latent_h=4,
                    latent_w=4,
                    ref_audio_t=ga,
                )
            ],
            temporal_offset=198.0,
        )
    else:
        packed = minimax_h3_packed_sequence(**geometry, include_keyframe_cond=False)
    embeddings = torch.zeros(3, 8)
    positive = MiniMaxH3DenoiseBranch(
        packed=packed,
        text_embeddings=embeddings,
        token_tags=packed["token_tags"],
        device=torch.device("cpu"),
    )
    sigmas = {name: [1.0, 0.7, 0.4, 0.15, 0.0] for name in ("video", "audio")}
    inner = HierarchicalPredictions(
        packed,
        embeddings,
        latent_shape=(41, 4, 4),
        audio_t=235,
        guide_video_t=gv,
        guide_audio_t=ga,
        sigmas=sigmas,
        overlap=0.08,
        count=count,
        device=torch.device("cpu"),
        prepare_branch=lambda _: None,
    )
    video, audio = torch.randn((gv + 41) * 4, 96), torch.randn((ga + 235) * 2, 32)
    guide_v = video[: gv * 4].clone() if guided else None
    guide_a = audio[: ga * 2].clone() if guided else None
    calls = []

    def forward(_model, kwargs, step):
        calls.append(step)
        v = kwargs["x"][0, kwargs["img_pos_info"]["position_ids"]]
        a = kwargs["audio_x"][0, kwargs["audio_pos_info"]["position_ids"]]
        return v[kwargs["update_mask"]] * 0.25, a * 0.5

    def run(window_forward):
        return minimax_h3_denoise_loop(
            model=SimpleNamespace(prepare_adaln_plans=lambda _: None),
            model_forward=forward,
            window_forward=window_forward,
            positive=positive,
            initial_video_rows=video.clone(),
            initial_audio_rows=audio.clone(),
            keyframe_cond_rows=guide_v,
            audio_ref_rows=guide_a,
            sigmas_video=sigmas["video"],
            sigmas_audio=sigmas["audio"],
            device=torch.device("cpu"),
            imgvid_cond_noise_aug_for_inference=1.0,
            audio_cond_noise_aug_for_inference=1.0,
        )

    expected = run(None)
    calls.clear()
    actual = run(partial(inner.predict, forward))
    assert len(calls) == 4 * count
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b)
    if guided:
        torch.testing.assert_close(actual[0][: gv * 4], guide_v)
        torch.testing.assert_close(actual[1][: ga * 2], guide_a)


@pytest.mark.parametrize("window,count", [(192, 2), (141, 3), (107, 4)])
def test_continuation_cumulative_native_av_grid(window, count):
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.continuation import (
        plan_continuation_windows,
        _audio_t,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.time_request import (
        minimax_h3_video_latent_t,
    )

    plans = plan_continuation_windows(362, window, 22)
    assert len(plans) == count
    video = audio = 0
    for plan in plans:
        overlap_v = minimax_h3_video_latent_t(plan.overlap) if plan.overlap else 0
        assert video - overlap_v >= 0
        assert _audio_t(plan.start + plan.overlap) == audio
        video += minimax_h3_video_latent_t(plan.stop - plan.start) - overlap_v
        audio = _audio_t(plan.stop)
    assert (video, audio) == (107, 603)
