# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.denoise_loop import (
    MiniMaxH3DenoiseBranch,
    minimax_h3_denoise_loop,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.packed_sequence import (
    minimax_h3_packed_sequence,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.windowing import (
    _step_plan,
    prepare_window_predictor,
)


@pytest.mark.parametrize(
    "policy,seam,fusion,count",
    [
        (None, None, None, 3),
        ("GLLL", "half-window", "linear", 3),
        ("LGLL", "half-overlap", "cosine", 4),
        ("LLGL", "shifted", "linear", 3),
        ("LLLG", "fixed", "cosine", 3),
        ("LLLL", "fixed", "confidence-fusion", 3),
        ("LLLL", "fixed", "confidence-fusion", 4),
    ],
)
def test_window_controls_keep_one_av_trajectory(
    monkeypatch, policy, seam, fusion, count
):
    for key, value in (
        ("WINDOW_POLICY", policy),
        ("SEAM_POLICY", seam),
        ("WINDOW_QUALITY", fusion),
        ("WINDOW_GLOBAL_STEPS", None),
    ):
        if value is None:
            monkeypatch.delenv(f"SGLANG_H3_{key}", raising=False)
        else:
            monkeypatch.setenv(f"SGLANG_H3_{key}", value)
    frames, audio_t = 27, 150
    device = torch.device("cpu")
    packed = minimax_h3_packed_sequence(
        text_len=3,
        latent_t=frames,
        latent_h=4,
        latent_w=4,
        audio_t=audio_t,
        include_keyframe_cond=False,
    )
    tags = packed["token_tags"]
    text = torch.zeros(3, 8)
    branch = MiniMaxH3DenoiseBranch(
        packed=packed, text_embeddings=text, token_tags=tags, device=device
    )
    schedule = [1.0, 0.7, 0.4, 0.15, 0.0]
    forwards, updates, receipts = [], [], []

    def forward(_model, kwargs, step):
        forwards.append(step)
        return (
            torch.zeros(kwargs["img_pos_info"]["position_ids"].numel(), 96),
            torch.zeros(kwargs["audio_pos_info"]["position_ids"].numel(), 32),
        )

    def prepare(local):
        for key in ("img_pos", "audio_pos"):
            times = packed["img_position_ids"][packed[key], 0].float()
            local_times = local.static_kwargs["img_position_ids"][
                0, getattr(local, key), 0
            ]
            assert torch.isin(local_times, times).all()

    predictor = prepare_window_predictor(
        packed=packed,
        tags=tags,
        text_embeddings=text,
        latent_shape=(frames, 4, 4),
        audio_t=audio_t,
        count=count,
        sigmas={"video": schedule, "audio": schedule},
        device=device,
        prepare_branch=prepare,
        forward=forward,
        full_branch=branch,
        receipts=receipts,
    )
    video = torch.randn(frames * 4, 96)
    audio = torch.randn(audio_t * 2, 32)
    output = minimax_h3_denoise_loop(
        model=SimpleNamespace(prepare_adaln_plans=lambda entries: None),
        model_forward=forward,
        positive=branch,
        initial_video_rows=video.clone(),
        initial_audio_rows=audio.clone(),
        keyframe_cond_rows=None,
        sigmas_video=schedule,
        sigmas_audio=schedule,
        device=device,
        window_predictor=predictor,
        on_step=lambda step, *_: updates.append(step),
    )
    assert updates == [0, 1, 2, 3]
    assert forwards == [
        step
        for step, mode in enumerate(policy or "LLLL")
        for _ in range(1 if mode == "G" else count)
    ]
    torch.testing.assert_close(output[0], video)
    torch.testing.assert_close(output[1], audio)
    for receipt in receipts:
        if receipt["mode"] == "L":
            for name in ("video", "audio"):
                for ramp in receipt[f"{name}_right_weights"]:
                    assert all(0 <= weight <= 1 for weight in ramp)


def test_invalid_half_shift_fails_instead_of_clipping():
    with pytest.raises(ValueError, match="exclusive|overlap"):
        _step_plan(107, 106, "LLLL", "half-window")


def test_half_shift_ignores_offsets_for_global_steps():
    assert _step_plan(107, 31, "LGGL", "half-window") == (0, None, None, 0)
    with pytest.raises(ValueError, match="edge or triple overlap"):
        _step_plan(107, 31, "LLLL", "half-window")
