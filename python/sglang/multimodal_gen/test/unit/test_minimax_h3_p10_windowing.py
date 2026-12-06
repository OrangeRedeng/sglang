# SPDX-License-Identifier: Apache-2.0
"""Host-only seam selection and normalized AV prediction fusion."""

import pytest
import torch

from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.packed_sequence import (
    minimax_h3_packed_sequence,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.windowing import (
    half_shift_plan,
    independent_boundary_offsets,
    n_window_ranges,
    halo_ranges,
    prepare_windows,
)


@pytest.mark.parametrize("count,expected", [(3, (-3, 3)), (4, (-3, 0, 3))])
def test_independent_seams(count, expected):
    frames = 107
    changes = torch.ones(frames - 1)
    for i, delta in enumerate(expected, 1):
        center = round(i * frames / count) + delta
        changes[center - 2 : center + 1] = 0
    video = torch.cat((torch.zeros(1), changes.cumsum(0)))[:, None]
    offsets, _ = independent_boundary_offsets(video, (frames, 2, 2), count, 0.15)
    assert offsets == expected
    assert (
        independent_boundary_offsets(video, (frames, 2, 2), count, 0.15)[0] == expected
    )
    for ranges in (
        n_window_ranges(frames, 0.15, count, offsets),
        halo_ranges(frames, count, 0.15, offsets),
    ):
        covered = set()
        for left, right in ranges:
            assert 0 <= left < right <= frames
            covered.update(range(left, right))
        assert len(covered) == frames
    with pytest.raises(ValueError):
        n_window_ranges(frames, 0.15, count, tuple([100] * (count - 1)))


def test_tie_and_nonfinite_fallback():
    assert independent_boundary_offsets(torch.zeros(107, 1), (107, 2, 2), 4, 0.15)[
        0
    ] == (0, 0, 0)
    assert independent_boundary_offsets(
        torch.full((107, 1), float("nan")), (107, 2, 2), 4, 0.15
    )[0] == (0, 0, 0)


@pytest.mark.parametrize("count", [1, 3, 4])
def test_confidence_partition_and_native_audio(monkeypatch, count):
    monkeypatch.setenv("SGLANG_H3_WINDOW_QUALITY", "confidence-fusion")
    frames, at = 107, 603
    packed = minimax_h3_packed_sequence(
        text_len=3,
        latent_t=frames,
        latent_h=4,
        latent_w=4,
        audio_t=at,
        include_keyframe_cond=False,
    )
    plan = prepare_windows(
        packed,
        packed["token_tags"],
        torch.zeros(3, 8),
        latent_shape=(frames, 4, 4),
        audio_t=at,
        sigmas={m: [1, 0.7, 0.4, 0.15, 0] for m in ("video", "audio")},
        overlap=0.15,
        device=torch.device("cpu"),
        window_count=count,
    )
    v, a = torch.randn(frames * 4, 96), torch.randn(at * 2, 32)
    values = [(v[w.video].clone(), a[w.audio.flatten()].clone()) for w in plan.windows]
    report = {}
    out = plan._fuse_normalized(values, v, a, report)
    torch.testing.assert_close(out[0], v)
    torch.testing.assert_close(out[1], a)
    for modality, name in enumerate(("video_fusion_weights", "audio_fusion_weights")):
        summed = torch.zeros(out[modality].shape[0])
        for w, weights in zip(plan.windows, report[name]):
            ids = (
                torch.arange(w.video.start, w.video.stop)
                if modality == 0
                else w.audio.flatten()
            )
            weights = torch.tensor(weights)
            assert torch.isfinite(weights).all() and (weights >= 0).all()
            summed.index_add_(0, ids, weights)
        torch.testing.assert_close(summed, torch.ones_like(summed))


@pytest.mark.parametrize("count", [3, 4])
@pytest.mark.parametrize("interleave", [False, True])
@pytest.mark.parametrize("policy", ["LLLL", "GLLL"])
def test_four_global_updates_with_confidence_windows(
    monkeypatch, count, interleave, policy
):
    from types import SimpleNamespace
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.denoise_loop import (
        MiniMaxH3DenoiseBranch,
        minimax_h3_denoise_loop,
    )

    monkeypatch.setenv("SGLANG_H3_WINDOW_QUALITY", "confidence-fusion")
    packed = minimax_h3_packed_sequence(
        text_len=3,
        latent_t=27,
        latent_h=4,
        latent_w=4,
        audio_t=150,
        include_keyframe_cond=False,
    )
    embedding = torch.zeros(3, 8)
    positive = MiniMaxH3DenoiseBranch(
        packed=packed,
        text_embeddings=embedding,
        token_tags=packed["token_tags"],
        device=torch.device("cpu"),
    )
    schedule = [1.0, 0.7, 0.4, 0.15, 0.0]
    plan = prepare_windows(
        packed,
        packed["token_tags"],
        embedding,
        latent_shape=(27, 4, 4),
        audio_t=150,
        sigmas={name: schedule for name in ("video", "audio")},
        overlap=0.15,
        device=torch.device("cpu"),
        window_count=count,
    )
    forwards, updates = [], []
    monkeypatch.setenv("SGLANG_H3_INTERLEAVE_WINDOWS", str(int(interleave)))
    for index, window in enumerate(plan.windows):
        original = window.branch.forward_kwargs

        def identified(*args, original=original, index=index, **kwargs):
            return dict(original(*args, **kwargs), test_window=index)

        monkeypatch.setattr(window.branch, "forward_kwargs", identified)

    def forward(model, kwargs, step):
        forwards.append((step, kwargs["test_window"]))
        return (
            torch.zeros(kwargs["img_pos_info"]["position_ids"].numel(), 96),
            torch.zeros(kwargs["audio_pos_info"]["position_ids"].numel(), 32),
        )

    initial_video = torch.randn(27 * 4, 96)
    initial_audio = torch.randn(300, 32)
    snapshots = [(initial_video.clone(), initial_audio.clone())]

    def global_forward(model, kwargs, step):
        assert policy[step] == "G"
        forwards.append((step, None))
        return torch.ones_like(initial_video), torch.ones_like(initial_audio)

    def local_forward(model, video, audio, step, slot):
        torch.testing.assert_close(video, snapshots[step][0])
        torch.testing.assert_close(audio, snapshots[step][1])
        return plan.predict(forward, model, video, audio, step, slot)

    def on_step(step, video, audio):
        updates.append(step)
        snapshots.append((video.clone(), audio.clone()))

    output = minimax_h3_denoise_loop(
        model=SimpleNamespace(prepare_adaln_plans=lambda entries: None),
        positive=positive,
        initial_video_rows=initial_video,
        initial_audio_rows=initial_audio,
        keyframe_cond_rows=None,
        sigmas_video=schedule,
        sigmas_audio=schedule,
        device=torch.device("cpu"),
        model_forward=global_forward,
        window_policy=policy,
        window_forward=local_forward,
        on_step=on_step,
    )
    assert updates == [0, 1, 2, 3]
    assert forwards == [
        (step, index)
        for step in range(4)
        for index in (
            (None,)
            if policy[step] == "G"
            else range(count - 1, -1, -1)
            if interleave and step % 2
            else range(count)
        )
    ]
    assert all(torch.isfinite(value).all() for value in output)
    if policy == "GLLL":
        assert not torch.equal(snapshots[0][0], snapshots[1][0])
        assert not torch.equal(snapshots[0][1], snapshots[1][1])


@pytest.mark.parametrize(
    "count,expected_half_overlap,expected_half_window",
    [(2, 4, 29), (3, 1, 18), (4, 1, 14)],
)
def test_half_shift_keeps_fixed_and_global_steps(
    count, expected_half_overlap, expected_half_window
):
    assert half_shift_plan(107, 0.08, count, "LGLL", "half-overlap") == (
        0,
        None,
        -expected_half_overlap,
        0,
    )
    assert half_shift_plan(107, 0.08, count, "LLGL", "half-window") == (
        0,
        expected_half_window,
        None,
        0,
    )
