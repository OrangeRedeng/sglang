# SPDX-License-Identifier: Apache-2.0
"""CPU geometry and persistent-reference contracts."""

import pytest
import torch

from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.continuation import (
    _audio_t,
    plan_continuation_windows,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.packed_sequence import (
    minimax_h3_packed_sequence_ref2va_blocks,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.time_request import (
    minimax_h3_video_latent_t,
)


@pytest.mark.parametrize(
    "window,starts",
    [
        (192, [0, 170]),
        (141, [0, 119, 238]),
        (107, [0, 85, 170, 255]),
        (90, [0, 68, 136, 204, 272]),
    ],
)
@pytest.mark.parametrize("overlap", [22, 39])
def test_native_coverage(window, starts, overlap):
    windows = plan_continuation_windows(362, window + overlap - 22, overlap)
    assert [w.start for w in windows] == starts
    cv = ca = rgb = 0
    for w in windows:
        assert w.start + w.overlap == rgb
        v0 = cv - (minimax_h3_video_latent_t(w.overlap) if w.overlap else 0)
        assert _audio_t(w.start + w.overlap) == ca
        cv = v0 + minimax_h3_video_latent_t(w.stop - w.start)
        ca = _audio_t(w.stop)
        rgb = w.stop
    assert (rgb, cv, ca) == (362, minimax_h3_video_latent_t(362), _audio_t(362))


def build(offset, anchors):
    return minimax_h3_packed_sequence_ref2va_blocks(
        text_len=3,
        latent_t=27,
        latent_h=4,
        latent_w=4,
        audio_t=150,
        ref_blocks=[
            *anchors,
            dict(
                kind="latent_guide", latent_t=7, latent_h=4, latent_w=4, ref_audio_t=37
            ),
        ],
        temporal_offset=offset,
    )


def test_absolute_anchors_do_not_move_target_or_guide():
    anchor = dict(
        kind="latent_anchor",
        latent_t=1,
        latent_h=4,
        latent_w=4,
        ref_audio_t=0,
        absolute_temporal_position=4.666666666666667,
    )
    for offset in (198.33333333333334, 396.6666666666667):
        baseline = build(offset, [])
        packed = build(offset, [anchor])
        ids = packed["img_pos"]
        assert not packed["update_mask"][:32].any()
        assert packed["update_mask"][32:].all()
        assert int((~packed["audio_update_mask"]).sum()) == 74
        assert torch.equal(
            packed["img_position_ids"][ids[:4], 0],
            torch.full((4,), anchor["absolute_temporal_position"], dtype=torch.float64),
        )
        torch.testing.assert_close(
            packed["img_position_ids"][ids[4:]],
            baseline["img_position_ids"][baseline["img_pos"]],
            rtol=0,
            atol=0,
        )
        assert packed["stream_layout"]["cond_image_shapes"] == ((1, 2, 2), (7, 2, 2))
        assert len(packed["video_spans"]) == 3


def test_invalid_anchor_and_guide_order():
    anchor = dict(
        kind="latent_anchor",
        latent_t=1,
        latent_h=4,
        latent_w=4,
        ref_audio_t=0,
        absolute_temporal_position=float("nan"),
    )
    with pytest.raises(ValueError, match="latent_anchor"):
        build(10, [anchor])
    anchor["absolute_temporal_position"] = 4
    anchor["ref_audio_t"] = 1
    with pytest.raises(ValueError, match="latent_anchor"):
        build(10, [anchor])


@pytest.mark.parametrize("variant", ["A0", "A1", "A2", "A3"])
def test_runtime_reference_ownership_counters_and_cleanup(monkeypatch, variant):
    from types import SimpleNamespace as NS
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3 import (
        continuation as c,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages import (
        denoising as d,
    )

    monkeypatch.setenv("SGLANG_H3_CONTINUATION_MEMORY", variant)
    monkeypatch.setenv("SGLANG_H3_CONTINUATION_WINDOW_FRAMES", "90")
    monkeypatch.setenv("SGLANG_H3_CONTINUATION_OVERLAP_FRAMES", "22")
    monkeypatch.delenv("SGLANG_H3_WINDOW_MODE", raising=False)
    monkeypatch.setattr(c, "get_world_rank", lambda: 0)
    monkeypatch.setattr(
        c,
        "current_platform",
        NS(get_local_torch_device=lambda: torch.device("cpu"), is_npu=lambda: False),
    )
    plan = NS(task="t2va", materials=[], shape={"frame_count": 362})
    monkeypatch.setattr(c, "minimax_h3_plan_from_batch", lambda batch: plan)
    sigmas = {m: [1, 0.7, 0.4, 0.15, 0] for m in ("video", "audio")}
    ctx = NS(
        keyframe=None,
        is_ref2va=False,
        sigmas=sigmas,
        latent_t=107,
        latent_h=4,
        latent_w=4,
        audio_t=_audio_t(362),
        state={
            "initial_video_rows": torch.arange(107 * 4 * 96).reshape(-1, 96).float(),
            "initial_audio_rows": torch.arange(_audio_t(362) * 2 * 32)
            .reshape(-1, 32)
            .float(),
        },
        embeddings={
            "positive": {
                "text_len": 3,
                "hidden_states": torch.zeros(3, 8),
                "text_token_tags": torch.ones(3, dtype=torch.long),
            }
        },
    )
    monkeypatch.setattr(d, "_resolve_full_loop_context", lambda batch: ctx)
    model = NS(final_layer=NS(_pdd_heads=None), modules=lambda: [])
    monkeypatch.setattr(d, "_resolve_denoise_model", lambda *args, **kwargs: model)
    stage = NS(
        stochastic_sampling=False,
        _component_residency_manager=None,
        _cache_dit_requested_for_batch=lambda b: False,
        _maybe_enable_cache_dit_and_torch_compile=lambda *a: None,
        _begin_dit_use=lambda *a: model,
        _forward_dit=lambda *a, **k: None,
        check_cancelled=lambda b: None,
        step_profile=lambda: None,
        _profile_denoising_step=lambda *a, **k: None,
    )
    finished = []
    stage._finish_active_component_use = lambda: finished.append(True)
    args = NS(
        component_attention_backends={},
        attention_backend="torch_sdpa",
        pipeline_config=NS(uses_subblock_attention=lambda a: False),
        enable_torch_compile=False,
        enable_breakable_cuda_graph=False,
        minimax_h3_ffn_active_fraction=1.0,
    )
    batch = NS(request_id="host", sampling_params=NS(enable_spectrum=False), extra={})
    seen = []

    def loop(**kwargs):
        positive = kwargs["positive"]
        v, a = kwargs["initial_video_rows"], kwargs["initial_audio_rows"]
        seen.append(
            (
                int((~positive.update_mask).sum()),
                int((~positive.audio_update_mask).sum()),
            )
        )
        if kwargs["keyframe_cond_rows"] is not None:
            assert torch.equal(
                v[: positive.video_target_start], kwargs["keyframe_cond_rows"]
            )
        for step in range(4):
            kwargs["model_forward"](model, {}, step)
            kwargs["on_step"](step, v, a)
        return v, a

    monkeypatch.setattr(c, "minimax_h3_denoise_loop", loop)
    c.run_latent_continuation(stage, batch, args)
    receipts = batch.extra["minimax_h3_continuation_receipt"]
    assert sum(r["scheduler_updates"] for r in receipts) == 20
    assert sum(r["dit_evaluations"] for r in receipts) == 20
    assert finished == [True]
    assert receipts[-1]["committed_video_t"] == 107
    assert receipts[-1]["committed_audio_t"] == _audio_t(362)
    g0 = None
    for i, r in enumerate(receipts):
        refs = r["persistent_references"]
        assert len(refs) <= 3
        assert seen[i][0] == 4 * (r["guide_video_t"] + len(refs))
        assert seen[i][1] == 2 * r["guide_audio_t"]
        for ref in refs:
            assert ref["source_chunk"] < i
            assert ref["source_rgb_frame"] < r["frames"][0]
            if ref["role"] == "G0":
                g0 = ref if g0 is None else g0
                assert ref == g0
            if ref["role"] == "bridge":
                assert ref["source_chunk"] == i - 2
    if variant == "A0":
        assert all(not r["persistent_references"] for r in receipts)
    if variant == "A3":
        assert any(
            any(ref["role"] == "bridge" for ref in r["persistent_references"])
            for r in receipts
        )

    def cancelled(b):
        raise RuntimeError("cancelled")

    stage.check_cancelled = cancelled
    with pytest.raises(RuntimeError, match="cancelled"):
        c.run_latent_continuation(stage, batch, args)
    assert finished == [True, True]


def test_weighted_overlap_preserves_av_endpoints_and_nonfinite_fallback():
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.continuation import (
        _blend_committed_overlap,
    )

    video = torch.zeros(5, 1)
    predicted = torch.full_like(video, 4)
    predicted[2] = torch.nan
    _blend_committed_overlap(video, predicted, time_dim=0)
    torch.testing.assert_close(video[:, 0], torch.tensor([0.0, 1.0, 0.0, 3.0, 4.0]))
    audio = torch.zeros(2, 5, 1)
    _blend_committed_overlap(audio, torch.ones_like(audio), time_dim=1)
    torch.testing.assert_close(audio[:, :, 0], torch.linspace(0, 1, 5).expand(2, -1))
