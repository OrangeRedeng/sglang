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


@pytest.mark.parametrize("groups,count", [(2, 4), (2, 6), (2, 8), (4, 4), (4, 8)])
def test_wp_ownership_is_complete_and_unique(groups, count):
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.windowing import (
        owned_windows,
    )

    owned = [owned_windows(count, groups, rank) for rank in range(groups)]
    assert sorted(i for group in owned for i in group) == list(range(count))
    assert len({len(group) for group in owned}) == 1


def test_wp_failure_prevents_prediction_broadcast():
    from types import SimpleNamespace
    from unittest.mock import Mock
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.windowing import (
        exchange_predictions,
    )

    group = SimpleNamespace(all_reduce=lambda x: torch.ones_like(x), broadcast=Mock())
    with pytest.raises(RuntimeError, match="resident group"):
        exchange_predictions(group, [], [], torch.empty(1), torch.empty(1))
    group.broadcast.assert_not_called()


def test_wp_prediction_collective_order_and_owner():
    from types import SimpleNamespace
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.windowing import (
        exchange_predictions,
    )

    calls = []

    def broadcast(value, src):
        calls.append((src, value.dtype))
        return value

    group = SimpleNamespace(world_size=4, all_reduce=lambda x: x, broadcast=broadcast)
    windows = [
        SimpleNamespace(video=slice(0, 3), audio=torch.arange(4)) for _ in range(4)
    ]
    outputs = [(torch.ones(3, 96), torch.ones(4, 32)) for _ in windows]
    exchange_predictions(group, outputs, windows, torch.ones(3, 96), torch.ones(4, 32))
    assert calls == [(owner, torch.float32) for owner in range(4) for _ in range(2)]


def test_wp_memory_admission_checks_all_devices_and_live_budget():
    import sys
    from copy import deepcopy

    research = (
        Path(__file__).resolve().parents[5] / "test/manual/minimax_h3_realtime/research"
    )
    sys.path.insert(0, str(research))
    from night_a3_memory import validate
    from night_a3_contract import digest

    recipe = dict(
        source_sha="source",
        manifest_sha256="model",
        devices=list(range(8)),
        tp=1,
        sp=4,
        wp=2,
        precision="BF16",
    )
    receipt = dict(
        contract=recipe,
        contract_sha256=digest(recipe),
        basis="observed_full_request",
        observed_required_free_bytes=[700] * 8,
        budget_review=dict(reviewer="operator", required_free_bytes=[800] * 8),
        ranks=[dict(rank=i, physical_device=i) for i in range(8)],
    )
    assert validate(receipt, "source", "model", list(range(8)), 1, 4, 2) == {
        i: 800 for i in range(8)
    }
    for mutation in ["source", "rank", "budget", "unreviewed"]:
        bad = deepcopy(receipt)
        if mutation == "source":
            bad["contract"]["source_sha"] = "other"
        elif mutation == "rank":
            bad["ranks"].pop()
        elif mutation == "unreviewed":
            bad["budget_review"] = None
        else:
            bad["budget_review"]["required_free_bytes"][7] = 699
        with pytest.raises(ValueError):
            validate(bad, "source", "model", list(range(8)), 1, 4, 2)


def test_wp_grouped_physical_counts():
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.windowing import (
        owned_windows,
    )

    for policy in ("PRLL", "PLRL"):
        counts = [
            sum(
                len(owned_windows({"P": 2, "R": 3, "L": 4}[kind], 2, owner))
                for kind in policy
            )
            for owner in range(2)
        ]
        assert counts == [7, 6]


@pytest.mark.parametrize("wp,expected", [("1", True), ("2", False), ("4", False)])
def test_warmup_cfg_transport_preserves_distilled_model(wp, expected, monkeypatch):
    from unittest.mock import MagicMock, patch
    from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
    from sglang.multimodal_gen.configs.task_type import ModelTaskType
    from sglang.multimodal_gen.runtime.warmup_request_builder import build_warmup_reqs

    args = MagicMock()
    args.warmup_mode = "request"
    args.warmup_steps = 4
    args.enable_cfg_parallel = True
    args.enable_torch_compile = False
    args.enable_breakable_cuda_graph = False
    args.is_arg_explicitly_set.return_value = False
    args.pipeline_config.task_type = ModelTaskType.T2I
    defaults = SamplingParams(guidance_scale=1.0, negative_prompt=None)
    monkeypatch.setenv("SGLANG_H3_WINDOW_PARALLEL", wp)
    with patch(
        "sglang.multimodal_gen.runtime.warmup_request_builder.get_model_sampling_defaults",
        return_value=defaults,
    ):
        req = build_warmup_reqs(args, warmup_resolutions=["512x512"])[0]
    assert req.do_classifier_free_guidance is expected
    if not expected:
        assert req.negative_prompt is None
