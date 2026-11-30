# SPDX-License-Identifier: Apache-2.0
"""Host-only regressions for immutable AV context and resumable scheduling."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.packed_sequence import (
    minimax_h3_packed_sequence,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.r5_planning import (
    step_specs,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.windowing import (
    prepare_windows,
    prediction_owners,
    exchange_predictions,
)


@pytest.mark.parametrize(
    "policy,counts",
    [
        ("LLLL", "2444"),
        ("LLLL", "2244"),
        ("LLLL", "2448"),
        ("LLLL", "4442"),
        ("LLLL", "1444"),
        ("LLLL", "4444"),
        ("PLLL", "4444"),
        ("PRLL", "4444"),
        ("PLRL", "4444"),
        ("PLLR", "4444"),
        ("PPLL", "4444"),
        ("GPLL", "4444"),
    ],
)
@pytest.mark.parametrize("halo,blend", [(".15", ".05"), (".25", ".05"), (".25", ".10")])
def test_same_sigma_av_predictions_and_absolute_positions(
    monkeypatch, policy, counts, halo, blend
):
    monkeypatch.setenv("SGLANG_H3_R5", "1")
    monkeypatch.setenv("H3_SP_SIZE", "1")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0")
    from sglang.multimodal_gen.runtime.distributed import parallel_state

    group = SimpleNamespace(world_size=1, ranks=[0], rank_in_group=0)
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: group)
    monkeypatch.setattr(parallel_state, "get_sp_group", lambda: group)
    monkeypatch.setattr(parallel_state, "get_ulysses_parallel_world_size", lambda: 1)
    monkeypatch.setattr(parallel_state, "get_ring_parallel_world_size", lambda: 1)
    packed = minimax_h3_packed_sequence(
        text_len=3,
        latent_t=107,
        latent_h=4,
        latent_w=4,
        audio_t=603,
        include_keyframe_cond=False,
    )
    env = dict(
        SGLANG_H3_WINDOW_COUNTS=counts,
        SGLANG_H3_VIDEO_HALO=halo,
        SGLANG_H3_VIDEO_BLEND=blend,
        SGLANG_H3_AUDIO_HALO=".25",
        SGLANG_H3_AUDIO_BLEND=".05",
    )
    specs = step_specs(env, policy, 4)
    video, audio = torch.randn(428, 96), torch.randn(1206, 32)
    sigmas = {name: [1.0, 0.7, 0.4, 0.15, 0.0] for name in ("video", "audio")}
    for step, spec in enumerate(specs):
        kwargs = {k: v for k, v in spec.items() if k not in ("kind", "count")}
        plan = prepare_windows(
            packed,
            packed["token_tags"],
            torch.zeros(3, 8),
            latent_shape=(107, 4, 4),
            audio_t=603,
            sigmas=sigmas,
            device=torch.device("cpu"),
            full_window=spec["count"] == 1,
            window_count=spec["count"],
            grouping=spec["kind"],
            anchors=True,
            cosine=True,
            **kwargs,
        )
        before_v, before_a = video.clone(), audio.clone()

        def forward(model, kwargs, step):
            positions = kwargs["img_position_ids"][0]
            vi, ai = (
                kwargs["img_pos_info"]["position_ids"],
                kwargs["audio_pos_info"]["position_ids"],
            )
            # Shared affine velocity is independent of local packing or context order.
            return kwargs["x"][0, vi] * 0.25 + positions[vi, :1] / 100, kwargs[
                "audio_x"
            ][0, ai] * 0.5 + positions[ai, :1] / 100

        v, a = plan.predict(forward, None, video, audio, step, None)
        positions = packed["img_position_ids"]
        torch.testing.assert_close(
            v, before_v * 0.25 + positions[packed["img_pos"], :1].float() / 100
        )
        torch.testing.assert_close(
            a, before_a * 0.5 + positions[packed["audio_pos"], :1].float() / 100
        )
        torch.testing.assert_close(video, before_v)
        torch.testing.assert_close(audio, before_a)
        # Exactly one shared update follows fusion for this step.
        video = before_v + v * 0.1
        audio = before_a + a * 0.1


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("active", [1, 2, 3, 4])
def test_idle_groups_follow_identical_collectives(monkeypatch, packed, active):
    monkeypatch.setenv("SGLANG_H3_PACKED_AV_EXCHANGE", str(int(packed)))
    windows = [
        SimpleNamespace(video=slice(0, 3), audio=torch.arange(4)) for _ in range(active)
    ]
    values = [
        (torch.full((3, 2), float(i)), torch.full((4, 2), float(i + 10)))
        for i in range(active)
    ]
    owners = prediction_owners([100 - i * 5 for i in range(active)], 4, "cost")
    expected_calls = [
        (owners[i], j) for i in range(active) for j in range(1 if packed else 2)
    ]
    for resident in range(4):
        calls = []

        def broadcast(tensor, src):
            i = len(calls) // (1 if packed else 2)
            which = len(calls) % (1 if packed else 2)
            calls.append((src, which))
            return (
                torch.cat([x.flatten() for x in values[i]])
                if packed
                else values[i][which]
            )

        group = SimpleNamespace(
            world_size=4, all_reduce=lambda x: x, broadcast=broadcast
        )
        output = exchange_predictions(
            group,
            [values[i] if owners[i] == resident else None for i in range(active)],
            windows,
            torch.empty(3, 2),
            torch.empty(4, 2),
            owners=owners,
        )
        assert calls == expected_calls
        for actual, expected in zip(output, values):
            for x, y in zip(actual, expected):
                torch.testing.assert_close(x, y)


def test_resume_never_duplicates_uncertain_engine(tmp_path, monkeypatch):
    research = (
        Path(__file__).resolve().parents[5] / "test/manual/minimax_h3_realtime/research"
    )
    monkeypatch.syspath_prepend(str(research))
    import r5_campaign

    state = dict(
        attempts={"case:measure": dict(status="running", output=str(tmp_path / "case"))}
    )
    with pytest.raises(RuntimeError, match="duplicate engine"):
        r5_campaign.attempt(
            state, tmp_path / "state.json", "case", "measure", {}, {}, tmp_path / "case"
        )
    (tmp_path / "case.status.json").write_text(
        json.dumps(dict(status="passed", recovery_healthy=True))
    )
    assert (
        r5_campaign.attempt(
            state, tmp_path / "state.json", "case", "measure", {}, {}, tmp_path / "case"
        )["status"]
        == "passed"
    )


def test_rejected_count_and_invalid_schedules():
    with pytest.raises(ValueError, match="rejected"):
        step_specs({"SGLANG_H3_WINDOW_COUNTS": "8888"}, "LLLL", 8)
    with pytest.raises(ValueError, match="four step"):
        step_specs({"SGLANG_H3_VIDEO_HALO": ".15,.25"}, "LLLL", 4)


@pytest.mark.parametrize(
    "tp,sp,wp",
    [(1, 8, 2), (8, 1, 2), (2, 4, 2), (4, 2, 2), (1, 4, 4), (4, 1, 4), (2, 2, 4)],
)
def test_actual_model_sharding_admission(monkeypatch, tp, sp, wp):
    from sglang.multimodal_gen.runtime.models.dits import minimax_h3 as model
    from sglang.multimodal_gen.configs.models.dits.minimax_h3 import (
        MiniMaxH3DiTArchConfig,
    )

    monkeypatch.setenv("SGLANG_H3_LASER_SP8_PAD_HEADS", "1")
    monkeypatch.setattr(model.current_platform, "is_npu", lambda: True)
    arch = MiniMaxH3DiTArchConfig()
    instance = model.MiniMaxH3DiTModel.__new__(model.MiniMaxH3DiTModel)
    instance._validate_tp_config(arch=arch, tp_size=tp)
    instance._validate_sequence_parallel_config(
        arch=arch, tp_size=tp, ulysses_size=sp, ring_size=1
    )
    assert tp * sp * wp == 16


def test_bounded_recovery_preserves_failed_attempt(tmp_path, monkeypatch):
    import time

    research = (
        Path(__file__).resolve().parents[5] / "test/manual/minimax_h3_realtime/research"
    )
    monkeypatch.syspath_prepend(str(research))
    import r5_campaign
    import night_a3_case

    monkeypatch.setattr(
        night_a3_case,
        "resolve",
        lambda *args, **kwargs: {"contract": {"fixture": "cpu-only"}},
    )
    calls = []

    def execute(result, context, output):
        calls.append(str(output))
        failed = len(calls) == 1
        output.parent.mkdir(parents=True, exist_ok=True)
        output.with_suffix(".status.json").write_text(
            json.dumps(
                dict(
                    status="failed" if failed else "passed",
                    recovery_healthy=True,
                    exit_code=2 if failed else 0,
                    contract=result["contract"],
                    output=str(output),
                )
            )
        )
        return 2 if failed else 0

    monkeypatch.setattr(r5_campaign, "subprocess_case", execute)
    state = dict(attempts={}, deadline_unix=time.time() + 100)
    output = tmp_path / "cpu-fixture"
    receipt = r5_campaign.attempt(
        state, tmp_path / "state.json", "case", "measure", {}, {}, output
    )
    assert calls == [str(output), str(output) + "-retry1"]
    assert receipt["status"] == "passed"
    assert state["attempts"]["case:measure"]["history"][0]["status"] == "failed"
    r5_campaign.attempt(
        state, tmp_path / "state.json", "case", "measure", {}, {}, output
    )
    assert len(calls) == 2


def test_timeout_receipt_never_retries(tmp_path, monkeypatch):
    research = (
        Path(__file__).resolve().parents[5] / "test/manual/minimax_h3_realtime/research"
    )
    monkeypatch.syspath_prepend(str(research))
    import r5_campaign

    output = tmp_path / "cpu-timeout"
    output.with_suffix(".status.json").write_text(
        json.dumps(
            dict(status="failed", recovery_healthy=True, timed_out=True, exit_code=124)
        )
    )
    state = dict(attempts={"case:measure": dict(output=str(output))})
    with pytest.raises(RuntimeError, match="Unsafe"):
        r5_campaign.attempt(
            state, tmp_path / "state.json", "case", "measure", {}, {}, output
        )


def test_candidate_selection_excludes_rejections_and_duplicate_contracts(
    tmp_path, monkeypatch
):
    research = (
        Path(__file__).resolve().parents[5] / "test/manual/minimax_h3_realtime/research"
    )
    monkeypatch.syspath_prepend(str(research))
    import r5_campaign
    from night_a3_contract import digest

    rows = []
    state = dict(cases={})
    for name, elapsed, contract, quality in [
        ("slow", 30, {"cpu": 1}, "pending"),
        ("duplicate", 31, {"cpu": 1}, "pending"),
        ("rejected", 20, {"cpu": 2}, "rejected"),
        ("fast", 25, {"cpu": 3}, "pending"),
    ]:
        geometry = {"cpu_fixture": True}
        rows.append(
            dict(
                output=name,
                contract=contract,
                median_e2e_s=elapsed,
                status="passed",
                diagnostic=False,
                performance_candidate=True,
                quality_status=quality,
                geometry=geometry,
                geometry_verified=True,
                geometry_sha256=digest(geometry),
            )
        )
        state["cases"][name] = dict(stage=1, output=name, contract=contract)
    monkeypatch.setattr(r5_campaign, "ledger", lambda context: rows)
    assert [x["output"] for x in r5_campaign.best(state, {}, [1], 3)] == [
        "fast",
        "slow",
    ]


@pytest.mark.parametrize("window,count", [(107, 4), (90, 5)])
def test_continuation_exact_av_frontier(window, count):
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.continuation import (
        plan_continuation_windows,
        _audio_t,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.time_request import (
        minimax_h3_video_latent_t,
    )

    plan = plan_continuation_windows(362, window, 22)
    assert len(plan) == count
    assert plan[0].start == 0 and plan[-1].stop == 362
    assert all(item.stop - item.start == window for item in plan)
    committed_v = committed_a = 0
    for item in plan:
        vt = minimax_h3_video_latent_t(item.stop - item.start)
        guide_v = minimax_h3_video_latent_t(item.overlap) if item.overlap else 0
        a0, a1 = _audio_t(item.start), _audio_t(item.stop)
        guide_a = _audio_t(item.start + item.overlap) - a0
        assert a0 + guide_a == committed_a
        committed_v += vt - guide_v
        committed_a += a1 - a0 - guide_a
    assert (committed_v, committed_a) == (107, 603)


def test_reduced_manifest_has_seventeen_slots(monkeypatch):
    research = (
        Path(__file__).resolve().parents[5] / "test/manual/minimax_h3_realtime/research"
    )
    monkeypatch.syspath_prepend(str(research))
    import r5_campaign

    manifest = json.loads((research / "r5_campaign.json").read_text())
    r5_campaign.validate_manifest(manifest)
    assert sum(len(manifest[f"stage{i}"]) for i in range(1, 5)) == 17
    assert len(manifest["stage1"]) == 6 and len(manifest["stage3"]) == 7
    assert [x["config"]["chunk_frames"] for x in manifest["stage2"]] == [107, 90]


def test_full_campaign_dependency_resolution_without_hardware(tmp_path, monkeypatch):
    research = (
        Path(__file__).resolve().parents[5] / "test/manual/minimax_h3_realtime/research"
    )
    monkeypatch.syspath_prepend(str(research))
    import r5_campaign
    import night_a3_run
    from night_a3_contract import digest

    manifest_path = research / "r5_campaign.json"
    ledger = tmp_path / "cpu-ledger.jsonl"
    ledger.write_text("")
    context = dict(
        devices=list(range(16)),
        ledger=str(ledger),
        campaign_admission=dict(
            approved_by="cpu-fixture",
            probe_topologies=["cpu-fixture"],
            memory_policy=dict(
                reviewer="cpu-fixture",
                headroom_bytes=1,
                justification="synthetic unit fixture, never used for device admission",
                startup_bounds_reviewed=True,
            ),
        ),
    )
    context_path = tmp_path / "context.json"
    context_path.write_text(json.dumps(context))
    monkeypatch.setattr(night_a3_run, "lease", lambda *args: None)
    monkeypatch.setattr(r5_campaign, "report", lambda *args: None)
    calls = []

    def candidate(state, state_path, name, stage, cfg, context):
        calls.append(name)
        contract = {key: value for key, value in cfg.items() if key != "repeats"}
        state["cases"][name] = dict(
            stage=stage, config=cfg, contract=contract, status="passed", output=name
        )
        geometry = {"cpu_fixture": True}
        row = dict(
            output=name,
            contract=contract,
            median_e2e_s=30 + len(calls) / 100,
            status="passed",
            performance_candidate=True,
            diagnostic=False,
            quality_status="pending",
            geometry=geometry,
            geometry_verified=True,
            geometry_sha256=digest(geometry),
        )
        with ledger.open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        r5_campaign.atomic(state_path, state)

    monkeypatch.setattr(r5_campaign, "candidate", candidate)
    state_path = tmp_path / "state.json"
    r5_campaign.execute(manifest_path, context_path, state_path)
    state = json.loads(state_path.read_text())
    assert state["complete"]
    assert "C4" in calls and "C5" in calls
    assert "INT8" not in state["cases"]
    assert "PRLL_WP2" in calls and "PRLL_WP4" in calls
    assert state["topology_winners"]["WP2"][0]["config"]["wp"] == 2
    assert state["topology_winners"]["WP4"][0]["config"]["wp"] == 4
    assert state["cases"]["PLLR"]["config"]["wp"] == 2
    assert state["cases"]["V2444"]["config"]["wp"] == 2
    assert state["cases"]["V2444"]["config"]["counts"] == "2444"
    assert len([x for x in calls if x.startswith("REPEAT-")]) == 3
    assert len([x for x in calls if not x.startswith("REPEAT-")]) <= 17
    before = calls.copy()
    r5_campaign.execute(manifest_path, context_path, state_path)
    assert calls == before


def test_missing_family_falls_back_without_becoming_prll(monkeypatch):
    research = (
        Path(__file__).resolve().parents[5] / "test/manual/minimax_h3_realtime/research"
    )
    monkeypatch.syspath_prepend(str(research))
    import r5_campaign

    parent = dict(config=dict(tp=1, sp=8, wp=2, policy="LLLL", windows=4))
    monkeypatch.setattr(
        r5_campaign,
        "best",
        lambda *args, **kwargs: (
            [] if kwargs.get("wp") == 4 or kwargs.get("names") == set() else [parent]
        ),
    )
    cfg = r5_campaign.select_quality(
        dict(_selector="wp4", _overrides=dict(policy="PRLL"), _fallback="1444"),
        dict(cases={}),
        {},
    )
    assert cfg["counts"] == "1444" and cfg["policy"] == "LLLL"
    assert (
        r5_campaign.select_quality(
            dict(_selector="prll", _overrides=dict(policy="PLLR")),
            dict(cases={"PRLL_WP4": dict(config=cfg)}),
            {},
        )
        is None
    )
