# SPDX-License-Identifier: Apache-2.0
"""Host contract and failure-path checks; no NPU runtime or model loading."""

from copy import deepcopy
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def campaign(monkeypatch, tmp_path):
    research = (
        Path(__file__).resolve().parents[5] / "test/manual/minimax_h3_realtime/research"
    )
    monkeypatch.syspath_prepend(str(research))
    spec = importlib.util.spec_from_file_location(
        "night_review_case", research / "night_a3_case.py"
    )
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    identity = importlib.import_module("night_a3_contract")
    manifest = dict(family="flashgen4", decoder=dict(kind="lightvae"))
    model = tmp_path / "manifest.json"
    model.write_text(json.dumps(manifest))
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text(
        json.dumps(dict(request_id="original", prompt="CPU test prompt")) + "\n"
    )
    context = dict(
        source_sha="a" * 40,
        devices=list(range(8)),
        soc="Ascend910_9391",
        manifest=str(model),
        manifest_sha256=identity.digest(manifest),
        checkpoint_receipt=str(tmp_path / "receipt.json"),
        ledger=str(ledger),
        prompt_request_id="original",
        prompt_sha256=hashlib.sha256(b"CPU test prompt").hexdigest(),
    )
    monkeypatch.setattr(
        adapter, "git", lambda *args: "a" * 40 if args == ("rev-parse", "HEAD") else ""
    )
    import checkpoint_contract

    monkeypatch.setattr(checkpoint_contract, "validate", lambda _: None)
    monkeypatch.setattr(
        adapter.subprocess, "check_output", lambda *args, **kwargs: "verified fixture"
    )
    return adapter, identity, context, tmp_path


def candidate(campaign):
    adapter, identity, context, root = campaign
    resolved = adapter.resolve("B03", context, root / "base")
    geometry = dict(
        plans={
            "0": dict(
                context_ranges=[
                    [0, 37, 0, 200],
                    [35, 73, 190, 410],
                    [71, 107, 400, 603],
                ]
            )
        }
    )
    row = dict(
        output=str(root / "candidate-run"),
        case_id="B03",
        contract=resolved["contract"],
        geometry=geometry,
        geometry_verified=True,
        geometry_sha256=identity.digest(geometry),
        performance_candidate=True,
        status="passed",
        diagnostic=False,
        quality_status="pending",
        median_e2e_s=3.0,
        media_sha256={"sample-1.mp4": "b" * 64},
    )
    with Path(context["ledger"]).open("a") as stream:
        stream.write(json.dumps(row) + "\n")
    return row


def test_pending_quality_can_select_performance_but_cannot_promote(campaign):
    row = candidate(campaign)
    adapter, identity, context, root = campaign
    result = adapter.resolve("O05", context, root / "sweep")
    assert result["resolved"]["windows"] == "3"
    assert result["quality_status"] == "pending"
    assert not identity.quality_accepted(row)
    row["quality_status"] = "accepted"
    assert not identity.quality_accepted(row)
    row["quality_review"] = dict(
        decision="accepted",
        reviewer="human reviewer",
        contract_sha256=identity.digest(row["contract"]),
        geometry_sha256=row["geometry_sha256"],
        media_sha256=row["media_sha256"],
    )
    assert identity.quality_accepted(row)


@pytest.mark.parametrize(
    "field",
    [
        "overlap",
        "seam",
        "scheduler",
        "backend",
        "adaln",
        "runtime",
        "precision",
        "actual_geometry",
    ],
)
def test_q0_rejects_changed_runtime_or_geometry(campaign, field):
    row = candidate(campaign)
    _, identity, _, _ = campaign
    expected = dict(row["contract"], precision="Q2_W8A8")
    reference = dict(
        night_contract=deepcopy(row["contract"]),
        night_geometry=deepcopy(row["geometry"]),
        night_geometry_sha256=row["geometry_sha256"],
    )
    identity.require_reference(reference, expected, row["geometry"])
    if field == "overlap":
        reference["night_contract"]["geometry"]["overlap"] = 0.15
    elif field == "seam":
        reference["night_contract"]["geometry"]["seam"] = "fixed"
    elif field == "scheduler":
        reference["night_contract"]["scheduler"]["video_shift"] = 3
    elif field == "backend":
        reference["night_contract"]["backend"] = "fa"
    elif field == "adaln":
        reference["night_contract"]["runtime"]["H3_ADALN_ONLINE"] = "true"
    elif field == "runtime":
        reference["night_contract"]["runtime"][
            "SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS"
        ] = "0"
    elif field == "precision":
        reference["night_contract"]["precision"] = "Q2_W8A8"
    else:
        reference["night_geometry"]["plans"]["0"]["context_ranges"][0][1] = 38
    with pytest.raises(ValueError, match="exact BF16"):
        identity.require_reference(reference, expected, row["geometry"])


def test_adaln_controls_change_only_online_setting(campaign):
    adapter, _, context, root = campaign
    for count in (3, 4):
        off = adapter.resolve(f"A{count}OFF", context, root / f"off-{count}")[
            "contract"
        ]
        on = adapter.resolve(f"A{count}ON", context, root / f"on-{count}")["contract"]
        normalized = deepcopy(on)
        normalized["runtime"]["H3_ADALN_ONLINE"] = "false"
        assert normalized == off
        assert on["runtime"]["SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS"] == "2"
        assert on["runtime"]["SGLANG_H3_NPU_ADALN_MEMO"] == "0"


def test_tile_batch_requires_real_effective_local_count(campaign):
    row = candidate(campaign)
    adapter, _, context, root = campaign
    path = root / "tiles.json"
    receipt = dict(
        contract=row["contract"],
        basis="all_rank_runtime_ownership",
        ranks=list(range(8)),
        active_local_tile_counts=[3] * 8,
    )
    path.write_text(json.dumps(receipt))
    context["tile_receipt"] = str(path)
    with pytest.raises(ValueError, match="effective local"):
        adapter.resolve("T04", context, root / "tiles4")
    receipt["active_local_tile_counts"] = [4] * 8
    path.write_text(json.dumps(receipt))
    actual = adapter.resolve("T04", context, root / "tiles4")
    assert actual["env"]["SGLANG_H3_NIGHT_TILE_BATCH"] == "4"
    with pytest.raises(ValueError, match="effective local"):
        adapter.resolve("T08", context, root / "tiles8")


def test_unreviewed_memory_probe_is_not_admission(campaign):
    row = candidate(campaign)
    _, identity, context, _ = campaign
    from night_a3_run import admit

    receipt = dict(
        contract=row["contract"],
        contract_sha256=identity.digest(row["contract"]),
        basis="observed_full_request",
        observed_required_free_bytes=[100] * 8,
        budget_review=None,
        ranks=[dict(rank=i, physical_device=i) for i in range(8)],
    )
    result = dict(contract=row["contract"], memory_probe=False)
    context["memory_preflight"] = receipt
    states = [dict(free_bytes=1000)] * 8
    with pytest.raises(ValueError, match="reviewed exact-contract"):
        admit(result, context, states)
    receipt["budget_review"] = dict(reviewer="operator", required_free_bytes=[150] * 8)
    admit(result, context, states)
    receipt["budget_review"]["required_free_bytes"][7] = 1001
    with pytest.raises(ValueError, match="exceed live"):
        admit(result, context, states)


def test_timeout_terminates_owned_launcher_before_kill(campaign, monkeypatch):
    from night_a3_run import stop_launcher

    calls = []
    monkeypatch.setattr(os, "killpg", lambda pid, sig: calls.append((pid, sig)))
    process = SimpleNamespace(
        pid=123,
        poll=lambda: None,
        wait=Mock(side_effect=[subprocess.TimeoutExpired("fixture", 35), 0]),
    )
    stop_launcher(process)
    assert calls == [(123, signal.SIGTERM), (123, signal.SIGKILL)]
    assert process.wait.call_args_list[-1].kwargs == dict(timeout=5)


def test_reused_pid_is_never_killed(campaign, monkeypatch):
    from night_a3_run import cleanup_owned_server

    _, _, _, root = campaign
    (root / "owned-server.json").write_text(
        json.dumps(dict(pid=os.getpid(), start_ticks="wrong"))
    )
    kill = Mock()
    monkeypatch.setattr(os, "killpg", kill)
    assert not cleanup_owned_server(root)
    kill.assert_not_called()


def test_queue_recovers_once_and_stops_after_fatal(campaign, monkeypatch):
    import night_a3_queue as queue

    _, _, _, root = campaign
    items = [
        dict(
            checkout=str(root),
            case=f"case-{i}",
            context="fixture.json",
            output=str(root / f"out-{i}"),
        )
        for i in range(2)
    ]
    for item in items:
        Path(item["output"]).with_suffix(".status.json").write_text(
            json.dumps(dict(status="passed", recovery_healthy=True))
        )
    plan = dict(
        deadline_seconds=300,
        cases=items,
        recovery=dict(
            checkout=str(root),
            case="B03",
            context="fixture.json",
            output_root=str(root),
        ),
    )
    calls = []
    responses = iter([2, 0, 0])
    monkeypatch.setattr(
        queue, "bounded", lambda argv, timeout: (calls.append(argv), next(responses))[1]
    )
    queue._execute(plan, True)
    assert len(calls) == 3 and "B03" in calls[1]
    assert "recovery-1" in " ".join(calls[1])
    calls.clear()
    monkeypatch.setattr(
        queue, "bounded", lambda argv, timeout: (calls.append(argv), 124)[1]
    )
    with pytest.raises(RuntimeError, match="queue stopped"):
        queue._execute(plan, True)
    assert len(calls) == 1


def test_queue_halts_on_missing_completion_after_job_start(campaign, monkeypatch):
    import night_a3_queue as queue

    _, _, _, root = campaign
    output = root / "started"
    output.with_suffix(".launch.json").write_text("{}")
    plan = dict(
        deadline_seconds=60,
        cases=[
            dict(checkout=str(root), case="B03", context="fixture", output=str(output))
        ],
    )
    monkeypatch.setattr(queue, "bounded", lambda *args: 2)
    with pytest.raises(RuntimeError, match="lost its completion"):
        queue._execute(plan, True)


def test_fresh_ports_include_broker_pair(campaign):
    from night_a3_run import fresh_ports

    try:
        port, master = fresh_ports()
    except PermissionError:
        pytest.skip(
            "Host sandbox prohibits local socket binds; launcher bind checks remain enabled"
        )
    assert port > 0 and master > 0 and master not in (port, port + 1)


def test_completion_requires_all_rank_geometry_and_execution(campaign, monkeypatch):
    import night_a3_results as results

    row = candidate(campaign)
    adapter, _, context, root = campaign
    result = adapter.resolve("B03", context, root / "run")
    output = root / "artifacts"
    output.mkdir()
    samples = [
        dict(response=dict(id="warm"), warmup=True, e2e_s=3.0),
        dict(response=dict(id="measured"), warmup=False, e2e_s=2.0),
    ]
    (output / "samples.jsonl").write_text(
        "\n".join(json.dumps(value) for value in samples)
    )
    lines = []
    for index, sample in enumerate(samples):
        (output / f"sample-{index}.mp4").write_bytes(b"CPU fixture, ffprobe mocked")
        for rank in range(8):
            (output / f"geometry-{index}-rank-{rank}.json").write_text(
                json.dumps(
                    dict(
                        request_id=sample["response"]["id"],
                        rank=rank,
                        geometry=row["geometry"],
                    )
                )
            )
            lines.append(
                f"H3 denoise execution request={sample['response']['id']} rank={rank} scheduler_updates=4 dit_evaluations=12"
            )
    (output / "server.log").write_text("\n".join(lines))
    monkeypatch.setattr(
        results.subprocess, "check_output", lambda *args, **kwargs: "32000\n"
    )
    actual = results.finalize(result, output, [])
    assert actual["performance_candidate"] and actual["quality_status"] == "pending"
    assert len(actual["media_sha256"]) == 2
    (output / "geometry-1-rank-7.json").unlink()
    with pytest.raises(ValueError, match="all-rank geometry"):
        results.finalize(result, output, [])


def test_missing_owned_pid_after_server_start_is_not_healthy(campaign):
    from night_a3_run import cleanup_owned_server

    _, _, _, root = campaign
    (root / "server-starting").touch()
    assert not cleanup_owned_server(root)


def test_wp6_four_groups_keep_exact_unequal_ownership(campaign):
    adapter, _, context, root = campaign
    features = adapter.load(adapter.HERE / "night_a3_features.json")
    if "P46" not in features["cases"]:
        return
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.windowing import (
        owned_windows,
    )

    resolved = adapter.resolve("P46", context, root / "wp6")
    assert resolved["contract"]["wp"] == 4 and resolved["contract"]["sp"] == 2
    assert [len(owned_windows(6, 4, owner)) for owner in range(4)] == [2, 2, 1, 1]
    assert sorted(
        window for owner in range(4) for window in owned_windows(6, 4, owner)
    ) == list(range(6))


def test_later_human_rejection_supersedes_pending_candidate(campaign):
    row = candidate(campaign)
    adapter, _, context, root = campaign
    row["quality_status"] = "rejected"
    with Path(context["ledger"]).open("a") as stream:
        stream.write(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="No exact performance candidate"):
        adapter.resolve("O05", context, root / "must-not-select-rejected")


def test_legacy_prompt_rows_remain_readable_but_cannot_select(campaign):
    _, identity, _, _ = campaign
    legacy = dict(
        request_id="phase8",
        prompt="original",
        output="/legacy/output",
        quality_status="pending",
    )
    assert identity.latest_records([legacy]) == [legacy]
    row = candidate(campaign)
    partial = dict(output=row["output"], quality_status="rejected")
    with pytest.raises(ValueError, match="complete matching run"):
        identity.latest_records([row, partial])


def test_manifest_and_launch_share_isolated_research_environment(campaign, monkeypatch):
    adapter, _, context, root = campaign
    monkeypatch.setenv("H3_MODEL", "stale checkpoint")
    monkeypatch.setenv("SGLANG_H3_A5_STACK", "1")
    monkeypatch.setenv("CANN_REVIEW_FIXTURE", "platform setting")
    seen = []
    monkeypatch.setattr(
        adapter.subprocess,
        "check_output",
        lambda *args, **kwargs: seen.append(kwargs["env"]) or "verified fixture",
    )
    result = adapter.resolve("B03", context, root / "isolated")
    assert "H3_MODEL" not in seen[0] and "SGLANG_H3_A5_STACK" not in seen[0]
    assert (
        "H3_MODEL" not in result["runtime"]
        and "SGLANG_H3_A5_STACK" not in result["runtime"]
    )
    assert seen[0]["CANN_REVIEW_FIXTURE"] == result["runtime"]["CANN_REVIEW_FIXTURE"]


def test_protected_int8_can_collect_its_own_memory_receipt(campaign):
    row = candidate(campaign)
    adapter, _, context, root = campaign
    if "Q02" not in adapter.load(adapter.HERE / "night_a3_features.json")["cases"]:
        return
    projections = ["mlp.fc1", "mlp.fc2", "attn.qkv_proj", "attn.out_proj"]
    layers = {
        f"blocks.{block}.{projection}": dict(precision="bfloat16")
        for block in range(10)
        for projection in projections
    }
    paths = []
    for rank in range(8):
        reference = dict(
            rank=rank,
            method="bf16",
            source_sha=context["source_sha"],
            checkpoint_manifest_sha256=context["manifest_sha256"],
            placement="0,1,2,3,4,5,6,7:TP1:SP8:Ulysses8:Ring1:laser_attn:pin=true:pad=1",
            layers=layers,
            night_contract=row["contract"],
            night_geometry=row["geometry"],
            night_geometry_sha256=row["geometry_sha256"],
        )
        path = root / f"q0-{rank}.json"
        path.write_text(json.dumps(reference))
        paths.append(str(path))
    context["q0_maps"] = paths
    result = adapter.resolve("Q02", context, root / "int8-memory", memory_probe=True)
    assert result["memory_probe"] and result["contract"]["precision"] == "Q2_W8A8"
    assert result["env"]["H3_QUANT_CASE"] == "Q2"
    assert result["expected_geometry"] == row["geometry"]
