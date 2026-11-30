# SPDX-License-Identifier: Apache-2.0
"""One detached, durable campaign; explicit --run is required for hardware."""

import argparse
from contextlib import ExitStack
import copy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from night_a3_contract import digest, latest_records, performance_candidate

HERE = Path(__file__).resolve().parent


def load(path):
    return json.loads(Path(path).read_text())


def atomic(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def ledger(context):
    rows = []
    for name in [*context.get("reuse_ledgers", []), context["ledger"]]:
        rows.extend(
            json.loads(line)
            for line in Path(name).read_text().splitlines()
            if line.strip()
        )
    return latest_records(rows)


def best(state, context, stages, limit=1, wp=None, names=None):
    rows = {row.get("output"): row for row in ledger(context)}
    candidates = []
    for name, entry in state["cases"].items():
        row = rows.get(entry.get("output"))
        if (
            entry["stage"] in stages
            and (wp is None or entry["config"].get("wp") == wp)
            and (names is None or name in names)
            and row
            and performance_candidate(row, entry.get("contract"))
        ):
            candidates.append((row["median_e2e_s"], name, entry))
    selected, seen = [], set()
    for _, _, entry in sorted(candidates):
        key = digest(entry["contract"])
        if key not in seen:
            selected.append(entry)
            seen.add(key)
        if len(selected) == limit:
            break
    return selected


def validate_memory_policy(policy):
    headroom = policy.get("headroom_bytes")
    if (
        not policy.get("reviewer")
        or not policy.get("justification")
        or policy.get("startup_bounds_reviewed") is not True
        or type(headroom) is not int
        or headroom <= 0
    ):
        raise ValueError(
            "Require an operator-approved measured-memory review policy with startup bounds and explicit headroom"
        )


def comparable_c4(row, recipe, context):
    original = row.get("contract", {})
    proof = next(
        (
            item
            for item in context.get("source_equivalence", [])
            if item.get("case") == "C4"
            and item.get("from_sha") == original.get("source_sha")
            and item.get("to_sha") == recipe.get("source_sha")
            and item.get("reviewer")
            and item.get("justification")
        ),
        None,
    )
    expected = dict(recipe, source_sha=original.get("source_sha"))
    if not proof or not performance_candidate(row, expected):
        return False
    # Reuse the old observation with its original source identity, never relabel it.
    import hashlib

    root = Path(row["output"])
    if not row.get("media_sha256"):
        return False
    for name, checksum in row["media_sha256"].items():
        path = root / name
        if Path(name).name != name or not path.is_file():
            return False
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != checksum:
                return False
    return True


def validate_manifest(manifest):
    limits = [6, 2, 7, 2]
    allowed = {(1, 8, 2), (8, 1, 2), (2, 4, 2), (1, 4, 4), (4, 1, 4), (2, 2, 4)}
    if any(
        tuple(item["config"][key] for key in ("tp", "sp", "wp")) not in allowed
        for item in manifest["stage1"]
    ):
        raise ValueError("Topology is outside the final reduced campaign")
    ids = [item["id"] for stage in range(1, 5) for item in manifest[f"stage{stage}"]]
    if (
        manifest.get("max_new_configurations") != 17
        or len(ids) > 17
        or len(set(ids)) != len(ids)
        or any(len(manifest[f"stage{i + 1}"]) > cap for i, cap in enumerate(limits))
    ):
        raise ValueError(
            "Final campaign allows at most 17 configurations in the fixed stage bounds"
        )


def review_memory(receipt, policy):
    validate_memory_policy(policy)
    observed = receipt["observed_required_free_bytes"]
    if len(observed) != 16 or any(type(x) is not int or x <= 0 for x in observed):
        raise ValueError("Invalid observed memory receipt")
    headroom = policy["headroom_bytes"]
    receipt = copy.deepcopy(receipt)
    receipt["budget_review"] = dict(
        reviewer=policy["reviewer"],
        justification=policy["justification"],
        policy="observed lower bound plus operator-approved headroom; startup bounds reviewed",
        required_free_bytes=[x + headroom for x in observed],
    )
    return receipt


def resolve_config(cfg, context, output, memory_probe=False):
    from night_a3_case import resolve

    context = copy.deepcopy(context)
    if cfg.get("kind") == "continuation":
        case = "C04" if cfg["chunk_frames"] == 107 else "C05"
        if (
            cfg["chunk_frames"] not in (90, 107)
            or cfg.get("wp") != 1
            or cfg.get("guide_frames") != 22
        ):
            raise ValueError("Only C4/C5 with 22-frame guides and WP1 are supported")
        context.pop("r5", None)
        context["campaign_continuation"] = cfg
        context["topology"] = {case: {key: cfg[key] for key in ("tp", "sp", "wp")}}
    else:
        case = "R5"
        context["r5"] = cfg
        context["topology"] = {}
    return resolve(case, context, output, memory_probe=memory_probe), context


def subprocess_case(result, context, output):
    from night_a3_run import run

    return run(result, context, output)


def attempt(state, state_path, name, phase, cfg, context, output, memory_probe=False):
    key = name + ":" + phase
    attempts = state.setdefault("attempts", {})
    base_output = Path(output)
    history = []
    if key in attempts:
        previous = attempts[key]
        if previous.get("base_output", previous["output"]) != str(base_output):
            raise ValueError("Attempt output identity changed")
        output = Path(previous["output"])
        status_path = output.with_suffix(".status.json")
        if not status_path.exists():
            raise RuntimeError(
                "Incomplete attempt retained; no automatic duplicate engine"
            )
        status = load(status_path)
        if status.get("status") == "passed" and status.get("recovery_healthy"):
            if (
                previous.get("contract") is not None
                and status.get("contract") != previous["contract"]
            ):
                raise ValueError("Completion receipt contract changed")
            previous["status"] = "passed"
            atomic(state_path, state)
            return status
        log = output / "server.log"
        text = log.read_text(errors="replace").lower() if log.exists() else ""
        critical = any(
            token in text
            for token in (
                "out of memory",
                "aicore error",
                "aivec error",
                "hccl error",
                "collective timeout",
                "timed out",
                "err00100",
                "core dumped",
            )
        )
        if (
            not status.get("recovery_healthy")
            or status.get("timed_out")
            or status.get("exit_code") in (97, 124)
            or critical
            or previous.get("history")
        ):
            raise RuntimeError(
                "Unsafe or exhausted recovery; campaign halted for operator inspection"
            )
        history = [dict(previous)]
        output = Path(str(base_output) + "-retry1")
    status_path = Path(output).with_suffix(".status.json")
    ctx = copy.deepcopy(context)
    ctx["memory_preflight"] = ctx.get("memory_preflight", "PENDING_MEMORY_PREFLIGHT")
    ctx["case_timeout_s"] = min(
        int(ctx.get("case_timeout_s", 3600)), int(state["deadline_unix"] - time.time())
    )
    if ctx["case_timeout_s"] <= 0:
        raise RuntimeError("Durable campaign deadline reached")
    result, ctx = resolve_config(cfg, ctx, output, memory_probe=memory_probe)
    if memory_probe:
        ctx["probe_admission"] = dict(
            contract_sha256=digest(result["contract"]),
            devices=ctx["devices"],
            approved_by=context["campaign_admission"]["approved_by"],
        )
    attempts[key] = dict(
        status="running",
        output=str(output),
        base_output=str(base_output),
        history=history,
        contract=result["contract"],
    )
    atomic(state_path, state)
    rc = subprocess_case(result, ctx, output)
    if rc or not status_path.exists():
        attempts[key]["status"] = "failed"
        atomic(state_path, state)
        if status_path.exists() and not history:
            return attempt(
                state, state_path, name, phase, cfg, context, base_output, memory_probe
            )
        raise RuntimeError(f"{name}/{phase} failed ({rc}); bounded recovery exhausted")
    status = load(status_path)
    if status.get("status") != "passed" or not status.get("recovery_healthy"):
        raise RuntimeError("Missing healthy completion receipt")
    attempts[key]["status"] = "passed"
    atomic(state_path, state)
    return status


def candidate(state, state_path, name, stage, cfg, context):
    root = state_path.parent
    entry = state["cases"].setdefault(
        name, dict(stage=stage, config=cfg, status="pending")
    )
    if entry["config"] != cfg:
        raise ValueError("Resolved candidate changed on resume")
    if entry["status"] in ("passed", "reused", "skipped"):
        return
    ctx = copy.deepcopy(context)
    ctx.update(memory_preflight="PENDING_MEMORY_PREFLIGHT")
    # Tile admission comes from the exact BF16 TileBatch2 parent, never a guess.
    if cfg.get("tile_batch", 2) != 2:
        control = dict(cfg, tile_batch=2)
        parent = next(
            (
                x
                for x in state["cases"].values()
                if x["config"] == control and x.get("output")
            ),
            None,
        )
        tile = Path(parent["output"]) / "tile-receipt.json" if parent else None
        if not tile or not tile.exists():
            entry.update(
                status="skipped", blocker="No matched runtime tile ownership receipt"
            )
            atomic(state_path, state)
            return
        ctx["tile_receipt"] = str(tile)
    output = root / "cases" / name
    try:
        resolved, ctx = resolve_config(cfg, ctx, output)
    except (ValueError, KeyError) as error:
        if "TileBatch" not in str(error) and "Tile batching" not in str(error):
            raise
        entry.update(status="skipped", blocker=str(error))
        atomic(state_path, state)
        return
    recipe = resolved["contract"]
    entry["contract"] = recipe
    rows = ledger(context)
    rejected = [
        row
        for row in rows
        if row.get("contract") == recipe and row.get("quality_status") == "rejected"
    ]
    if rejected:
        entry.update(status="skipped", blocker="Exact-contract quality rejection")
        atomic(state_path, state)
        return
    prior = [row for row in rows if performance_candidate(row, recipe)]
    if name == "C4" and not prior:
        prior = [row for row in rows if comparable_c4(row, recipe, context)]
    if prior and cfg.get("repeats", 1) == 1:
        row = min(prior, key=lambda x: x["median_e2e_s"])
        entry.update(status="reused", output=row["output"], contract=row["contract"])
        if row["contract"] != recipe:
            entry.update(
                requested_contract=recipe,
                comparability="operator-reviewed C4 source equivalence; original observation and source retained",
            )
        atomic(state_path, state)
        return
    admission = context["campaign_admission"]
    topology = f"TP{cfg['tp']}/SP{cfg['sp']}/WP{cfg['wp']}"
    if topology not in admission["probe_topologies"]:
        entry.update(
            status="skipped",
            blocker="Topology not authorized for bounded memory probing",
        )
        atomic(state_path, state)
        return
    memory_dir = root / "memory"
    memory_dir.mkdir(exist_ok=True)
    memory_path = memory_dir / (digest(recipe) + ".json")
    if not memory_path.exists():
        probe_status = attempt(
            state,
            state_path,
            name,
            "probe",
            dict(cfg, repeats=1),
            ctx,
            root / "cases" / (name + "-probe"),
            True,
        )
        receipt = load(Path(probe_status["output"]) / "memory-admission.json")
        atomic(memory_path, review_memory(receipt, admission["memory_policy"]))
    ctx["memory_preflight"] = str(memory_path)
    entry["memory_admission"] = str(memory_path)
    status = attempt(state, state_path, name, "measure", cfg, ctx, output)
    if status.get("contract") != recipe:
        raise ValueError("Completion contract changed")
    entry.update(status="passed", output=status["output"])
    atomic(state_path, state)


def stage_cases(manifest, state, context, stage):
    defaults = manifest["defaults"]
    if stage == 1:
        return [
            (item["id"], dict(defaults, **item["config"]))
            for item in manifest["stage1"]
        ]
    if stage == 2:
        return [(item["id"], item["config"]) for item in manifest["stage2"]]
    if stage == 3:
        return [
            (
                item["id"],
                dict(
                    _selector=item["selector"],
                    _overrides=item["config"],
                    _fallback=item.get("fallback"),
                ),
            )
            for item in manifest["stage3"]
        ]
    winners = best(state, context, [1, 2, 3])
    if not winners:
        return []
    if stage in (3, 4):
        return [
            (item["id"], dict(winners[0]["config"], **item["config"]))
            for item in manifest[f"stage{stage}"]
            if not item.get("unsupported") and item["id"] != "COMBINED"
        ]
    return [
        (f"REPEAT-F{i + 1}", dict(entry["config"], repeats=3))
        for i, entry in enumerate(best(state, context, [1, 2, 3, 4], 3))
    ]


def select_quality(spec, state, context):
    selector = spec["_selector"]
    if selector in ("wp2", "wp4"):
        winners = best(state, context, [1], wp=int(selector[-1]))
    elif selector == "prll":
        names = {
            name
            for name in ("PRLL_WP2", "PRLL_WP4")
            if state["cases"].get(name, {}).get("config", {}).get("policy") == "PRLL"
        }
        winners = best(state, context, [3], names=names)
    elif selector == "topology":
        winners = best(state, context, [1])
    else:
        raise ValueError("Unknown quality candidate selector")
    if winners:
        return dict(winners[0]["config"], **spec["_overrides"])
    if spec.get("_fallback") == "1444":
        winners = best(state, context, [1])
        if winners:
            return dict(winners[0]["config"], policy="LLLL", counts="1444")
    return None


def execute(manifest_path, context_path, state_path):
    from night_a3_run import lease

    context = load(context_path)
    manifest = load(manifest_path)
    validate_manifest(manifest)
    if len(context["devices"]) != 16 or len(set(context["devices"])) != 16:
        raise ValueError("Campaign requires exactly sixteen distinct A3 devices")
    admission = context["campaign_admission"]
    if not admission.get("approved_by") or not admission.get("probe_topologies"):
        raise ValueError("Operator campaign admission is missing")
    validate_memory_policy(admission["memory_policy"])
    identity = digest(dict(manifest=manifest, context=context))
    state_path.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        lease(stack, "h3-r5-campaign.lock")
        lease(stack, "h3-night-a3-queue.lock")
        state = (
            load(state_path)
            if state_path.exists()
            else dict(
                version=1,
                identity=identity,
                cases={},
                attempts={},
                stages={},
                deadline_unix=time.time() + int(manifest["deadline_seconds"]),
            )
        )
        if state["identity"] != identity:
            raise ValueError(
                "Manifest/context changed; preserve original campaign state"
            )
        atomic(state_path, state)
        if not 1 <= int(manifest["deadline_seconds"]) <= 43200:
            raise ValueError("Campaign deadline must be 1..43200 seconds")
        if state.get("complete"):
            report(state_path, context)
            return
        for stage in range(1, 6):
            key = str(stage)
            if stage == 5:
                acceleration = best(state, context, [4])
                quality = [
                    entry
                    for entry in best(state, context, [1, 2, 3], 17)
                    if acceleration
                    and all(
                        entry["config"].get(k) == acceleration[0]["config"].get(k)
                        for k in ("kind", "tp", "sp", "wp")
                    )
                ]
                if (
                    quality
                    and acceleration
                    and all(
                        quality[0]["config"].get(k) == acceleration[0]["config"].get(k)
                        for k in ("kind", "tp", "sp", "wp")
                    )
                ):
                    cfg = dict(
                        quality[0]["config"],
                        tile_batch=acceleration[0]["config"].get("tile_batch", 2),
                    )
                    candidate(state, state_path, "COMBINED", 4, cfg, context)
                else:
                    state["cases"].setdefault(
                        "COMBINED",
                        dict(
                            stage=4,
                            config={},
                            status="skipped",
                            blocker="No compatible quality/tuning winners",
                        ),
                    )
                    atomic(state_path, state)
            if key not in state["stages"]:
                cases = stage_cases(manifest, state, context, stage)
                if len(cases) > manifest["stage_limits"][stage - 1]:
                    raise ValueError("Stage exceeds campaign bound")
                state["stages"][key] = cases
                atomic(state_path, state)
            for name, cfg in state["stages"][key]:
                if time.time() >= state["deadline_unix"]:
                    raise RuntimeError(
                        "Campaign deadline reached; durable progress retained"
                    )
                if "_selector" in cfg:
                    previous = state["cases"].get(name)
                    if previous and previous.get("status") in (
                        "passed",
                        "reused",
                        "skipped",
                    ):
                        continue
                    cfg = (
                        previous["config"]
                        if previous
                        else select_quality(cfg, state, context)
                    )
                    if cfg is None:
                        state["cases"][name] = dict(
                            stage=stage,
                            config={},
                            status="skipped",
                            blocker="Required feasible topology or completed PRLL candidate unavailable",
                        )
                        atomic(state_path, state)
                        continue
                candidate(state, state_path, name, stage, cfg, context)
                report(state_path, context)
            if stage == 1:
                state["topology_winners"] = {
                    f"WP{wp}": best(state, context, [1], wp=wp) for wp in (2, 4)
                }
                atomic(state_path, state)
            if stage == 4:
                for item in manifest["stage4"]:
                    if item.get("unsupported"):
                        state["cases"].setdefault(
                            item["id"],
                            dict(
                                stage=4,
                                config=item["config"],
                                status="skipped",
                                blocker=item["unsupported"],
                            ),
                        )
                atomic(state_path, state)
        state["complete"] = True
        atomic(state_path, state)
        report(state_path, context)


def report(state_path, context=None):
    from r5_report import generate

    return generate(state_path, context)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=HERE / "r5_campaign.json")
    parser.add_argument("--context", type=Path)
    parser.add_argument("--prepare-context", type=Path)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.prepare_context:
        if not args.context or args.context.exists() or args.state.exists():
            parser.error("Prepare requires a new --context and an unused state path")
        base = load(args.prepare_context)
        args.state.parent.mkdir(parents=True, exist_ok=True)
        new_ledger = args.state.parent / "LEDGER.jsonl"
        prompt_rows = [
            json.loads(line)
            for line in Path(base["ledger"]).read_text().splitlines()
            if line.strip()
        ]
        prompt_rows = [
            row
            for row in prompt_rows
            if row.get("request_id") == base["prompt_request_id"] and row.get("prompt")
        ]
        if len(prompt_rows) != 1:
            raise ValueError("Original prompt ledger row must be unique")
        with new_ledger.open("x") as stream:
            stream.write(json.dumps(prompt_rows[0]) + "\n")
        old_ledger = base["ledger"]
        base.update(
            source_sha=subprocess.check_output(
                ["git", "-C", str(HERE.parents[3]), "rev-parse", "HEAD"], text=True
            ).strip(),
            ledger=str(new_ledger.resolve()),
            reuse_ledgers=[old_ledger],
            topology={},
        )
        for key in (
            "memory_preflight",
            "probe_admission",
            "q0_maps",
            "tile_receipt",
            "r5",
        ):
            base.pop(key, None)
        base["campaign_admission"] = dict(
            approved_by="",
            probe_topologies=[],
            memory_policy=dict(
                reviewer="",
                headroom_bytes=None,
                justification="",
                startup_bounds_reviewed=False,
            ),
        )
        atomic(args.context, base)
        print(
            f"Prepared {args.context}; fill campaign_admission before --run. Original artifacts preserved."
        )
        return
    if args.report:
        report(args.state, load(args.context) if args.context else None)
        return
    if not args.run:
        print(json.dumps(load(args.manifest), indent=2))
        return
    if not args.context:
        parser.error("--run requires --context")
    if args.state.exists() and not args.resume:
        parser.error("Existing state requires --resume")
    if args.worker:
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
        execute(args.manifest.resolve(), args.context.resolve(), args.state.resolve())
        return
    args.state.parent.mkdir(parents=True, exist_ok=True)
    argv = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--manifest",
        str(args.manifest.resolve()),
        "--context",
        str(args.context.resolve()),
        "--state",
        str(args.state.resolve()),
        "--run",
        "--worker",
    ]
    if args.resume:
        argv.append("--resume")
    with (args.state.parent / "campaign.log").open("a") as stream:
        process = subprocess.Popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    print(
        json.dumps(
            dict(
                pid=process.pid,
                log=str(args.state.parent / "campaign.log"),
                state=str(args.state),
            )
        )
    )


if __name__ == "__main__":
    main()
