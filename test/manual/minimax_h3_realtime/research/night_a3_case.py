# SPDX-License-Identifier: Apache-2.0
"""Resolve one pinned eight-A3 case; hardware execution requires explicit --run."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

import night_a3_contract as identity

HERE = Path(__file__).resolve().parent
CHECKOUT = HERE.parents[3]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def load(path):
    return json.loads(Path(path).read_text())


def git(*args):
    return subprocess.check_output(
        ["git", "-C", str(CHECKOUT), *args], text=True
    ).strip()


def isolated_environment():
    return {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(
            (
                "H3_",
                "SGLANG_",
                "MINDIE_SD_",
                "ASCEND_RT_VISIBLE_DEVICES",
                "ASCEND_VISIBLE_DEVICES",
            )
        )
    }


def environment(case, context, output, prompt, features):
    sp = int(case["sp"])
    ranks = len(context["devices"])
    env = dict(
        H3_NIGHT_A3="1",
        H3_SOURCE_SHA=context["source_sha"],
        H3_CHECKPOINT_MANIFEST=context["manifest"],
        H3_CHECKPOINT_RECEIPT=context["checkpoint_receipt"],
        H3_EXPECTED_CHECKPOINT_SHA=context["manifest_sha256"],
        H3_PROMPT=prompt,
        H3_SEED="1101",
        H3_REPEATS="1",
        H3_PROFILE="0",
        H3_QUALITY="lossless",
        H3_NUM_GPUS=str(ranks),
        H3_SP_SIZE=str(sp),
        H3_RING_SIZE="1",
        # 16-device benchmark runs reshape to TP2/Ulysses8 Laser ring1 with the
        # launcher's own H3_LASER16 control; H3_ATTENTION_BACKEND stays unset
        # because the launcher only accepts the fa/sparse H08 override.
        H3_LASER16="1" if ranks == 16 else "0",
        # Measured on this host: pinned-host allocation for 16 concurrent ranks
        # exceeds the NPU driver's practical pinned pool (aclrtMallocHost
        # ERR00100/207001 in the first 16-rank probe; 16x24 GiB pinned probes
        # pass, ~768 GiB concurrent demand fails). The engine's designed
        # pageable fallback keeps all 16-rank cases matched with each other.
        H3_PIN_CPU_MEMORY="true" if ranks == 8 else "false",
        H3_TILE_BATCH="2",
        H3_ADALN_ONLINE="false",
        SGLANG_H3_NPU_ADALN_MEMO="0",
        SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS="2",
        SGLANG_H3_LASER_SP8_PAD_HEADS="1" if sp == 8 else "0",
        SGLANG_H3_NPU_FRAME_TRANSFER="1",
        SGLANG_H3_LASER_DIRECT_POSTPROCESS="1",
        SGLANG_H3_LASER_CROP_BEFORE_CAST="1",
        SGLANG_H3_NPU_FUSED_MODULATION="1",
        SGLANG_H3_NPU_SWIGLU_QUANT="0",
        SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT="0",
        SGLANG_H3_LATENT_CONTINUATION="0",
        SGLANG_H3_WINDOW_PARALLEL=str(case["wp"]),
        SGLANG_H3_WINDOW_WORKSPACE="0",
        ASCEND_RT_VISIBLE_DEVICES=",".join(map(str, context["devices"])),
        H3_OUTPUT_EXACT=str(Path(output).resolve()),
        H3_PORT="0",
        H3_MASTER_PORT="0",
        SGLANG_H3_NIGHT_AUDIT=str(Path(output).resolve()),
        H3_STARTUP_TIMEOUT=str(context.get("startup_timeout_s", 1800)),
        H3_REQUEST_TIMEOUT=str(context.get("request_timeout_s", 1800)),
    )
    if int(case["windows"]) > 1:
        env.update(
            H3_WINDOW_POLICY=case["policy"],
            H3_SEAM_POLICY="shifted",
            SGLANG_H3_WINDOW_COUNT=str(case["windows"]),
            SGLANG_H3_WINDOW_OVERLAP=case["overlap"],
            SGLANG_H3_WINDOW_WORKSPACE="1",
        )
    if int(case["chunks"]) > 1:
        env.update(
            SGLANG_H3_LATENT_CONTINUATION="1",
            SGLANG_H3_CONTINUATION_WINDOW_FRAMES=case["chunk_frames"].split(",")[0],
            SGLANG_H3_CONTINUATION_OVERLAP_FRAMES=case["guide_frames"],
        )
    env.update(features.get("case_env", {}).get(case["id"], {}))
    if case["id"] in ("C04", "C05") and context.get("campaign_continuation"):
        cfg = context["campaign_continuation"]
        require(
            int(case["wp"]) == 1, "Continuation cannot combine with window parallelism"
        )
        env.update(
            H3_REPEATS=str(cfg.get("repeats", 1)),
            H3_TILE_BATCH=str(cfg.get("tile_batch", 2)),
            SGLANG_PERF_LOG_DIR=str(Path(output).resolve() / "stage-metrics"),
        )
        require(
            int(env["H3_REPEATS"]) in (1, 3),
            "Continuation screens once and repeats finalists only",
        )

    if case["id"] == "R5":
        cfg = context["r5"]
        require(
            not (
                case["policy"] == "LLLL"
                and str(cfg.get("counts", str(case["windows"]) * 4)) == "8888"
            ),
            "W8 LLLL was explicitly quality rejected",
        )
        require(ranks == 16, "R5 campaign requires exactly sixteen devices")
        require(
            int(case["tp"]) in (1, 2, 4, 8) and sp in (1, 2, 4, 8),
            "Unsupported R5 topology",
        )
        require(
            cfg.get("backend", "laser_attn") in ("laser_attn", "fa"),
            "Unsupported R5 backend",
        )
        require(
            not (
                cfg.get("backend", "laser_attn") == "fa"
                and (56 // int(case["tp"])) % sp
            ),
            "FA topology requires TP-local heads divisible by SP; choose a compatible backend explicitly",
        )
        env.update(
            SGLANG_PERF_LOG_DIR=str(Path(output).resolve() / "stage-metrics"),
            H3_R5="1",
            SGLANG_H3_R5="1",
            H3_LASER16="0",
            H3_ATTENTION_BACKEND=cfg.get("backend", "laser_attn"),
            H3_ADALN_ONLINE=cfg.get("adaln", "true"),
            H3_SEAM_POLICY="fixed",
            H3_TILE_BATCH=str(cfg.get("tile_batch", 2)),
            H3_REPEATS=str(cfg.get("repeats", 1)),
            SGLANG_H3_WINDOW_FUSION="cosine",
            SGLANG_H3_WINDOW_SCHEDULER=cfg.get("scheduler", "cost"),
        )
        require(env["H3_ADALN_ONLINE"] in ("true", "false"), "Invalid AdaLN mode")
        require(int(env["H3_REPEATS"]) in (1, 2, 3), "R5 repeats must be 1..3")
        env["SGLANG_H3_LASER_SP8_PAD_HEADS"] = (
            "1" if sp > 1 and cfg.get("backend", "laser_attn") == "laser_attn" else "0"
        )
        env["SGLANG_H3_GLOBAL_ANCHORS"] = "1" if cfg.get("anchors", False) else "0"
        env["SGLANG_H3_PACKED_AV_EXCHANGE"] = "1" if cfg.get("packed", False) else "0"
        for key, target in dict(
            video_halo="VIDEO_HALO",
            audio_halo="AUDIO_HALO",
            video_blend="VIDEO_BLEND",
            audio_blend="AUDIO_BLEND",
            counts="WINDOW_COUNTS",
            overlap="OVERLAP_SCHEDULE",
        ).items():
            if key in cfg:
                env["SGLANG_H3_" + target] = str(cfg[key])

    return env


def resolve(case_id, context, output, q0=False, memory_probe=False, tile_batch=None):
    features = load(HERE / "night_a3_features.json")
    require(case_id in features["cases"], f"{case_id}: unsupported on this branch")
    cases = {
        row["id"]: row for row in csv.DictReader((HERE / "night_a3_matrix.csv").open())
    }
    case = cases[case_id].copy()
    override = context.get("topology", {}).get(case_id)
    require(
        override is None
        or (
            isinstance(override, dict)
            and override
            and set(override) <= {"tp", "sp", "wp"}
            and all(type(x) is int and x > 0 for x in override.values())
        ),
        "Topology override may only set positive integer tp/sp/wp",
    )
    if override:
        case.update(override)
    if case_id == "R5":
        cfg = context["r5"]
        require(
            set(cfg)
            <= {
                "tp",
                "sp",
                "wp",
                "windows",
                "policy",
                "backend",
                "video_halo",
                "audio_halo",
                "video_blend",
                "audio_blend",
                "counts",
                "overlap",
                "scheduler",
                "tile_batch",
                "repeats",
                "adaln",
                "anchors",
                "packed",
            },
            "Unknown R5 setting",
        )
        case.update(
            {
                key: str(cfg[key])
                for key in ("tp", "sp", "wp", "windows", "policy")
                if key in cfg
            }
        )
    devices = context["devices"]
    ranks = len(devices)
    require(
        isinstance(devices, list)
        and ranks in (8, 16)
        and all(type(x) is int and x >= 0 for x in devices)
        and len(set(devices)) == ranks,
        "Assign exactly eight or sixteen distinct physical device IDs",
    )
    require(
        context["soc"].startswith("Ascend910_93"),
        "Only Ascend A3 (910_93) is supported",
    )
    sha = context["source_sha"]
    require(
        re.fullmatch(r"[0-9a-f]{40}", sha) and git("rev-parse", "HEAD") == sha,
        "Context must pin this exact checkout HEAD",
    )
    require(
        not git("diff", "HEAD", "--")
        and not git("ls-files", "--others", "--exclude-standard"),
        "Use a clean pinned checkout; keep context/output outside it",
    )
    import checkpoint_contract

    manifest = load(context["manifest"])
    require(
        checkpoint_contract.digest(manifest) == context["manifest_sha256"],
        "Checkpoint manifest hash mismatch",
    )
    checkpoint_contract.validate(manifest)
    require(
        manifest["family"] == "flashgen4" and manifest["decoder"]["kind"] == "lightvae",
        "Require offline merged FlashGen4 and LightVAE",
    )
    subprocess.check_output(
        [
            "python3",
            str(HERE / "checkpoint_contract.py"),
            "launch",
            context["manifest"],
            context["checkpoint_receipt"],
        ],
        text=True,
        env=isolated_environment(),
    )
    ledger = [
        json.loads(line)
        for line in Path(context["ledger"]).read_text().splitlines()
        if line.strip()
    ]
    baseline = [
        row for row in ledger if row.get("request_id") == context["prompt_request_id"]
    ]
    require(
        len(baseline) == 1 and baseline[0].get("prompt"),
        "Recover exact prompt from Phase8 ledger",
    )
    prompt = baseline[0]["prompt"]
    require(
        hashlib.sha256(prompt.encode()).hexdigest() == context["prompt_sha256"],
        "Prompt hash mismatch",
    )
    require(
        int(case["tp"]) * int(case["sp"]) * int(case["wp"]) == ranks,
        "TP x SP x WP must equal the assigned device count",
    )
    ledger = identity.latest_records(ledger)
    winner = None
    if case["windows"] == "best_w":
        eligible = []
        for row in ledger:
            count = row.get("contract", {}).get("geometry", {}).get("windows")
            if count not in (
                (1, 2, 3, 4, 5, 6, 8)
                if case_id in ("T04", "T08")
                else (2, 3, 4, 5, 6, 8)
            ):
                continue
            candidate = dict(case, windows=str(count), precision="BF16", overlap=".08")
            env = environment(candidate, context, output, prompt, features)
            # INT8 retains matched offline AdaLN controls until online quant dispatch is proven.
            adaln = row.get("contract", {}).get("runtime", {}).get("H3_ADALN_ONLINE")
            if adaln not in ("true", "false") or (
                case["precision"] != "BF16" and adaln != "false"
            ):
                continue
            env["H3_ADALN_ONLINE"] = adaln
            env["H3_TILE_BATCH"] = "2"
            expected = identity.contract(
                candidate,
                env,
                sha,
                context["manifest_sha256"],
                context["prompt_sha256"],
            )
            if identity.performance_candidate(row, expected):
                eligible.append(row)
        require(
            eligible,
            "No exact performance candidate resolves best_w; human acceptance remains a separate gate",
        )
        winner = min(eligible, key=lambda row: row["median_e2e_s"])
        case["windows"] = str(winner["contract"]["geometry"]["windows"])
    env = environment(case, context, output, prompt, features)
    if winner:
        env["H3_ADALN_ONLINE"] = winner["contract"]["runtime"]["H3_ADALN_ONLINE"]
    if tile_batch is not None:
        require(
            case["precision"] == "BF16" and tile_batch in (2, 4, 8),
            "Tile batching requires a matched BF16 finalist",
        )
        env["H3_TILE_BATCH"] = str(tile_batch)
    quant = "Q0" if q0 else {"Q2_W8A8": "Q2", "Q3_W8A8": "Q3"}.get(case["precision"])
    require(not q0 or case["precision"] == "BF16", "Q0 requires BF16")
    recipe = identity.contract(
        case, env, sha, context["manifest_sha256"], context["prompt_sha256"]
    )
    expected_geometry = None
    if quant in ("Q2", "Q3"):
        import quantization_cases

        expected_geometry = winner["geometry"]
        references = [load(path) for path in context["q0_maps"]]
        require(
            len(references) == ranks
            and {row["rank"] for row in references} == set(range(ranks)),
            f"Require all {ranks} Q0 rank maps",
        )
        placement = f"{env['ASCEND_RT_VISIBLE_DEVICES']}:TP{case['tp']}:SP{case['sp']}:Ulysses{case['sp']}:Ring1:laser_attn:pin=true:pad={env['SGLANG_H3_LASER_SP8_PAD_HEADS']}"
        selections = []
        for row in references:
            identity.require_reference(row, recipe, expected_geometry)
            selections.append(
                quantization_cases.selection(
                    "Q2", context["manifest_sha256"], placement, sha, dict(row, rank=0)
                )["selected"]
            )
        require(
            all(row == selections[0] for row in selections),
            "Q0 projection inventories disagree across ranks",
        )
        env["H3_QUANT_REFERENCE"] = context["q0_maps"][
            next(i for i, row in enumerate(references) if row["rank"] == 0)
        ]
        allowlist = None
        if quant == "Q3":
            q2_recipe = dict(recipe, precision="Q2_W8A8")
            require(
                any(
                    row.get("contract") == q2_recipe
                    and row.get("geometry") == expected_geometry
                    and row.get("actual_nz") is True
                    and identity.valid_geometry(row)
                    and identity.quality_accepted(row)
                    for row in ledger
                ),
                "Q3 requires matched Q2 NZ dispatch and explicit human quality acceptance",
            )
            allowlist = sorted(
                selections[0]
                + quantization_cases.selection(
                    "Q4",
                    context["manifest_sha256"],
                    placement,
                    sha,
                    dict(references[0], rank=0),
                )["selected"]
            )
            env["H3_QUANT_ALLOWLIST"] = str(
                Path(output).resolve().with_suffix(".allowlist.json")
            )
    else:
        allowlist = None
    if quant:
        env["H3_QUANT_CASE"] = quant
    if int(env["H3_TILE_BATCH"]) > 2:
        receipt = load(context["tile_receipt"])
        base_recipe = dict(recipe, runtime=dict(recipe["runtime"], H3_TILE_BATCH="2"))
        counts = receipt.get("active_local_tile_counts", [])
        require(
            any(identity.performance_candidate(row, base_recipe) for row in ledger),
            "Tile batching needs a completed matched BF16 performance control",
        )
        require(
            receipt.get("contract") == base_recipe
            and receipt.get("basis") == "all_rank_runtime_ownership"
            and len(receipt.get("ranks", [])) == ranks
            and bool(counts)
            and min(counts) >= int(env["H3_TILE_BATCH"]),
            "TileBatch requires matched effective local tile counts on every active decode rank",
        )
        env["SGLANG_H3_NIGHT_TILE_BATCH"] = env["H3_TILE_BATCH"]
    if int(case["wp"]) > 1 and not memory_probe:
        require(
            isinstance(context.get("memory_preflight", ""), str),
            "WP memory_preflight must name a reviewed receipt file",
        )
        env["H3_WP_MEMORY_RECEIPT"] = context.get(
            "memory_preflight", "PENDING_MEMORY_PREFLIGHT"
        )
    if memory_probe:
        require(
            not q0 and quant in (None, "Q2", "Q3"),
            "Memory probe requires BF16 or protected Q2/Q3 prerequisites; Q0 is separate",
        )
        env.update(SGLANG_H3_NIGHT_MEMORY_PROBE="1", H3_NIGHT_MEMORY_PROBE="1")
    env["SGLANG_H3_NIGHT_CONTRACT"] = json.dumps(recipe, sort_keys=True)
    runtime = isolated_environment()
    runtime.update(env)
    argv = [
        "bash",
        str(HERE / "run_a3_windowing.sh"),
        "--inside",
        str(CHECKOUT),
        "W3" if int(case["windows"]) > 1 else "B0",
        str(output),
    ]
    return dict(
        case=case_id,
        source_sha=sha,
        resolved=case,
        argv=argv,
        env=env,
        runtime=runtime,
        allowlist=allowlist,
        contract=recipe,
        expected_geometry=expected_geometry,
        required_gates=case["gate"],
        selection_purpose="performance_only",
        quality_status="pending",
        memory_probe=memory_probe,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case")
    parser.add_argument("--context", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--q0", action="store_true")
    parser.add_argument(
        "--tile-batch",
        type=int,
        choices=(2, 4, 8),
        help="Use only on the selected BF16 finalist with measured local tile ownership",
    )
    parser.add_argument(
        "--memory-probe",
        action="store_true",
        help="Later authorized diagnostic calibration; never a performance candidate",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--describe", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()
    try:
        context = load(args.context)
        result = resolve(
            args.case, context, args.output, args.q0, args.memory_probe, args.tile_batch
        )
        print(
            json.dumps(
                {key: val for key, val in result.items() if key != "runtime"}, indent=2
            ),
            flush=True,
        )
        if args.run:
            import night_a3_run

            raise SystemExit(night_a3_run.run(result, context, args.output))
    except (
        ValueError,
        KeyError,
        TypeError,
        OSError,
        subprocess.CalledProcessError,
    ) as error:
        parser.exit(2, f"night-a3: {error}\n")


if __name__ == "__main__":
    main()
