# SPDX-License-Identifier: Apache-2.0
"""Resolve one pinned eight-A3 case; describe by default, never queue cases."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).resolve().parent
CHECKOUT = HERE.parents[3]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def git(*args):
    return subprocess.check_output(
        ["git", "-C", str(CHECKOUT), *args], text=True
    ).strip()


def load(path):
    return json.loads(Path(path).read_text())


def resolve(case_id, context, output, q0=False):
    features = load(HERE / "night_a3_features.json")
    require(case_id in features["cases"], f"{case_id}: unsupported on this branch")
    cases = {
        row["id"]: row for row in csv.DictReader((HERE / "night_a3_matrix.csv").open())
    }
    case = cases[case_id].copy()
    devices = context["devices"]
    require(
        isinstance(devices, list)
        and len(devices) == 8
        and all(type(x) is int and x >= 0 for x in devices)
        and len(set(devices)) == 8,
        "Assign exactly eight distinct physical device IDs",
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
        "Use a clean pinned checkout, keep context/output outside it",
    )
    manifest_path = Path(context["manifest"])
    manifest = load(manifest_path)
    import checkpoint_contract

    identity = checkpoint_contract.digest(manifest)
    require(identity == context["manifest_sha256"], "Checkpoint manifest hash mismatch")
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
            str(manifest_path),
            context["checkpoint_receipt"],
        ],
        text=True,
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
    tp, sp, wp = (int(case[key]) for key in ("tp", "sp", "wp"))
    require(tp * sp * wp == 8, "TP x SP x WP must equal eight")
    if case["windows"] == "best_w":
        eligible = [
            row
            for row in ledger
            if row.get("eligible") is True
            and row.get("quality_reviewed") is True
            and row.get("source_sha") == sha
            and row.get("manifest_sha256") == identity
            and row.get("precision") == "BF16"
            and row.get("tp") == tp
            and row.get("sp") == sp
            and row.get("wp") == wp
            and row.get("devices") == devices
            and row.get("prompt_sha256") == context["prompt_sha256"]
            and row.get("seed") == 1101
            and row.get("backend") == "laser_attn"
            and row.get("policy") == "LLLL"
            and row.get("chunks") == 1
            and row.get("windows") in (2, 3, 4, 5, 6, 8)
            and isinstance(row.get("median_e2e_s"), (int, float))
            and math.isfinite(row["median_e2e_s"])
            and row["median_e2e_s"] > 0
        ]
        require(eligible, "No eligible matched BF16 ledger row resolves best_w")
        case["windows"] = str(
            min(eligible, key=lambda row: row["median_e2e_s"])["windows"]
        )
    windows = int(case["windows"])
    env = dict(
        H3_NIGHT_A3="1",
        H3_SOURCE_SHA=sha,
        H3_CHECKPOINT_MANIFEST=str(manifest_path),
        H3_CHECKPOINT_RECEIPT=context["checkpoint_receipt"],
        H3_EXPECTED_CHECKPOINT_SHA=identity,
        H3_PROMPT=prompt,
        H3_SEED="1101",
        H3_REPEATS="1",
        H3_PROFILE="0",
        H3_QUALITY="lossless",
        H3_NUM_GPUS="8",
        H3_SP_SIZE=str(sp),
        H3_RING_SIZE="1",
        H3_LASER16="0",
        H3_ATTENTION_BACKEND="laser_attn",
        SGLANG_H3_LASER_SP8_PAD_HEADS="1" if sp == 8 else "0",
        ASCEND_RT_VISIBLE_DEVICES=",".join(map(str, devices)),
        H3_OUTPUT_EXACT=str(Path(output).resolve()),
        H3_PORT=str(context["port"]),
        H3_MASTER_PORT=str(context["master_port"]),
        H3_ADALN_ONLINE="false",
        SGLANG_H3_NPU_FRAME_TRANSFER="1",
        SGLANG_H3_LASER_DIRECT_POSTPROCESS="1",
        SGLANG_H3_NPU_FUSED_MODULATION="1",
        SGLANG_H3_NPU_SWIGLU_QUANT="0",
        SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT="0",
        SGLANG_H3_LATENT_CONTINUATION="0",
        SGLANG_H3_WINDOW_PARALLEL="1",
    )
    launch_case = "B0"
    if windows > 1:
        launch_case = "W3"
        env.update(
            H3_WINDOW_POLICY=case["policy"],
            H3_SEAM_POLICY="shifted",
            SGLANG_H3_WINDOW_COUNT=str(windows),
            SGLANG_H3_WINDOW_OVERLAP=case["overlap"],
            SGLANG_H3_WINDOW_WORKSPACE="1",
        )
    if int(case["chunks"]) > 1:
        env.update(
            SGLANG_H3_LATENT_CONTINUATION="1",
            SGLANG_H3_CONTINUATION_WINDOW_FRAMES=case["chunk_frames"].split(",")[0],
            SGLANG_H3_CONTINUATION_OVERLAP_FRAMES=case["guide_frames"],
        )
    env.update(features.get("case_env", {}).get(case_id, {}))
    quant = "Q0" if q0 else {"Q2_W8A8": "Q2", "Q3_W8A8": "Q3"}.get(case["precision"])
    require(not q0 or case["precision"] == "BF16", "Q0 requires a BF16 case")
    if quant:
        env["H3_QUANT_CASE"] = quant
    if quant == "Q3":
        q2 = [
            row
            for row in ledger
            if row.get("eligible") is True
            and row.get("quality_reviewed") is True
            and row.get("actual_nz") is True
            and row.get("precision") == "Q2_W8A8"
            and row.get("source_sha") == sha
            and row.get("manifest_sha256") == identity
            and row.get("devices") == devices
            and row.get("tp") == tp
            and row.get("sp") == sp
            and row.get("wp") == wp
            and row.get("windows") == windows
            and row.get("chunks") == 1
            and row.get("prompt_sha256") == context["prompt_sha256"]
            and row.get("seed") == 1101
            and row.get("backend") == "laser_attn"
            and row.get("policy") == "LLLL"
        ]
        require(q2, "Q3 requires matched Q2 actual-NZ and reviewed quality acceptance")
    if quant in ("Q2", "Q3"):
        import quantization_cases

        references = [load(path) for path in context["q0_maps"]]
        require(
            len(references) == 8
            and {row["rank"] for row in references} == set(range(8)),
            "Require all eight Q0 rank precision maps",
        )
        placement = f"{env['ASCEND_RT_VISIBLE_DEVICES']}:TP{tp}:SP{sp}:Ulysses{sp}:Ring1:laser_attn:pin=true:pad={env['SGLANG_H3_LASER_SP8_PAD_HEADS']}"
        allowlist = None
        for row in references:
            check = dict(row, rank=0)
            selected = quantization_cases.selection(
                "Q2", identity, placement, sha, check
            )
            if quant == "Q3":
                allowlist = sorted(
                    selected["selected"]
                    + quantization_cases.selection(
                        "Q4", identity, placement, sha, check
                    )["selected"]
                )
                quantization_cases.selection(
                    "Q3", identity, placement, sha, check, allowlist
                )
        env["H3_QUANT_REFERENCE"] = context["q0_maps"][
            next(i for i, row in enumerate(references) if row["rank"] == 0)
        ]
        if allowlist is not None:
            env["H3_QUANT_ALLOWLIST"] = str(
                Path(output).resolve().with_suffix(".allowlist.json")
            )
    else:
        allowlist = None
    # Remove research defaults while retaining the container's verified platform environment.
    runtime = {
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
    runtime.update(env)
    argv = [
        "bash",
        str(HERE / "run_a3_windowing.sh"),
        "--inside",
        str(CHECKOUT),
        launch_case,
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
        required_gates=case["gate"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case")
    parser.add_argument("--context", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--q0", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--describe", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()
    try:
        context = load(args.context)
        result = resolve(args.case, context, args.output, args.q0)
        print(
            json.dumps(
                {key: val for key, val in result.items() if key != "runtime"}, indent=2
            ),
            flush=True,
        )
        if args.run:
            require(not args.output.exists(), "Output already exists")
            # Probe only the allocated IDs, after applying the physical visibility mask.
            memory = context["memory_preflight"]
            require(
                memory["source_sha"] == result["source_sha"]
                and memory["case"] == args.case
                and memory["devices"] == context["devices"]
                and memory["manifest_sha256"] == context["manifest_sha256"],
                "Memory preflight identity/case mismatch",
            )
            budgets = memory["required_free_bytes"]
            require(
                len(budgets) == 8 and all(type(x) is int and x > 0 for x in budgets),
                "Require eight validated weight/residency/scratch budgets",
            )
            probe = (
                "import torch,torch_npu; assert torch.npu.device_count()==8; "
                "assert all(torch.npu.get_device_name(i).startswith('Ascend910_93') for i in range(8)); "
                f"budgets={budgets!r}; "
                "assert all(torch.npu.mem_get_info(i)[0]>budgets[i] for i in range(8))"
            )
            subprocess.run(["python3", "-c", probe], env=result["runtime"], check=True)
            if result["allowlist"] is not None:
                path = Path(result["env"]["H3_QUANT_ALLOWLIST"])
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("x") as stream:
                    json.dump(result["allowlist"], stream)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.with_suffix(".launch.json").write_text(
                json.dumps(
                    {key: val for key, val in result.items() if key != "runtime"},
                    indent=2,
                )
            )
            os.execvpe(result["argv"][0], result["argv"], result["runtime"])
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
