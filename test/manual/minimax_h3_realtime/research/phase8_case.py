# SPDX-License-Identifier: Apache-2.0
"""Prepare one isolated Phase 8 case; execution requires explicit --run."""

import argparse
import json
import os
from pathlib import Path


SHELL = r'''
set -euo pipefail
checkout_dir=$1; anchor_sha=$2; source_sha=$3; case_name=$4; artifact_prefix=$5
shift 5
# Keep the container's CANN/library environment, but no experiment defaults.
for phase8_key in ${!H3_@} ${!SGLANG_@} ${!MINDIE_SD_@}; do unset "$phase8_key"; done
cd "$checkout_dir"
git merge-base --is-ancestor "$anchor_sha" "$source_sha"
exec env "$@" bash test/manual/minimax_h3_realtime/research/run_a3_windowing.sh \
    --inside "$checkout_dir" "$case_name" "$artifact_prefix"
'''


def prepare(name, context):
    matrix = json.loads(Path(__file__).with_name("phase8_matrix.json").read_text())
    case = matrix["cases"][name]
    if case.get("requires_native_nz_benefit") and context.get("native_nz_benefit_confirmed") is not True:
        raise ValueError("Optional W3 INT8 cases require a confirmed native NZ benefit")
    platform = name.split("-", 1)[0]
    deployment = context["deployments"][platform]
    checkout = context["worktrees"][case["source"]]
    runtime = context.get("runtime_env", {})
    allowed_runtime = {
        "H3_PIN_CPU_MEMORY", "H3_QUALITY", "H3_ADALN_ONLINE",
        "SGLANG_H3_NPU_ADALN_MEMO", "SGLANG_H3_NPU_FRAME_TRANSFER",
        "SGLANG_H3_LASER_DIRECT_POSTPROCESS", "SGLANG_H3_NPU_FUSED_MODULATION",
        "SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS", "SGLANG_H3_LASER_HEAD_ALIGN",
    }
    if runtime.keys() - {"H3_PIN_CPU_MEMORY", "H3_QUALITY"}:
        raise ValueError("runtime_env accepts pinning/quality only; use platform_runtime_env for platform settings")
    platform_runtime = context.get("platform_runtime_env", {}).get(platform, {})
    if platform == "A5":
        allowed_runtime -= {"SGLANG_H3_LASER_DIRECT_POSTPROCESS", "SGLANG_H3_LASER_HEAD_ALIGN"}
    if platform_runtime.keys() - allowed_runtime:
        raise ValueError(f"Unsupported platform_runtime_env settings for {platform}")
    env = dict(runtime)
    env.update(platform_runtime)
    env.update(
        H3_SOURCE_SHA=checkout["source_sha"],
        H3_CHECKPOINT_MANIFEST=deployment["manifest"],
        H3_CHECKPOINT_RECEIPT=deployment["receipt"],
        H3_EXPECTED_CHECKPOINT_SHA=deployment["manifest_sha256"],
        H3_PROMPT=context["prompt"], H3_SEED="1101", H3_REPEATS="1", H3_PROFILE="0",
        H3_NUM_GPUS="16" if platform == "A3" else "8",
        H3_SP_SIZE="8" if platform == "A3" else "4", H3_RING_SIZE="1",
        H3_LASER16="1" if platform == "A3" else "0",
        ASCEND_RT_VISIBLE_DEVICES=deployment["visible_devices"],
        H3_SERVE_ONLY="0", H3_WINDOW_PARITY="0",
        SGLANG_H3_LATENT_CONTINUATION="0", SGLANG_H3_WINDOW_PARALLEL="1",
        SGLANG_H3_A5_STACK="1" if platform == "A5" else "0",
        SGLANG_H3_NPU_SWIGLU_QUANT="0", SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT="0",
        SGLANG_H3_WINDOW_COUNT="2", SGLANG_H3_WINDOW_OVERLAP="0.08",
        SGLANG_H3_WINDOW_WORKSPACE="1" if case.get("windows") else "0",
    )
    if platform == "A5":
        weights = context["a5_weights"]
        if weights.keys() - {"H3_QUANT_CASE", "H3_QUANT_ALLOWLIST"} or weights.get("H3_QUANT_CASE") not in ("Q0", "Q5", "Q5_FFN", "Q5_ALLOWLIST"):
            raise ValueError("Supply the existing A5 Q0/Q5 weight profile, without a precision campaign")
        env.update(weights)
        if env.get("H3_ADALN_ONLINE", "false") == "true" and weights["H3_QUANT_CASE"] != "Q0":
            raise ValueError("A5 Q5 weights require H3_ADALN_ONLINE=false")
        env["H3_ATTENTION_BACKEND"] = "fa"
    if case.get("windows"):
        env.update(SGLANG_H3_WINDOW_COUNT=str(case["windows"]),
                   H3_WINDOW_POLICY=case.get("policy", "LLLL"), H3_SEAM_POLICY="shifted")
    if case.get("sparse"):
        policy = dict(context["a5_sparse_policy"])
        if policy.get("precision") != "mxfp4" or policy.get("sparse_type") != "rf_v3":
            raise ValueError("Supply an accepted RFv3 MXFP4 policy; mix is not MXFP4")
        if policy.get("num_steps") != 4 or policy.get("skip_first_steps") != 0 or policy.get("skip_last_steps") != 0:
            raise ValueError("The shared sparse control must enable all four steps explicitly")
        del policy["num_steps"]
        if "skip" in case:
            policy.update(skip_first_steps=case["skip"][0], skip_last_steps=case["skip"][1])
        env.update(H3_ATTENTION_BACKEND="ascend_sparse_attn", H3_ATTENTION_CONFIG=json.dumps(policy))
    env.update(case.get("env", {}))
    paths = context.get("case_env", {}).get(name, {})
    allowed_paths = {"H3_QUANT_REFERENCE", "H3_PORT", "H3_MASTER_PORT"}
    if platform == "A3":
        allowed_paths.add("H3_QUANT_ALLOWLIST")
    if paths.keys() - allowed_paths:
        raise ValueError("case_env accepts reference/allowlist paths and ports only")
    env.update(paths)
    if case.get("rgb"):
        env["H3_SERVE_ONLY"] = "1"
    if any(not isinstance(v, str) for v in env.values()):
        raise ValueError("Environment values must be strings")
    output = context["output_root"].rstrip("/") + "/" + name
    argv = ["docker", "exec", deployment["container"], "bash", "-c", SHELL, "phase8",
            checkout["checkout"], matrix["sources"][case["source"]], checkout["source_sha"],
            case["case"], output, *[f"{key}={value}" for key, value in sorted(env.items())]]
    result = dict(case=name, argv=argv, source_sha=checkout["source_sha"])
    if case.get("rgb"):
        identity = deployment["manifest_sha256"]
        declared = dict(family="flashgen4", manifest_sha256=identity)
        result["rgb_config"] = dict(
            mode="continuation", duration_s=15, window_frames=124, overlap_frames=1,
            stitch_raw=True, expected_canvas=[1344, 768], deployment=declared,
            endpoints=[dict(url=f"http://127.0.0.1:{env.get('H3_PORT', '30088')}",
                            devices=list(map(int, deployment["visible_devices"].split(","))), deployment=declared)],
            request=dict(model="h3-research-" + identity, prompt=context["prompt"],
                         num_inference_steps=4, flow_shift=12, audio_flow_shift=3,
                         seed=1101, quality=env.get("H3_QUALITY", "lossless"),
                         target=dict(short_edge=768, aspect_ratio="16:9")),
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case")
    parser.add_argument("context", type=Path)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    result = prepare(args.case, json.loads(args.context.read_text()))
    print(json.dumps(result, indent=2), flush=True)
    if args.run:
        os.execvp(result["argv"][0], result["argv"])
