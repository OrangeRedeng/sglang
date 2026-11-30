# SPDX-License-Identifier: Apache-2.0
"""Exact experiment identity and separate performance/quality decisions."""

import hashlib
import json
import math

RUNTIME_KEYS = (
    "H3_ADALN_ONLINE",
    "H3_TILE_BATCH",
    "H3_PIN_CPU_MEMORY",
    "SGLANG_H3_NPU_ADALN_MEMO",
    "SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS",
    "SGLANG_H3_NPU_FRAME_TRANSFER",
    "SGLANG_H3_LASER_DIRECT_POSTPROCESS",
    "SGLANG_H3_LASER_CROP_BEFORE_CAST",
    "SGLANG_H3_NPU_FUSED_MODULATION",
    "SGLANG_H3_WINDOW_WORKSPACE",
    "SGLANG_H3_NPU_SWIGLU_QUANT",
    "SGLANG_H3_LASER_SP8_PAD_HEADS",
    "SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT",
)


R5_KEYS = (
    "SGLANG_H3_R5",
    "SGLANG_H3_WINDOW_SCHEDULER",
    "SGLANG_H3_WINDOW_FUSION",
    "SGLANG_H3_WINDOW_COUNTS",
    "SGLANG_H3_OVERLAP_SCHEDULE",
    "SGLANG_H3_VIDEO_HALO",
    "SGLANG_H3_AUDIO_HALO",
    "SGLANG_H3_VIDEO_BLEND",
    "SGLANG_H3_AUDIO_BLEND",
    "SGLANG_H3_GLOBAL_ANCHORS",
    "SGLANG_H3_PACKED_AV_EXCHANGE",
)


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def contract(case, env, source, checkpoint, prompt_hash):
    count = int(case["windows"])
    return dict(
        version=2,
        source_sha=source,
        manifest_sha256=checkpoint,
        devices=list(map(int, env["ASCEND_RT_VISIBLE_DEVICES"].split(","))),
        tp=int(case["tp"]),
        sp=int(case["sp"]),
        wp=int(case["wp"]),
        prompt_sha256=prompt_hash,
        seed=1101,
        precision=case["precision"],
        backend=env.get("H3_ATTENTION_BACKEND", "laser_attn"),
        attention_precision="BF16",
        scheduler=dict(
            rungs=[1000, 700, 400, 150],
            updates_per_chunk=4,
            video_shift=12,
            audio_shift=3,
        ),
        workload=dict(
            canvas=[1344, 768],
            frames=362,
            fps=24,
            video_t=107,
            audio_t=603,
            pcm_hz=32000,
            quality="lossless",
        ),
        geometry=dict(
            windows=count,
            chunks=int(case["chunks"]),
            policy=case["policy"],
            overlap=float(env.get("SGLANG_H3_WINDOW_OVERLAP", ".08"))
            if count > 1
            else None,
            overlap_units=("full_latent_time" if count == 2 else "nominal_window_time")
            if count > 1
            else None,
            seam=env.get("H3_SEAM_POLICY", "native"),
            fusion=env.get("SGLANG_H3_WINDOW_FUSION", "linear"),
            chunk_frames=case["chunk_frames"],
            guide_frames=case["guide_frames"],
            hierarchical=env.get("SGLANG_H3_HIERARCHICAL", "0"),
        ),
        runtime={
            key: env.get(key, "0")
            for key in RUNTIME_KEYS
            + (R5_KEYS if env.get("SGLANG_H3_R5") == "1" else ())
        },
        placement=dict(
            text_encoder="layerwise-offload",
            dit="resident",
            cache=False,
            compile=False,
            graph=False,
        ),
    )


def valid_geometry(row):
    geometry = row.get("geometry")
    return (
        isinstance(geometry, dict)
        and bool(geometry)
        and row.get("geometry_verified") is True
        and row.get("geometry_sha256") == digest(geometry)
    )


def performance_candidate(row, expected):
    value = row.get("median_e2e_s")
    return (
        row.get("performance_candidate") is True
        and row.get("status") == "passed"
        and row.get("diagnostic") is False
        and row.get("quality_status") in ("pending", "accepted")
        and row.get("contract") == expected
        and valid_geometry(row)
        and type(value) in (int, float)
        and math.isfinite(value)
        and value > 0
    )


def quality_accepted(row):
    review = row.get("quality_review", {})
    return (
        row.get("status") == "passed"
        and valid_geometry(row)
        and row.get("quality_status") == "accepted"
        and review.get("decision") == "accepted"
        and isinstance(review.get("reviewer"), str)
        and bool(review["reviewer"].strip())
        and review.get("contract_sha256") == digest(row.get("contract"))
        and review.get("geometry_sha256") == row.get("geometry_sha256")
        and bool(row.get("media_sha256"))
        and review.get("media_sha256") == row.get("media_sha256")
    )


def require_reference(reference, expected, geometry):
    bf16 = dict(expected, precision="BF16")
    if (
        reference.get("night_contract") != bf16
        or reference.get("night_geometry") != geometry
        or reference.get("night_geometry_sha256") != digest(geometry)
    ):
        raise ValueError(
            "Q0 requires the exact BF16 geometry/seam/scheduler/backend/AdaLN/runtime contract"
        )


def latest_records(ledger):
    """A later human rejection must supersede the original pending timing row."""
    runs = {}
    legacy = []
    modern_outputs = {
        row["output"] for row in ledger if "contract" in row and "output" in row
    }
    for row in ledger:
        if "output" in row and "contract" in row:
            key = row["output"]
            if key in runs and runs[key]["contract"] != row["contract"]:
                raise ValueError(
                    "Conflicting source/runtime identities for one run output"
                )
            runs[key] = row
        elif "output" in row and (
            ("quality_status" in row and row["output"] in modern_outputs)
            or row.get("record_type") == "quality_review"
        ):
            raise ValueError(
                "Quality review must carry the complete matching run contract and artifacts"
            )
        else:
            legacy.append(row)
    return legacy + list(runs.values())
