# SPDX-License-Identifier: Apache-2.0
"""Fixed-residency, four-step quality-window experiment plans."""

import math


def schedule(value, default):
    values = str(default if value is None else value).split(",")
    if len(values) == 1:
        values *= 4
    if len(values) != 4:
        raise ValueError("Schedules need one value or four step values")
    result = tuple(float(x) for x in values)
    if not all(math.isfinite(x) for x in result):
        raise ValueError("Schedule contains non-finite values")
    return result


def step_specs(env, policy, count):
    if len(policy) != 4:
        raise ValueError("R5 requires four native FlashGen4 updates")
    counts = env.get("SGLANG_H3_WINDOW_COUNTS", str(count) * 4)
    if len(counts) != 4 or set(counts) - set("1234568"):
        raise ValueError("Expected four supported per-step window counts")
    overlap = schedule(
        env.get("SGLANG_H3_OVERLAP_SCHEDULE"),
        env.get("SGLANG_H3_WINDOW_OVERLAP", ".08"),
    )
    vh = schedule(env.get("SGLANG_H3_VIDEO_HALO"), 0)
    ah = schedule(env.get("SGLANG_H3_AUDIO_HALO"), env.get("SGLANG_H3_VIDEO_HALO", 0))
    vb = schedule(env.get("SGLANG_H3_VIDEO_BLEND"), ".05")
    ab = schedule(
        env.get("SGLANG_H3_AUDIO_BLEND"), env.get("SGLANG_H3_VIDEO_BLEND", ".05")
    )
    result = []
    for i, kind in enumerate(policy):
        if kind not in "GPLR":
            raise ValueError("Unsupported grouped policy")
        n = 1 if kind == "G" else int(counts[i])
        if not 0 < overlap[i] <= 0.5:
            raise ValueError("Invalid overlap fraction")
        if (vh[i] == 0) != (ah[i] == 0):
            raise ValueError("Set both AV halos, using independent positive fractions")
        if vh[i] and not (0 < vb[i] <= vh[i] < 0.5 and 0 < ab[i] <= ah[i] < 0.5):
            raise ValueError("Require 0 < blend <= halo < .5 per modality")
        result.append(
            dict(
                count=n,
                kind=kind if n > 1 else "L",
                overlap=overlap[i],
                halo=vh[i] or None,
                audio_halo=ah[i] or None,
                blend=vb[i] if vh[i] else None,
                audio_blend=ab[i] if ah[i] else None,
            )
        )
    if all(x["count"] == 8 for x in result) and policy == "LLLL":
        raise ValueError("W8 LLLL was explicitly quality rejected")
    return result
