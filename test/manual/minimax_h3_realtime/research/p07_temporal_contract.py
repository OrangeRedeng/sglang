# SPDX-License-Identifier: Apache-2.0
"""Report why native H3 temporal reduction cannot preserve the delivery contract."""

import json
import math
from fractions import Fraction


def audit():
    duration = Fraction(362, 24)
    candidates = []
    for fps in (12, 16, 18):
        requested = math.ceil(duration * fps)
        aligned = requested + (5 - requested) % 17
        candidates.append(
            dict(
                proposed_fps=fps,
                proposed_sample_count=requested,
                legal_native_frame_count=aligned,
                legal_video_latent_t=(aligned - 5) // 17 * 5 + 2,
                native_fps=24,
                native_duration=str(Fraction(aligned, 24)),
                required_delivery_duration=str(duration),
                supported=False,
                reason="Native resolver fixes FPS=24 and couples audio length to aligned video duration",
            )
        )
    return dict(
        schema="h3.p07_temporal_audit.v1",
        status="BLOCKED",
        source_sha="1982bffa19349da9235000bff830be42c5550c86",
        final_frames=362,
        final_fps=24,
        final_duration=str(duration),
        baseline_video_latent_t=107,
        baseline_audio_latent_t=603,
        candidates=candidates,
        runtime_changed=False,
        device_execution=False,
        interpolation="Existing RIFE returns a 2**exp multiplier; output helper multiplies FPS, not native generation temporal coordinates",
        unblock_requires=[
            "checkpoint-supported independent temporal sampling and reference/position timebase",
            "independent original-duration audio contract",
            "exact 362-frame/24-FPS delivery resampling policy",
            "verified local interpolation weights, license and A3 operator support",
            "approved paired AV quality protocol and matched complete-MP4 E2E",
        ],
    )


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
