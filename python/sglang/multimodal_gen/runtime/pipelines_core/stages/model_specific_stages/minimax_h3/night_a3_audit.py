# SPDX-License-Identifier: Apache-2.0
"""Opt-in Phase9 receipts. Memory sampling is diagnostic-only."""

import hashlib
import json
import os
from pathlib import Path
import threading


def write(kind, request, value):
    root = os.getenv("SGLANG_H3_NIGHT_AUDIT")
    if not root:
        return
    from sglang.multimodal_gen.runtime.distributed import get_world_rank

    rank = get_world_rank()
    token = hashlib.sha256(str(request).encode()).hexdigest()[:24]
    target = Path(root) / f"{kind}-{token}-rank-{rank}.json"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(dict(request_id=request, rank=rank, **value), sort_keys=True) + "\n"
    )
    temporary.replace(target)


def plan_geometry(plan, count):
    frames, height, width = plan.latent_shape
    video_rows = (height // 2) * (width // 2)
    audio_t = plan.ranges[-1][3]
    channels = plan.windows[0].audio.shape[0]
    ranges = [list(row) for row in plan.ranges]
    return dict(
        anchor_video_rows=[
            w.context.tolist() if w.context is not None else [] for w in plan.windows
        ],
        anchor_audio_rows=[
            w.context_audio.tolist() if w.context_audio is not None else []
            for w in plan.windows
        ],
        owners=list(plan.owners),
        estimated_attention_cost=list(plan.costs),
        packed_total_rows=[
            w.branch.static_kwargs["img_position_ids"].shape[1] for w in plan.windows
        ],
        packed_text_rows=[
            w.branch.static_kwargs["packed_seq_params"]["txt_len"] for w in plan.windows
        ],
        scheduler=os.getenv("SGLANG_H3_WINDOW_SCHEDULER", "round_robin"),
        context_ranges=ranges,
        blend_ranges=[list(row) for row in getattr(plan, "blend_ranges", plan.ranges)],
        overlap_units="full_latent_time" if count == 2 else "nominal_window_time",
        video_unique_rows=frames * video_rows,
        audio_unique_rows=audio_t * channels,
        video_processed_rows=sum((b - a) * video_rows for a, b, _, _ in ranges)
        + sum(w.context.numel() if w.context is not None else 0 for w in plan.windows),
        audio_processed_rows=sum((b - a) * channels for _, _, a, b in ranges)
        + sum(
            w.context_audio.numel() if w.context_audio is not None else 0
            for w in plan.windows
        ),
        video_duplicated_rows=(sum(b - a for a, b, _, _ in ranges) - frames)
        * video_rows,
        audio_duplicated_rows=(sum(b - a for _, _, a, b in ranges) - audio_t)
        * channels,
    )


class MemoryProbe:
    """Full-forward allocator peak plus sampled device usage; never a true device peak."""

    def __init__(self, request):
        self.request = request
        self.enabled = os.getenv("SGLANG_H3_NIGHT_MEMORY_PROBE") == "1"
        self.stop = threading.Event()
        self.thread = None
        self.minimum_free = None
        self.error = None

    def start(self):
        if not self.enabled:
            return
        import torch

        self.module = torch.get_device_module()
        self.device = self.module.current_device()
        self.module.synchronize()
        self.baseline_free, self.total = self.module.mem_get_info()
        self.baseline_reserved = self.module.memory_reserved()
        self.module.reset_peak_memory_stats()
        self.minimum_free = self.baseline_free

        def sample():
            try:
                self.module.set_device(self.device)
                while not self.stop.wait(0.05):
                    free, _ = self.module.mem_get_info()
                    self.minimum_free = min(self.minimum_free, free)
            except Exception as error:
                self.error = str(error)

        self.thread = threading.Thread(target=sample, daemon=True)
        self.thread.start()

    def finish(self, succeeded):
        if not self.enabled or self.thread is None:
            return
        self.stop.set()
        self.thread.join(timeout=5)
        self.module.synchronize()
        free, _ = self.module.mem_get_info()
        self.minimum_free = min(self.minimum_free, free)
        write(
            "memory",
            self.request,
            dict(
                succeeded=bool(
                    succeeded and not self.error and not self.thread.is_alive()
                ),
                local_device=self.device,
                physical_device=int(
                    os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")[self.device]
                ),
                baseline_free_bytes=self.baseline_free,
                total_bytes=self.total,
                baseline_reserved_bytes=self.baseline_reserved,
                allocator_peak_reserved_bytes=self.module.max_memory_reserved(),
                allocator_peak_allocated_bytes=self.module.max_memory_allocated(),
                sampled_min_free_bytes=self.minimum_free,
                sample_interval_s=0.05,
                error=self.error,
                scope="full pipeline forward including VAE; sampled device usage is a lower bound; excludes pre-load startup",
            ),
        )
