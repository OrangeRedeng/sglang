# SPDX-License-Identifier: Apache-2.0
"""Full-window repacking and temporal T2VA prediction fusion."""

from dataclasses import dataclass
import math
import os
import time

from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

import torch

from sglang.multimodal_gen.runtime.utils.profiler import maybe_record_function

from .denoise_loop import MiniMaxH3DenoiseBranch
from .packed_sequence import minimax_h3_packed_sequence

logger = init_logger(__name__)


@dataclass
class Window:
    video: slice
    audio: torch.Tensor
    branch: MiniMaxH3DenoiseBranch
    timesteps: list
    context: torch.Tensor | None = None
    context_audio: torch.Tensor | None = None
    input_video: slice | None = None
    input_audio: torch.Tensor | None = None
    crop_video: slice | None = None
    crop_audio: slice | None = None


def prepare_windows(
    packed,
    tags,
    embeddings,
    *,
    latent_shape,
    audio_t,
    sigmas,
    overlap,
    device,
    full_window=False,
    offset=0,
    cosine=False,
    anchors=False,
    reuse_workspace=False,
    window_count=2,
    grouping="L",
    halo=None,
    blend=None,
    audio_halo=None,
    audio_blend=None,
    coordinate_cache=None,
    index_cache=None,
):
    frames, height, width = latent_shape
    frame_rows = packed["img_pos"].numel() // frames
    audio_pos = packed["audio_pos"].reshape(-1, audio_t)
    audio_index = None
    if index_cache is not None:
        key = tuple(audio_pos.shape)
        if key not in index_cache:
            if len(index_cache) >= 8:
                index_cache.pop(next(iter(index_cache)))
            index_cache[key] = torch.arange(audio_pos.numel()).reshape_as(audio_pos)
        audio_index = index_cache[key]
    positions = packed["img_position_ids"]
    if window_count not in (1, 2, 3, 4, 5, 6, 8):
        raise ValueError("H3 supports 2, 3, 4, 5, 6 or 8 temporal windows")
    if window_count >= 3 and anchors and os.getenv("SGLANG_H3_R5") != "1":
        raise ValueError("Three H3 windows require plain fixed/shifted local plans")
    video_times = positions[packed["img_pos"][::frame_rows], 0]
    audio_times = positions[audio_pos[0], 0]
    quality_halo = halo is not None
    if quality_halo:
        audio_halo = halo if audio_halo is None else audio_halo
        audio_blend = blend if audio_blend is None else audio_blend
        if not (0 < blend <= halo < 0.5 and 0 < audio_blend <= audio_halo < 0.5):
            raise ValueError("Require 0 < blend <= halo < .5 for both modalities")
    if full_window or window_count == 1:
        ranges = ((0, frames, 0, audio_t),)
        video_ramp = audio_ramp = None
    elif window_count == 2 and not quality_halo and grouping == "L":
        if frames < 4 or not math.isfinite(overlap) or not 0 < overlap <= 0.5:
            raise ValueError(
                "H3 window overlap must be in (0, 0.5], with at least four latent frames"
            )
        overlap_frames = min(frames - 2, max(1, round(frames * overlap)))
        right_start = (frames - overlap_frames) // 2 + offset
        if not 0 < right_start < frames - overlap_frames:
            raise ValueError("H3 window offset leaves an empty exclusive region")
        left_stop = right_start + overlap_frames
        video_times = positions[packed["img_pos"][::frame_rows], 0]
        audio_times = positions[audio_pos[0], 0]
        audio_start = int(torch.searchsorted(audio_times, video_times[right_start]))
        audio_stop = int(torch.searchsorted(audio_times, video_times[left_stop]))
        if not 0 < audio_start < audio_stop < audio_t:
            raise ValueError(
                "H3 window split does not produce overlapping audio ranges"
            )
        ranges = (
            (0, left_stop, 0, audio_stop),
            (right_start, frames, audio_start, audio_t),
        )
        video_ramp = _ramp(overlap_frames, device, cosine).repeat_interleave(frame_rows)
        audio_ramp = _ramp(audio_stop - audio_start, device, cosine)
    else:
        video_ranges = (
            halo_ranges(frames, window_count, halo, offset)
            if quality_halo
            else n_window_ranges(frames, overlap, window_count, offset)
        )
        if grouping != "L":
            video_ranges = grouped_ranges(video_ranges, grouping)
        video_times = positions[packed["img_pos"][::frame_rows], 0]
        audio_times = positions[audio_pos[0], 0]
        ranges = tuple(
            (
                start,
                stop,
                0
                if start == 0
                else int(torch.searchsorted(audio_times, video_times[start])),
                audio_t
                if stop == frames
                else int(torch.searchsorted(audio_times, video_times[stop])),
            )
            for start, stop in video_ranges
        )
        if quality_halo and audio_halo != halo:
            audio_ranges = halo_ranges(frames, window_count, audio_halo, offset)
            if grouping != "L":
                audio_ranges = grouped_ranges(audio_ranges, grouping)
            ranges = tuple(
                (
                    v0,
                    v1,
                    0
                    if a0 == 0
                    else int(torch.searchsorted(audio_times, video_times[a0])),
                    audio_t
                    if a1 == frames
                    else int(torch.searchsorted(audio_times, video_times[a1])),
                )
                for (v0, v1, _, _), (a0, a1) in zip(ranges, audio_ranges)
            )
        audio_edges = (
            [0]
            + [
                edge
                for left, right in zip(ranges, ranges[1:])
                for edge in (right[2], left[3])
            ]
            + [audio_t]
        )
        if any(left >= right for left, right in zip(audio_edges, audio_edges[1:])):
            raise ValueError(
                "H3 windows need positive exclusive audio regions and disjoint seams"
            )
        video_ramp = tuple(
            _ramp(left[1] - right[0], device, cosine).repeat_interleave(frame_rows)
            for left, right in zip(ranges, ranges[1:])
        )
        audio_ramp = tuple(
            _ramp(left[3] - right[2], device, cosine)
            for left, right in zip(ranges, ranges[1:])
        )

    windows = []
    for v_start, v_stop, a_start, a_stop in ranges:
        video = slice(v_start * frame_rows, v_stop * frame_rows)
        audio = (
            audio_index
            if audio_index is not None
            else torch.arange(audio_pos.numel()).reshape_as(audio_pos)
        )[:, a_start:a_stop]
        anchor_frames = (
            [
                i
                for i in (frames // 8, frames // 2, 7 * frames // 8)
                if not v_start <= i < v_stop
            ]
            if anchors
            else []
        )
        context = (
            torch.cat(
                [
                    torch.arange(i * frame_rows, (i + 1) * frame_rows)
                    for i in anchor_frames
                ]
            )
            if anchor_frames
            else None
        )
        anchor_audio = sorted(
            {
                min(audio_t - 1, int(torch.searchsorted(audio_times, video_times[i])))
                for i in anchor_frames
            }
        )
        anchor_audio = [i for i in anchor_audio if not a_start <= i < a_stop]
        audio_source = torch.cat(
            (audio_pos[:, a_start:a_stop], audio_pos[:, anchor_audio]), dim=1
        )
        layout = minimax_h3_packed_sequence(
            text_len=packed["txt_len"],
            latent_t=v_stop - v_start + len(anchor_frames),
            latent_h=height,
            latent_w=width,
            audio_t=a_stop - a_start + len(anchor_audio),
            include_keyframe_cond=False,
            coordinate_cache=coordinate_cache,
        )
        # Repack physical rows while keeping the original multimodal RoPE IDs.
        local = torch.cat((layout["text_pos"], layout["audio_pos"], layout["img_pos"]))
        source = torch.cat(
            (
                packed["text_pos"],
                audio_source.flatten(),
                packed["img_pos"][video],
                packed["img_pos"][context]
                if context is not None
                else packed["img_pos"][:0],
            )
        )
        layout["img_position_ids"][local] = positions[source]
        layout["token_tags"][local] = tags[source]
        branch = MiniMaxH3DenoiseBranch(
            packed=layout,
            text_embeddings=embeddings,
            token_tags=layout["token_tags"],
            device=device,
        )
        timesteps = branch.prepare_timestep_plan(
            video_timesteps=[1.0 - s for s in sigmas["video"][:-1]],
            audio_timesteps=[1.0 - s for s in sigmas["audio"][:-1]],
            imgvid_cond_noise_aug=0.0,
            audio_ref_cond_noise_aug=0.0,
        )
        windows.append(
            Window(
                video,
                audio.to(device).contiguous(),
                branch,
                timesteps,
                context.to(device) if context is not None else None,
                (
                    (
                        audio_index
                        if audio_index is not None
                        else torch.arange(audio_pos.numel()).reshape_as(audio_pos)
                    )[:, anchor_audio]
                    .to(device)
                    .contiguous()
                    if anchor_audio
                    else None
                ),
            )
        )

    if quality_halo and not full_window and window_count > 1:
        merge_ranges = halo_ranges(frames, window_count, blend, offset)
        if not 0 < blend <= halo <= 0.5:
            raise ValueError(
                "Require 0 < blend <= halo <= .5 in core-length units per side"
            )
        if grouping != "L":
            merge_ranges = grouped_ranges(merge_ranges, grouping)
        audio_merge = halo_ranges(frames, window_count, audio_blend, offset)
        if grouping != "L":
            audio_merge = grouped_ranges(audio_merge, grouping)
        merged = []
        for window, (start, stop), (audio_start, audio_stop), (
            context_start,
            context_stop,
            a0,
            a1,
        ) in zip(windows, merge_ranges, audio_merge, ranges):
            left = (
                0
                if audio_start == 0
                else int(torch.searchsorted(audio_times, video_times[audio_start]))
            )
            right = (
                audio_t
                if audio_stop == frames
                else int(torch.searchsorted(audio_times, video_times[audio_stop]))
            )
            window.input_video, window.input_audio = window.video, window.audio
            window.crop_video = slice(
                (start - context_start) * frame_rows,
                (stop - context_start) * frame_rows,
            )
            window.crop_audio = slice(left - a0, right - a0)
            window.video = slice(start * frame_rows, stop * frame_rows)
            window.audio = (
                (
                    audio_index
                    if audio_index is not None
                    else torch.arange(audio_pos.numel()).reshape_as(audio_pos)
                )[:, left:right]
                .to(device)
                .contiguous()
            )
            merged.append((start, stop, left, right))
        video_ramp = tuple(
            _ramp(left[1] - right[0], device, cosine).repeat_interleave(frame_rows)
            for left, right in zip(merged, merged[1:])
        )
        audio_ramp = tuple(
            _ramp(left[3] - right[2], device, cosine)
            for left, right in zip(merged, merged[1:])
        )

    if (
        os.getenv("SGLANG_H3_R5") == "1"
        and len(windows) == 2
        and not isinstance(video_ramp, tuple)
    ):
        video_ramp, audio_ramp = (video_ramp,), (audio_ramp,)
    result = WindowPredictions(
        tuple(windows),
        video_ramp,
        audio_ramp,
        ranges,
        latent_shape,
        video_times,
        audio_times,
        reuse_workspace=reuse_workspace,
    )
    result.blend_ranges = (
        tuple(merged)
        if quality_halo and not full_window and window_count > 1
        else ranges
    )
    return result


def _ramp(length, device, cosine=False):
    t = (torch.arange(length, device=device, dtype=torch.float32) + 0.5) / length
    return 0.5 - 0.5 * torch.cos(math.pi * t) if cosine else t


def three_window_ranges(frames, overlap, offset=0):
    """Three balanced ranges; overlap is a fraction of nominal F/3 length."""
    if frames < 6 or not math.isfinite(overlap) or not 0 < overlap <= 0.5:
        raise ValueError(
            "Three H3 windows require six latent frames and overlap in (0, 0.5]"
        )
    shared = max(1, round(frames / 3 * overlap))
    offsets = seam_offsets(offset, 3)
    boundaries = tuple(round(i * frames / 3) + offsets[i - 1] for i in range(1, 3))
    starts = tuple(boundary - shared // 2 for boundary in boundaries)
    stops = tuple(start + shared for start in starts)
    if not 0 < starts[0] < stops[0] < starts[1] < stops[1] < frames:
        raise ValueError(
            "Three H3 windows have empty exclusive regions or triple overlap"
        )
    return ((0, stops[0]), (starts[0], stops[1]), (starts[1], frames))


def n_window_ranges(frames, overlap, count, offset=0):
    """Balanced cores with nominal-window overlap and disjoint seams."""
    if count == 3:
        return three_window_ranges(frames, overlap, offset)
    if count not in (2, 4, 5, 6, 8) or frames < 2 * count:
        raise ValueError("Unsupported H3 window count or empty latent cores")
    if not math.isfinite(overlap) or not 0 < overlap <= 0.5:
        raise ValueError("H3 overlap must be in (0, 0.5]")
    shared = max(1, round(frames / count * overlap))
    offsets = seam_offsets(offset, count)
    starts = tuple(
        round(i * frames / count) + offsets[i - 1] - shared // 2
        for i in range(1, count)
    )
    stops = tuple(start + shared for start in starts)
    edges = (0, *[edge for pair in zip(starts, stops) for edge in pair], frames)
    if any(left >= right for left, right in zip(edges, edges[1:])):
        raise ValueError("Empty exclusive region or triple overlap")
    return tuple(zip((0, *starts), (*stops, frames)))


def grouped_ranges(ranges, policy):
    if policy not in ("P", "R"):
        raise ValueError("Expected P/R grouping")
    first = 0 if policy == "P" else 1
    groups = [(0,)] if first else []
    groups += [
        tuple(range(i, min(i + 2, len(ranges)))) for i in range(first, len(ranges), 2)
    ]
    return tuple((ranges[g[0]][0], ranges[g[-1]][1]) for g in groups)


def prediction_owners(costs, groups, scheduler="round_robin"):
    if groups not in (1, 2, 4) or not costs:
        raise ValueError("Unsupported WP topology or empty plan")
    if scheduler == "round_robin":
        return tuple(i % groups for i in range(len(costs)))
    if scheduler != "cost":
        raise ValueError("Unknown window scheduler")
    loads, owners = [0] * groups, [0] * len(costs)
    for i in sorted(range(len(costs)), key=lambda i: (-costs[i], i)):
        owner = min(range(groups), key=lambda j: (loads[j], j))
        owners[i] = owner
        loads[owner] += costs[i]
    return tuple(owners)


def owned_windows(count, groups, owner):
    if groups not in (2, 4) or not 0 <= owner < groups or count < 1:
        raise ValueError("Unsupported WP topology")
    return tuple(range(owner, count, groups))


def halo_ranges(frames, count, fraction, offset=0):
    if not math.isfinite(fraction) or not 0 < fraction <= 0.5:
        raise ValueError("Invalid per-side halo/blend fraction")
    halo = max(1, round(frames / count * fraction))
    offsets = seam_offsets(offset, count)
    boundaries = (
        [0]
        + [round(i * frames / count) + offsets[i - 1] for i in range(1, count)]
        + [frames]
    )
    ranges = tuple(
        (
            max(0, start - halo) if i else 0,
            min(frames, stop + halo) if i < count - 1 else frames,
        )
        for i, (start, stop) in enumerate(zip(boundaries, boundaries[1:]))
    )
    edges = (
        [0]
        + [
            edge
            for left, right in zip(ranges, ranges[1:])
            for edge in (right[0], left[1])
        ]
        + [frames]
    )
    if any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError("Halo creates empty exclusive regions or triple overlaps")
    return ranges


def seam_offsets(offset, count):
    offsets = (offset,) * (count - 1) if type(offset) is int else tuple(offset)
    if len(offsets) != count - 1 or any(type(v) is not int for v in offsets):
        raise ValueError("One integer offset is required for each seam")
    return offsets


def independent_boundary_offsets(video, latent_shape, count, overlap):
    """Select each seam in a disjoint native-latent search region."""
    if count not in (3, 4):
        raise ValueError("Independent seams require W3/W4")
    frames = latent_shape[0]
    radius = max(1, frames // 20)
    energy = (
        (video.reshape(frames, -1).float()[1:] - video.reshape(frames, -1).float()[:-1])
        .square()
        .mean(1)
    )
    energy = energy / energy.mean().clamp_min(1e-12)
    offsets = []
    scores = []
    for seam in range(1, count):
        center = round(seam * frames / count)
        candidates = sorted(
            range(-radius, radius + 1), key=lambda delta: (abs(delta), delta)
        )
        costs = torch.stack(
            [
                energy[
                    max(0, center + delta - 2) : min(frames - 1, center + delta + 1)
                ].mean()
                + 0.05 * abs(delta) / radius
                for delta in candidates
            ]
        ).tolist()
        selected = (
            min(range(len(costs)), key=lambda i: costs[i])
            if all(map(math.isfinite, costs))
            else 0
        )
        offsets.append(candidates[selected])
        scores.append(costs)
    offsets = tuple(offsets)
    # The same planner checks crossing, empty cores and triple overlaps.
    n_window_ranges(frames, overlap, count, offsets)
    return offsets, scores


def edge_confidence(length, device):
    distance = torch.arange(1, length + 1, device=device, dtype=torch.float32)
    return torch.minimum(distance, distance.flip(0))


def boundary_offsets(frames, overlap, window_count=2):
    if window_count >= 3:
        ranges = n_window_ranges(frames, overlap, window_count)
        radius = min(max(1, frames // 20), ranges[1][0] - 1, frames - ranges[-2][1] - 1)
        return (0, radius, -radius) if radius > 0 else (0,)
    shared = min(frames - 2, max(1, round(frames * overlap)))
    left = (frames - shared) // 2
    radius = min(max(1, frames // 20), left - 1, frames - shared - left - 1)
    return (0, radius, -radius) if radius > 0 else (0,)


def half_shift_plan(frames, overlap, count, policy, seam):
    if count == 2:
        shared = min(frames - 2, max(1, round(frames * overlap)))
        left = (frames - shared) // 2
    else:
        ranges = n_window_ranges(frames, overlap, count)
        shared = ranges[0][1] - ranges[1][0]
    radius = (
        max(1, shared // 2)
        if seam == "half-overlap"
        else (frames + (count - 1) * shared) // (2 * count)
    )
    offsets = tuple(
        None if mode == "G" else offset
        for mode, offset in zip(policy, (0, radius, -radius, 0), strict=True)
    )
    for offset in set(offsets) - {None}:
        if count == 2:
            if not 0 < left + offset < frames - shared:
                raise ValueError("H3 window offset leaves an empty exclusive region")
        else:
            n_window_ranges(frames, overlap, count, offset)
    return offsets


def boundary_costs(plans, video, audio):
    """Use temporal changes in the last completed scheduler state."""
    frames = next(iter(plans.values())).latent_shape[0]
    v = video.reshape(frames, -1).float()
    channels = next(iter(plans.values())).windows[0].audio.shape[0]
    a = audio.reshape(channels, -1, audio.shape[-1]).float()
    dv = (v[1:] - v[:-1]).square().mean(dim=1)
    da = (a[:, 1:] - a[:, :-1]).square().mean(dim=(0, 2))
    scores = []
    for plan in plans.values():
        (_, stop, _, audio_stop), (start, _, audio_start, _) = plan.ranges
        imbalance = abs(stop - (frames - start)) / frames
        audio_imbalance = abs(audio_stop - (a.shape[1] - audio_start)) / a.shape[1]
        scores.append(
            dv[start - 1 : stop].mean() / dv.mean().clamp_min(1e-12)
            + da[audio_start - 1 : audio_stop].mean() / da.mean().clamp_min(1e-12)
            + 0.5 * (imbalance + audio_imbalance)
            + (audio_stop - audio_start) / a.shape[1]
        )
    return torch.stack(scores)


def choose_boundary(offsets, costs):
    if not all(map(math.isfinite, costs)):
        return 0
    return offsets[min(range(len(costs)), key=costs.__getitem__)]


def _disagreement(left, right):
    left, right = left.float(), right.float()
    return (
        (left - right).norm() / (left.norm() + right.norm()).clamp_min(1e-12)
    ).item()


class WindowPredictions:
    def __init__(
        self,
        windows,
        video_ramp,
        audio_ramp,
        ranges,
        latent_shape,
        video_times,
        audio_times,
        *,
        reuse_workspace=False,
    ):
        self.confidence_fusion = (
            os.getenv("SGLANG_H3_WINDOW_QUALITY") == "confidence-fusion"
        )
        self.ranges = ranges
        self.latent_shape = latent_shape
        self.video_times = video_times
        self.audio_times = audio_times
        self.windows = windows
        self.costs = tuple(
            int(w.branch.static_kwargs["img_position_ids"].shape[1]) ** 2
            for w in windows
        )
        self.owners = prediction_owners(
            self.costs,
            int(os.getenv("SGLANG_H3_WINDOW_PARALLEL", "1")),
            os.getenv("SGLANG_H3_WINDOW_SCHEDULER", "round_robin"),
        )
        self.video_ramp = video_ramp
        self.audio_ramp = audio_ramp
        self.workspace = (
            WindowWorkspace() if reuse_workspace and len(windows) >= 2 else None
        )

    def predict(
        self,
        forward,
        model,
        video,
        audio,
        step,
        slot,
        *,
        profile=False,
        diagnostics=None,
        execution_id=None,
    ):
        group = None
        wp = int(os.getenv("SGLANG_H3_WINDOW_PARALLEL", "1"))
        if wp > 1:
            from sglang.multimodal_gen.runtime.distributed.parallel_state import (
                get_cfg_group,
            )

            group = get_cfg_group()
            if group.world_size != wp:
                raise ValueError("WP transport size differs from resident topology")
            owned = tuple(
                i for i, owner in enumerate(self.owners) if owner == group.rank_in_group
            )
        if os.getenv("SGLANG_H3_R5") == "1":
            from sglang.multimodal_gen.runtime.distributed.parallel_state import (
                get_tp_group,
                get_sp_group,
                get_ulysses_parallel_world_size,
                get_ring_parallel_world_size,
            )
            from .night_a3_audit import write

            tp_group, sp_group = get_tp_group(), get_sp_group()
            ranks = len(os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(","))
            expected_sp = int(os.environ["H3_SP_SIZE"])
            if (
                tp_group.world_size * sp_group.world_size * wp != ranks
                or sp_group.world_size != expected_sp
                or get_ulysses_parallel_world_size() != expected_sp
                or get_ring_parallel_world_size() != 1
            ):
                raise ValueError(
                    "Actual resident topology differs from requested TP/SP/WP"
                )
            write(
                "topology",
                execution_id,
                dict(
                    tp=tp_group.ranks,
                    sp=sp_group.ranks,
                    wp=group.ranks
                    if group is not None
                    else [tp_group.ranks[tp_group.rank_in_group]],
                    owner=group.rank_in_group if group is not None else 0,
                    ulysses=get_ulysses_parallel_world_size(),
                    ring=get_ring_parallel_world_size(),
                ),
            )
        diagnostic_start = None
        if group is not None and profile:
            module = torch.get_device_module(video.device)
            if step == 0:
                module.reset_peak_memory_stats(video.device)
            module.synchronize(video.device)
            diagnostic_start = time.perf_counter()
        local_error = None
        outputs = [None] * len(self.windows)
        order = range(len(self.windows))
        if os.getenv("SGLANG_H3_INTERLEAVE_WINDOWS") == "1":
            if wp != 1:
                raise ValueError("Interleaved windows require one resident group")
            if step % 2:
                order = reversed(order)
        for index in order:
            window = self.windows[index]
            if group is not None and (index not in owned or local_error is not None):
                continue
            try:
                tag = f"h3_window_s{step}_w{index}"
                with maybe_record_function(f"{tag}_prepare", enabled=profile):
                    video_rows = video[
                        window.input_video
                        if window.input_video is not None
                        else window.video
                    ]
                    if window.context is not None:
                        video_rows = torch.cat(
                            (video_rows, video.index_select(0, window.context))
                        )
                    audio_rows = audio.index_select(
                        0,
                        (
                            window.input_audio
                            if window.input_audio is not None
                            else window.audio
                        ).flatten(),
                    )
                    if window.context_audio is not None:
                        channels = window.audio.shape[0]
                        audio_rows = torch.cat(
                            (
                                audio_rows.reshape(channels, -1, audio.shape[-1]),
                                audio.index_select(
                                    0, window.context_audio.flatten()
                                ).reshape(channels, -1, audio.shape[-1]),
                            ),
                            dim=1,
                        ).flatten(0, 1)
                    kwargs = window.branch.forward_kwargs(
                        video_rows=video_rows,
                        audio_rows=audio_rows,
                        step_timesteps=window.timesteps[step],
                        adaln_slot=slot,
                    )
                with maybe_record_function(f"{tag}_dit", enabled=profile):
                    v, a = forward(model, kwargs, step)
                    if window.context is not None:
                        v = v[
                            : (
                                window.input_video
                                if window.input_video is not None
                                else window.video
                            ).stop
                            - (
                                window.input_video
                                if window.input_video is not None
                                else window.video
                            ).start
                        ]
                    if window.context_audio is not None:
                        count = (
                            window.input_audio
                            if window.input_audio is not None
                            else window.audio
                        ).shape[1]
                        a = a.reshape(window.audio.shape[0], -1, a.shape[-1])[
                            :, :count
                        ].reshape(-1, a.shape[-1])
                    if window.crop_video is not None:
                        v = v[window.crop_video]
                        a = a.reshape(window.input_audio.shape[0], -1, a.shape[-1])[
                            :, window.crop_audio
                        ].reshape(-1, a.shape[-1])
                    outputs[index] = (v, a)
            except Exception as error:
                if group is None:
                    raise
                local_error = error
                continue
            if group is not None:
                from sglang.multimodal_gen.runtime.distributed import get_world_rank

                logger.info(
                    "H3 WP execution request=%s rank=%d group=%d step=%d window=%d execution_id=%s:%d:%d",
                    execution_id,
                    get_world_rank(),
                    group.rank_in_group,
                    step,
                    index,
                    execution_id,
                    step,
                    index,
                    main_process_only=False,
                    local_main_process_only=False,
                )
        if group is not None:
            if profile:
                module.synchronize(video.device)
                compute_end = time.perf_counter()
                group.all_reduce(torch.zeros(1, dtype=torch.int32, device=video.device))
                module.synchronize(video.device)
                arrived = time.perf_counter()
            metrics = {}
            outputs = exchange_predictions(
                group,
                outputs,
                self.windows,
                video,
                audio,
                local_error,
                self.owners,
                metrics,
            )
            from .night_a3_audit import write

            write(f"communication-s{step}", execution_id, metrics)
        if group is not None and profile:
            module.synchronize(video.device)
            exchanged = time.perf_counter()
            sent = sum(
                sum(value.numel() * value.element_size() for value in outputs[i])
                for i in owned
            ) * (wp - 1)
            received = sum(
                sum(value.numel() * value.element_size() for value in outputs[i])
                for i in range(len(outputs))
                if i not in owned
            )
            logger.info(
                "H3 WP diagnostic request=%s rank=%d group=%d step=%d receipt=%s",
                execution_id,
                get_world_rank(),
                group.rank_in_group,
                step,
                dict(
                    collective_calls=2 * len(outputs) + 2,
                    exchange="reference_broadcast",
                    owners=self.owners,
                    estimated_attention_cost=self.costs,
                    compute_s=compute_end - diagnostic_start,
                    idle_control_s=arrived - compute_end,
                    communication_control_s=exchanged - arrived,
                    prediction_payload_sent_bytes=sent,
                    prediction_payload_received_bytes=received,
                    denoise_allocator_peak_bytes=module.max_memory_allocated(
                        video.device
                    ),
                    timing_scope="synchronized diagnostic only; payload excludes HCCL overhead; peak excludes final VAE",
                ),
                main_process_only=False,
                local_main_process_only=False,
            )
        if len(outputs) == 1:
            return outputs[0]
        with maybe_record_function(f"h3_window_s{step}_fusion", enabled=profile):
            if self.confidence_fusion:
                return self._fuse_normalized(outputs, video, audio, diagnostics)
            if isinstance(self.video_ramp, tuple):
                return self._fuse_three(outputs, video, audio, diagnostics)
            (left_video, left_audio), (right_video, right_audio) = outputs
            if diagnostics is not None:
                diagnostics.update(
                    video_disagreement=_disagreement(
                        left_video[-self.video_ramp.numel() :],
                        right_video[: self.video_ramp.numel()],
                    ),
                    audio_disagreement=_disagreement(
                        left_audio.reshape(
                            self.windows[0].audio.shape[0], -1, left_audio.shape[-1]
                        )[:, -self.audio_ramp.numel() :],
                        right_audio.reshape(
                            self.windows[0].audio.shape[0], -1, right_audio.shape[-1]
                        )[:, : self.audio_ramp.numel()],
                    ),
                )
            channels = self.windows[0].audio.shape[0]
            if self.workspace is not None:
                video_out, audio_out = self.workspace.outputs(video, audio)
                _blend(left_video, right_video, self.video_ramp, out=video_out)
                _blend(
                    left_audio.reshape(channels, -1, left_audio.shape[-1]).transpose(
                        0, 1
                    ),
                    right_audio.reshape(channels, -1, right_audio.shape[-1]).transpose(
                        0, 1
                    ),
                    self.audio_ramp,
                    out=audio_out.view(channels, -1, audio_out.shape[-1]).transpose(
                        0, 1
                    ),
                )
                return video_out, audio_out
            video_prediction = _blend(left_video, right_video, self.video_ramp)
            audio_prediction = _blend(
                left_audio.reshape(channels, -1, left_audio.shape[-1]).transpose(0, 1),
                right_audio.reshape(channels, -1, right_audio.shape[-1]).transpose(
                    0, 1
                ),
                self.audio_ramp,
            )
            return video_prediction, audio_prediction.transpose(0, 1).flatten(0, 1)

    def _fuse_normalized(self, outputs, video, audio, diagnostics=None):
        channels = self.windows[0].audio.shape[0]
        result = (
            self.workspace.outputs(video, audio)
            if self.workspace is not None
            else tuple(torch.empty_like(x, dtype=torch.float32) for x in (video, audio))
        )
        if diagnostics is not None and len(self.windows) > 1:
            for modality, ramps in enumerate((self.video_ramp, self.audio_ramp)):
                values = [
                    pair[modality]
                    if modality == 0
                    else pair[modality]
                    .reshape(channels, -1, pair[modality].shape[-1])
                    .transpose(0, 1)
                    for pair in outputs
                ]
                diagnostics[
                    "video_disagreement" if modality == 0 else "audio_disagreement"
                ] = [
                    _disagreement(left[-ramp.numel() :], right[: ramp.numel()])
                    for left, right, ramp in zip(values, values[1:], ramps)
                ]
        for modality, out in enumerate(result):
            out.zero_()
            denom = torch.zeros(
                (out.shape[0], 1), device=out.device, dtype=torch.float32
            )
            ramps = self.video_ramp if modality == 0 else self.audio_ramp
            contributions = []
            for index, (window, values) in enumerate(zip(self.windows, outputs)):
                value = values[modality].float()
                if modality == 0:
                    ids = torch.arange(
                        window.video.start, window.video.stop, device=out.device
                    )
                    width = 1
                else:
                    ids = window.audio.flatten()
                    width = channels
                weights = torch.ones(
                    value.shape[0] // width, device=out.device, dtype=torch.float32
                )
                if self.confidence_fusion:
                    # Distances are measured independently on the native AV grids.
                    frame_rows = (self.latent_shape[1] // 2) * (
                        self.latent_shape[2] // 2
                    )
                    weights = (
                        edge_confidence(
                            value.shape[0] // frame_rows, out.device
                        ).repeat_interleave(frame_rows)
                        if modality == 0
                        else edge_confidence(value.shape[0] // width, out.device)
                    )
                else:
                    if index:
                        weights[: ramps[index - 1].numel()] = ramps[index - 1]
                    if index < len(ramps):
                        weights[-ramps[index].numel() :] = 1 - ramps[index]
                weights = weights.repeat(width).unsqueeze(1)
                out.index_add_(0, ids, value * weights)
                denom.index_add_(0, ids, weights)
                if diagnostics is not None:
                    contributions.append((ids, weights))
            if diagnostics is not None:
                diagnostics[
                    "video_fusion_weights" if modality == 0 else "audio_fusion_weights"
                ] = [
                    (weights / denom[ids]).flatten().tolist()
                    for ids, weights in contributions
                ]
            # Coverage and strict positivity are established by the static plan.
            out.div_(denom)
        return result

    def _fuse_three(self, outputs, video, audio, diagnostics):
        if len(outputs) != 3:
            return self._fuse_normalized(outputs, video, audio)
        channels = self.windows[0].audio.shape[0]
        videos = [v for v, _ in outputs]
        audios = [
            a.reshape(channels, -1, a.shape[-1]).transpose(0, 1) for _, a in outputs
        ]
        if diagnostics is not None:
            for name, values, ramps in (
                ("video_disagreement", videos, self.video_ramp),
                ("audio_disagreement", audios, self.audio_ramp),
            ):
                diagnostics[name] = [
                    _disagreement(left[-ramp.numel() :], right[: ramp.numel()])
                    for left, right, ramp in zip(values, values[1:], ramps)
                ]
        buffers = (
            self.workspace.outputs(video, audio)
            if self.workspace is not None
            else (None, None)
        )
        if self.workspace is not None:
            video_out, audio_out = buffers
            _blend_three_into(videos, self.video_ramp, video_out)
            _blend_three_into(
                audios,
                self.audio_ramp,
                audio_out.view(channels, -1, audio.shape[-1]).transpose(0, 1),
            )
            return video_out, audio_out
        video_out = _blend(
            _blend(videos[0], videos[1], self.video_ramp[0]),
            videos[2],
            self.video_ramp[1],
            out=buffers[0],
        )
        audio_out = _blend(
            _blend(audios[0], audios[1], self.audio_ramp[0]),
            audios[2],
            self.audio_ramp[1],
            out=buffers[1].view(channels, -1, audio.shape[-1]).transpose(0, 1)
            if buffers[1] is not None
            else None,
        )
        # Disjoint seams preserve the exclusive center; each lerp's weights sum to one.
        return video_out, audio_out.transpose(0, 1).flatten(0, 1)


def exchange_predictions(
    group, outputs, windows, video, audio, local_error=None, owners=None, metrics=None
):
    # All corresponding ranks exchange in window order using pre-created CFG groups.
    started = time.perf_counter()
    failed = group.all_reduce(
        torch.tensor(
            [int(local_error is not None)], device=video.device, dtype=torch.int32
        )
    )
    if failed.item():
        raise RuntimeError(
            "H3 WP window preparation/forward failed in a resident group"
        ) from local_error
    control_s = time.perf_counter() - started
    packed = os.getenv("SGLANG_H3_PACKED_AV_EXCHANGE") == "1"
    allocated = payload = 0
    allocation_s = 0.0
    exchange_start = time.perf_counter()
    owners = (
        owners
        if owners is not None
        else tuple(i % group.world_size for i in range(len(windows)))
    )
    for index, window in enumerate(windows):
        allocating = time.perf_counter()
        if outputs[index] is None:
            v = torch.empty(
                (window.video.stop - window.video.start, video.shape[-1]),
                device=video.device,
                dtype=torch.float32,
            )
            a = torch.empty(
                (window.audio.numel(), audio.shape[-1]),
                device=audio.device,
                dtype=torch.float32,
            )
            allocated += (v.numel() + a.numel()) * 4
        else:
            for value in outputs[index]:
                allocated += (
                    value.numel()
                    * 4
                    * (
                        int(value.dtype != torch.float32)
                        + int(not value.is_contiguous())
                    )
                )
            v, a = (value.float().contiguous() for value in outputs[index])
        allocation_s += time.perf_counter() - allocating
        payload += (v.numel() + a.numel()) * 4
        if packed:
            allocating = time.perf_counter()
            buffer = torch.cat((v.flatten(), a.flatten()))
            allocated += buffer.numel() * buffer.element_size()
            allocation_s += time.perf_counter() - allocating
            buffer = group.broadcast(buffer, src=owners[index])
            outputs[index] = (
                buffer[: v.numel()].view_as(v),
                buffer[v.numel() :].view_as(a),
            )
        else:
            outputs[index] = (
                group.broadcast(v, src=owners[index]),
                group.broadcast(a, src=owners[index]),
            )
    if metrics is not None:
        metrics.update(
            collective_calls=1 + len(windows) * (1 if packed else 2),
            logical_prediction_bytes=payload,
            explicit_allocation_bytes=allocated,
            allocation_enqueue_s=allocation_s,
            control_wait_s=control_s,
            broadcast_enqueue_s=time.perf_counter() - exchange_start,
            owners=list(owners),
            exchange="packed" if packed else "reference",
            timing_scope="host enqueue and synchronized failure control; no device bandwidth or isolated idle estimate",
        )
    return outputs


class WindowWorkspace:
    """Request-owned prediction buffers, adapted from R04 c2084b8a338e."""

    def __init__(self):
        self.key = None
        self.buffers = None
        self.allocations = 0

    def outputs(self, video, audio):
        stream = (
            torch.get_device_module(video.device).current_stream(video.device)
            if video.device.type != "cpu"
            else None
        )
        if self.key is not None and self.key[0] != stream:
            raise RuntimeError("H3 window workspace requires one consumer stream")
        key = (
            stream,
            tuple((t.shape, t.device, t.dtype, t.stride()) for t in (video, audio)),
        )
        if self.key != key:
            self.buffers = tuple(
                torch.empty(t.shape, dtype=torch.float32, device=t.device)
                for t in (video, audio)
            )
            self.key = key
            self.allocations += 2
        return self.buffers


def _blend_three_into(values, ramps, out):
    left, middle, right = values
    first, second = (ramp.numel() for ramp in ramps)
    seam0 = left.shape[0] - first
    seam1 = left.shape[0] + middle.shape[0] - first - second
    out[:seam0].copy_(left[:-first])
    out[left.shape[0] : seam1].copy_(middle[first:-second])
    out[seam1 + second :].copy_(right[second:])
    # Only disjoint seams need FP32 temporaries; preserve the nested lerp operands.
    for start, count, a, b, ramp in (
        (seam0, first, left[-first:], middle[:first], ramps[0]),
        (seam1, second, middle[-second:], right[:second], ramps[1]),
    ):
        torch.lerp(
            a.float(),
            b.float(),
            ramp.reshape(count, *([1] * (out.ndim - 1))),
            out=out[start : start + count],
        )
    return out


def _blend(left, right, ramp, *, out=None):
    count = ramp.numel()
    weights = ramp.reshape(count, *([1] * (left.ndim - 1)))
    # Both velocities refer to the same x and sigma, so lerp commutes with x0 = x + sigma*v.
    if out is not None:
        start = left.shape[0] - count
        out[:start].copy_(left[:-count])
        torch.lerp(
            left[-count:].float(),
            right[:count].float(),
            weights,
            out=out[start : start + count],
        )
        out[start + count :].copy_(right[count:])
        return out
    center = torch.lerp(left[-count:].float(), right[:count].float(), weights)
    return torch.cat((left[:-count].float(), center, right[count:].float()), dim=0)
