# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import torch

from .denoise_loop import MiniMaxH3DenoiseBranch
from .packed_sequence import minimax_h3_packed_sequence


def window_ranges(
    frames: int, count: int, offset: int = 0
) -> tuple[tuple[int, int], ...]:
    if not 2 <= count < frames:
        raise ValueError(
            f"Cannot fit {count} overlapping windows in {frames} latent frames"
        )
    # W2 was measured with overlap relative to the full timeline.
    overlap = max(1, round(frames * 0.08 / (1 if count == 2 else count)))
    if count == 2:
        starts = ((frames - overlap) // 2 + offset,)
    else:
        starts = tuple(
            min(
                max(round(i * frames / count) - overlap // 2, 1 + (i - 1) * overlap),
                frames - 1 - (count - i) * overlap,
            )
            + offset
            for i in range(1, count)
        )
    stops = tuple(start + overlap for start in starts)
    if (
        starts[0] <= 0
        or stops[-1] >= frames
        or any(stop > start for stop, start in zip(stops, starts[1:]))
    ):
        raise ValueError(
            "MiniMax H3 window offset leaves an empty edge or triple overlap"
        )
    return tuple(zip((0, *starts), (*stops, frames)))


@dataclass
class _Window:
    video: slice
    audio: torch.Tensor
    branch: MiniMaxH3DenoiseBranch
    timesteps: list


def _ramps(ranges, fusion, device):
    ramps = []
    for (left_start, left_stop), (right_start, right_stop) in zip(ranges, ranges[1:]):
        length = left_stop - right_start
        index = torch.arange(length, dtype=torch.float32, device=device)
        ramp = (index + 0.5) / length
        if fusion == "cosine":
            ramp = 0.5 * (1 - torch.cos(math.pi * ramp))
        elif fusion == "confidence-fusion":
            left = torch.minimum(index + right_start - left_start + 1, length - index)
            right = torch.minimum(index + 1, right_stop - right_start - index)
            ramp = right / (left + right)
        ramps.append(ramp)
    return tuple(ramps)


def _step_plan(frames, count, policy, seam):
    center = window_ranges(frames, count)
    overlap = center[0][1] - center[1][0]
    radius = min(max(1, frames // 20), center[1][0] - 1, frames - center[-2][1] - 1)
    offsets = {"shifted": radius, "fixed": 0, "half-overlap": max(1, overlap // 2)}
    offsets["half-window"] = (frames + (count - 1) * overlap) // (2 * count)
    if seam not in offsets:
        raise ValueError(f"Unknown MiniMax H3 seam policy: {seam}")
    radius = offsets[seam]
    plan = tuple(
        None if mode == "G" else offset
        for mode, offset in zip(policy, (0, radius, -radius, 0), strict=True)
    )
    if seam in ("half-overlap", "half-window"):
        for offset in dict.fromkeys(plan):
            if offset is None:
                continue
            ranges = window_ranges(frames, count, offset)
            if any(left[1] >= right[0] for left, right in zip(ranges, ranges[2:])):
                raise ValueError(
                    f"{seam} shift leaves a window without an exclusive region"
                )
    return plan


def _blend_into(values, ramps, output):
    start = 0
    for index, value in enumerate(values):
        left = ramps[index - 1].numel() if index else 0
        right = ramps[index].numel() if index < len(ramps) else 0
        stop = start + value.shape[0]
        output[start + left : stop - right].copy_(value[left : value.shape[0] - right])
        if right:
            ramp = ramps[index].reshape(right, *([1] * (output.ndim - 1)))
            torch.lerp(
                value[-right:].float(),
                values[index + 1][:right].float(),
                ramp,
                out=output[stop - right : stop],
            )
        start = stop - right


def prepare_window_predictor(
    *,
    packed,
    tags,
    text_embeddings,
    latent_shape,
    audio_t,
    count,
    sigmas,
    device,
    prepare_branch,
    forward,
    full_branch,
    receipts=None,
):
    policy = os.getenv("SGLANG_H3_WINDOW_POLICY")
    if policy is None:
        global_steps = int(os.getenv("SGLANG_H3_WINDOW_GLOBAL_STEPS", "0"))
        if not 0 <= global_steps <= 4:
            raise ValueError("MiniMax H3 global window steps must be between 0 and 4")
        policy = "G" * global_steps + "L" * (4 - global_steps)
    if len(policy) != 4 or set(policy) - {"G", "L"}:
        raise ValueError("MiniMax H3 window policy must contain four G/L steps")
    seam = os.getenv("SGLANG_H3_SEAM_POLICY", "shifted")
    fusion = os.getenv("SGLANG_H3_WINDOW_QUALITY", "linear")
    if fusion not in ("linear", "cosine", "confidence-fusion"):
        raise ValueError(f"Unknown MiniMax H3 window fusion: {fusion}")
    if fusion == "confidence-fusion" and (seam, policy, count) not in (
        ("fixed", "LLLL", 3),
        ("fixed", "LLLL", 4),
    ):
        raise ValueError("Confidence fusion requires fixed W3 or W4 with LLLL")
    frames, height, width = latent_shape
    frame_rows = packed["img_pos"].numel() // frames
    audio_pos = packed["audio_pos"].reshape(-1, audio_t)
    audio_ids = torch.arange(audio_pos.numel()).reshape_as(audio_pos)
    positions = packed["img_position_ids"]
    video_times = positions[packed["img_pos"][::frame_rows], 0]
    audio_times = positions[audio_pos[0], 0]
    offsets = _step_plan(frames, count, policy, seam)
    plans = {}

    for offset in dict.fromkeys(offsets):
        if offset is None:
            continue
        video_ranges = window_ranges(frames, count, offset)
        audio_ranges = tuple(
            (
                0
                if start == 0
                else int(torch.searchsorted(audio_times, video_times[start])),
                audio_t
                if stop == frames
                else int(torch.searchsorted(audio_times, video_times[stop])),
            )
            for start, stop in video_ranges
        )
        for index, (a_start, a_stop) in enumerate(audio_ranges):
            if (
                a_start >= a_stop
                or (
                    index
                    and not audio_ranges[index - 1][0]
                    < a_start
                    < audio_ranges[index - 1][1]
                    < a_stop
                )
                or (
                    index > 1
                    and a_start
                    < audio_ranges[index - 2][1]
                    + (seam in ("half-overlap", "half-window"))
                )
            ):
                raise ValueError(
                    "MiniMax H3 window geometry requires disjoint audio seams"
                )
        windows = []
        for (v_start, v_stop), (a_start, a_stop) in zip(video_ranges, audio_ranges):
            video = slice(v_start * frame_rows, v_stop * frame_rows)
            audio = audio_ids[:, a_start:a_stop]
            layout = minimax_h3_packed_sequence(
                text_len=packed["txt_len"],
                latent_t=v_stop - v_start,
                latent_h=height,
                latent_w=width,
                audio_t=a_stop - a_start,
                include_keyframe_cond=False,
            )
            local = torch.cat(
                (layout["text_pos"], layout["audio_pos"], layout["img_pos"])
            )
            source = torch.cat(
                (
                    packed["text_pos"],
                    audio_pos[:, a_start:a_stop].flatten(),
                    packed["img_pos"][video],
                )
            )
            # Keep the original multimodal positions when repacking physical rows.
            layout["img_position_ids"][local] = positions[source]
            layout["token_tags"][local] = tags[source]
            branch = MiniMaxH3DenoiseBranch(
                packed=layout,
                text_embeddings=text_embeddings,
                token_tags=layout["token_tags"],
                device=device,
            )
            timesteps = branch.prepare_timestep_plan(
                video_timesteps=[1.0 - s for s in sigmas["video"][:-1]],
                audio_timesteps=[1.0 - s for s in sigmas["audio"][:-1]],
                imgvid_cond_noise_aug=0.0,
                audio_ref_cond_noise_aug=0.0,
            )
            prepare_branch(branch)
            windows.append(
                _Window(video, audio.to(device).contiguous(), branch, timesteps)
            )
        video_ramps = _ramps(video_ranges, fusion, device)
        audio_ramps = _ramps(audio_ranges, fusion, device)
        plans[offset] = (
            windows,
            tuple(r.repeat_interleave(frame_rows) for r in video_ramps),
            audio_ramps,
            dict(
                video_ranges=video_ranges,
                audio_ranges=audio_ranges,
                video_right_weights=[r.tolist() for r in video_ramps],
                audio_right_weights=[r.tolist() for r in audio_ramps],
            )
            if receipts is not None
            else None,
        )

    video_out = audio_out = None
    channels = audio_pos.shape[0]

    def predict(model, video, audio, step, timestep, slot):
        nonlocal video_out, audio_out
        offset = offsets[step]
        if offset is None:
            if receipts is not None:
                receipts.append(dict(step=step, mode="G", dit_evaluations=1))
            kwargs = full_branch.forward_kwargs(
                video_rows=video,
                audio_rows=audio,
                step_timesteps=timestep,
                adaln_slot=slot,
            )
            return forward(model, kwargs, step)
        windows, video_ramps, audio_ramps, geometry = plans[offset]
        video_values, audio_values = [], []
        for window in windows:
            local_timestep = window.timesteps[step]
            if local_timestep.fp32_bits != timestep.fp32_bits:
                raise ValueError(
                    "MiniMax H3 window timestep plan differs from the full plan"
                )
            kwargs = window.branch.forward_kwargs(
                video_rows=video[window.video],
                audio_rows=audio.index_select(0, window.audio.flatten()),
                step_timesteps=local_timestep,
                adaln_slot=slot,
            )
            v, a = forward(model, kwargs, step)
            video_values.append(v)
            audio_values.append(a.reshape(channels, -1, a.shape[-1]).transpose(0, 1))
        if video_out is None:
            video_out = torch.empty_like(video, dtype=torch.float32)
            audio_out = torch.empty_like(audio, dtype=torch.float32)
        _blend_into(video_values, video_ramps, video_out)
        _blend_into(
            audio_values,
            audio_ramps,
            audio_out.view(channels, audio_t, -1).transpose(0, 1),
        )
        if receipts is not None:

            def disagreement(values, ramps):
                return [
                    float(
                        (left[-ramp.numel() :].float() - right[: ramp.numel()].float())
                        .abs()
                        .mean()
                    )
                    for left, right, ramp in zip(values, values[1:], ramps)
                ]

            receipts.append(
                dict(
                    step=step,
                    mode="L",
                    offset=offset,
                    fusion=fusion,
                    dit_evaluations=len(windows),
                    **geometry,
                    video_disagreement=disagreement(video_values, video_ramps),
                    audio_disagreement=disagreement(audio_values, audio_ramps),
                )
            )
        return video_out, audio_out

    return predict
