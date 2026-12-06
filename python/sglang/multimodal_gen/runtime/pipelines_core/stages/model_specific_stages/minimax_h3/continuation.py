# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in T2VA latent-tail continuation; one final native AV decode.

Guide/discard/append and cumulative AV geometry adapted from vLLM-Omni #7838:
57176cb794c8fd51b57a74251f42c33bbf25110d, minimax_h3/continuation.py and
packed_sequence.py (Apache-2.0). Upstream credits ComfyUI-Minimax-H3-Continuation:
https://github.com/ttulttul/ComfyUI-Minimax-H3-Continuation
"""

import json
import os
from dataclasses import dataclass
from fractions import Fraction
from functools import partial

import torch

from sglang.multimodal_gen.runtime.distributed import get_world_rank
from sglang.multimodal_gen.runtime.layers.linear import (
    LinearBase,
    UnquantizedLinearMethod,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

from .denoise_loop import MiniMaxH3DenoiseBranch, minimax_h3_denoise_loop
from .packed_sequence import (
    _video_t_grid,
    minimax_h3_packed_sequence,
    minimax_h3_packed_sequence_ref2va_blocks,
)
from .packed_tokens import (
    minimax_h3_unpack_audio_tokens,
    minimax_h3_unpatchify_video_tokens,
)
from .resolved_plan import minimax_h3_plan_from_batch
from .time_request import minimax_h3_video_latent_t

logger = init_logger(__name__)


def _audio_t(frame):
    return round(Fraction(frame * 5, 3))


@dataclass(frozen=True)
class ContinuationWindow:
    start: int
    stop: int
    overlap: int


def plan_continuation_windows(total, window, overlap):
    if any(
        type(v) is not int or v < 5 or v % 17 != 5 for v in (total, window, overlap)
    ):
        raise ValueError("Latent continuation requires integer 17n+5 AV frame grids")
    if not 90 <= window <= 345 or overlap >= window:
        raise ValueError("Continuation window must be 90..345 and exceed overlap")
    stop = min(total, window)
    result = [ContinuationWindow(0, stop, 0)]
    while stop < total:
        start = stop - overlap
        stop = min(total, start + window)
        result.append(ContinuationWindow(start, stop, overlap))
    return result


def _blend_committed_overlap(destination, prediction, *, time_dim):
    length = destination.shape[time_dim]
    if length <= 2:
        return
    weights = torch.linspace(
        0, 1, length, device=destination.device, dtype=torch.float32
    )
    shape = [1] * destination.ndim
    shape[time_dim] = length
    mixed = torch.lerp(destination, prediction, weights.reshape(shape))
    # Keep both endpoints exact, including when a prediction is nonfinite.
    interior = [slice(None)] * destination.ndim
    interior[time_dim] = slice(1, -1)
    interior = tuple(interior)
    destination[interior].copy_(
        torch.where(
            torch.isfinite(mixed[interior]), mixed[interior], destination[interior]
        )
    )
    last = [slice(None)] * destination.ndim
    last[time_dim] = -1
    last = tuple(last)
    destination[last].copy_(
        torch.where(
            torch.isfinite(prediction[last]), prediction[last], destination[last]
        )
    )


def run_latent_continuation(stage, batch, server_args):
    from .stages.denoising import (
        _precompute_refined_prompt_embeds,
        _precompute_rope_cache,
        _resolve_denoise_model,
        _resolve_full_loop_context,
    )

    plan = minimax_h3_plan_from_batch(batch)
    if plan is None or plan.task != "t2va" or plan.materials:
        raise ValueError(
            "Latent continuation supports native T2VA without conditions only"
        )
    backend = (server_args.component_attention_backends or {}).get(
        "transformer", server_args.attention_backend
    ) or "fa"
    if (
        backend.lower() not in ("fa", "laser_attn", "torch_sdpa")
        or server_args.pipeline_config.uses_subblock_attention(server_args)
        or server_args.enable_torch_compile
        or server_args.enable_breakable_cuda_graph
        or stage._cache_dit_requested_for_batch(batch)
        or stage.stochastic_sampling
        or getattr(batch, "rollout", False)
        or batch.sampling_params.enable_spectrum
        or server_args.minimax_h3_ffn_active_fraction != 1.0
        or os.getenv("SGLANG_H3_WINDOW_MODE")
        or os.getenv("SGLANG_H3_QUANT_METHOD", "bf16") != "bf16"
        or os.getenv("SGLANG_H3_QUANT_CAPTURE")
        or os.getenv("SGLANG_H3_QUANT_REPLAY")
    ):
        raise ValueError(
            "Latent continuation requires eager dense BF16 T2VA, cache off, "
            "without windowing, rollout, stochastic sampling or quant replay"
        )
    ctx = _resolve_full_loop_context(batch)
    if ctx.keyframe is not None or ctx.is_ref2va:
        raise ValueError("Latent continuation cannot consume external condition rows")
    sigmas_v = [float(v) for v in ctx.sigmas["video"]]
    sigmas_a = [float(v) for v in ctx.sigmas["audio"]]
    if (
        len(sigmas_v) != 5
        or len(sigmas_a) != 5
        or sigmas_v[0] != 1
        or sigmas_a[0] != 1
        or sigmas_v[-1] != 0
        or sigmas_a[-1] != 0
    ):
        raise ValueError(
            "Latent continuation requires the verified four-update AV schedule"
        )
    windows = plan_continuation_windows(
        int(plan.shape["frame_count"]),
        int(os.getenv("SGLANG_H3_CONTINUATION_WINDOW_FRAMES", "141")),
        int(os.getenv("SGLANG_H3_CONTINUATION_OVERLAP_FRAMES", "22")),
    )
    if ctx.audio_t != _audio_t(
        windows[-1].stop
    ) or ctx.latent_t != minimax_h3_video_latent_t(windows[-1].stop):
        raise ValueError(
            "Prepared AV grid differs from cumulative continuation coverage"
        )
    memory_variant = os.getenv("SGLANG_H3_CONTINUATION_MEMORY", "A0")
    if memory_variant not in ("A0", "A1", "A2", "A3"):
        raise ValueError("Continuation memory must be A0, A1, A2 or A3")
    device = current_platform.get_local_torch_device()
    frame_rows = (ctx.latent_h // 2) * (ctx.latent_w // 2)
    noise_v = ctx.state["initial_video_rows"].reshape(ctx.latent_t, frame_rows, 96)
    noise_a = ctx.state["initial_audio_rows"].reshape(2, ctx.audio_t, 32)
    clean_v = torch.empty(noise_v.shape, dtype=torch.float32, device=device)
    clean_a = torch.empty(noise_a.shape, dtype=torch.float32, device=device)
    committed_v = committed_a = 0
    emb = ctx.embeddings["positive"]
    case = os.getenv("SGLANG_H3_PREPOST_CASE", "P0")
    if case not in ("P0", "P1", "P2"):
        raise ValueError("Supported pre/post cases: P0, P1, P2")
    if case == "P2":
        raise ValueError("P2 index reuse applies to whole-DiT windowing only")
    coordinate_cache = {} if case == "P1" else None
    receipts = []
    blend_overlap = os.getenv("SGLANG_H3_CONTINUATION_BLEND_OVERLAP") == "1"
    anchors = []
    bridge_sources = []
    hooks = []
    count_blocks = os.getenv("SGLANG_H3_COUNT_BLOCKS") == "1"
    block_total = 0

    def count_block(_module, _args):
        nonlocal block_total
        block_total += 1

    stage._maybe_enable_cache_dit_and_torch_compile(4, batch)
    transformer = stage._begin_dit_use(False, batch)
    try:
        model = _resolve_denoise_model(
            transformer,
            device,
            placement_managed=stage._component_residency_manager is not None,
        )
        if (
            getattr(model, "hyperflow", None) is not None
            or model.final_layer._pdd_heads is not None
        ):
            raise ValueError("Latent continuation does not support HyperFlow or PDD")
        if any(
            not isinstance(layer.quant_method, UnquantizedLinearMethod)
            or layer.params_dtype not in (torch.bfloat16, torch.float32)
            for layer in model.modules()
            if isinstance(layer, LinearBase)
        ):
            raise ValueError("Latent continuation requires native BF16/FP32 linears")
        if count_blocks:
            from sglang.multimodal_gen.runtime.models.dits.minimax_h3 import (
                MiniMaxH3DiTBlock,
            )

            hooks = [
                block.register_forward_pre_hook(count_block)
                for block in model.modules()
                if isinstance(block, MiniMaxH3DiTBlock)
            ]
        attn_metadata = None
        if current_platform.is_npu() and backend.lower() == "fa":
            from sglang.multimodal_gen.runtime.layers.attention.backends.ascend_fa import (
                AscendFAMetadataBuilder,
            )

            attn_metadata = AscendFAMetadataBuilder().build(
                attention_backend_config=server_args.attention_backend_config,
                ring_degree=server_args.ring_degree,
            )
        for index, window in enumerate(windows):
            frames = window.stop - window.start
            vt = minimax_h3_video_latent_t(frames)
            a0, a1 = _audio_t(window.start), _audio_t(window.stop)
            overlap_v = (
                minimax_h3_video_latent_t(window.overlap) if window.overlap else 0
            )
            overlap_a = _audio_t(window.start + window.overlap) - a0
            v0 = committed_v - overlap_v
            if a0 + overlap_a != committed_a or v0 < 0:
                raise ValueError(
                    "Continuation guide does not meet the committed AV frontier"
                )
            geometry = dict(
                text_len=int(emb["text_len"]),
                latent_t=vt,
                latent_h=ctx.latent_h,
                latent_w=ctx.latent_w,
                audio_t=a1 - a0,
            )
            guide_v = guide_a = None
            references = []
            if index and memory_variant != "A0":
                references = list(anchors)
                if memory_variant == "A3" and index >= 2:
                    bridge = bridge_sources[index - 2]
                    if bridge["latent_index"] < v0 and bridge["latent_index"] not in {
                        r["latent_index"] for r in references
                    }:
                        references.append(bridge)
                if len(references) > 3 or any(
                    r["latent_index"] >= v0 for r in references
                ):
                    raise ValueError(
                        "Persistent references must precede the local guide"
                    )
            if index == 0:
                packed = minimax_h3_packed_sequence(
                    **geometry,
                    include_keyframe_cond=False,
                    coordinate_cache=coordinate_cache,
                )
            else:
                guide_v = clean_v[v0:committed_v].reshape(-1, 96)
                guide_a = clean_a[:, a0:committed_a].reshape(-1, 32)
                if references:
                    guide_v = torch.cat(
                        [
                            *(
                                clean_v[r["latent_index"]].reshape(-1, 96)
                                for r in references
                            ),
                            guide_v,
                        ]
                    )
                packed = minimax_h3_packed_sequence_ref2va_blocks(
                    **geometry,
                    ref_blocks=[
                        *[
                            dict(
                                kind="latent_anchor",
                                latent_t=1,
                                latent_h=ctx.latent_h,
                                latent_w=ctx.latent_w,
                                ref_audio_t=0,
                                absolute_temporal_position=r[
                                    "absolute_temporal_position"
                                ],
                            )
                            for r in references
                        ],
                        dict(
                            kind="latent_guide",
                            latent_t=overlap_v,
                            latent_h=ctx.latent_h,
                            latent_w=ctx.latent_w,
                            ref_audio_t=overlap_a,
                        ),
                    ],
                    temporal_offset=window.start * (40.0 / 24.0),
                    coordinate_cache=coordinate_cache,
                )
            tags = packed["token_tags"]
            tags[packed["text_pos"].view(-1)] = (
                emb["text_token_tags"].view(-1).to(torch.long)
            )
            positive = MiniMaxH3DenoiseBranch(
                packed=packed,
                text_embeddings=emb["hidden_states"],
                token_tags=tags,
                device=device,
            )
            _precompute_refined_prompt_embeds(
                model, positive, device=device, shared_conditioning=emb
            )
            _precompute_rope_cache(model, positive, device=device)
            initial_v = noise_v[v0 : v0 + vt].reshape(-1, 96).to(device)
            initial_a = noise_a[:, a0:a1].reshape(-1, 32).to(device)
            if guide_v is not None:
                initial_v = torch.cat((guide_v, initial_v))
                initial_a = torch.cat((guide_a, initial_a))
            updates = evaluations = 0
            block_counts = []

            def forward(model, kwargs, step):
                nonlocal evaluations, block_total
                stage.check_cancelled(batch)
                block_total = 0
                output = stage._forward_dit(
                    model,
                    kwargs,
                    step,
                    batch=batch,
                    attn_metadata=attn_metadata,
                    num_steps=4,
                )
                evaluations += 1
                if count_blocks:
                    block_counts.append(block_total)
                return output

            def on_step(_step, _video, _audio):
                nonlocal updates
                updates += 1
                stage.check_cancelled(batch)
                stage.step_profile()

            video, audio = minimax_h3_denoise_loop(
                model=model,
                model_forward=forward,
                positive=positive,
                initial_video_rows=initial_v,
                initial_audio_rows=initial_a,
                keyframe_cond_rows=guide_v,
                audio_ref_rows=guide_a,
                sigmas_video=sigmas_v,
                sigmas_audio=sigmas_a,
                device=device,
                imgvid_cond_noise_aug_for_inference=1.0,
                audio_cond_noise_aug_for_inference=1.0,
                attn_metadata=attn_metadata,
                on_step=on_step,
                step_profiler=partial(stage._profile_denoising_step, batch=batch),
            )
            target_v = video[positive.video_target_slice].reshape(vt, frame_rows, 96)
            target_a = audio[positive.audio_target_slice].reshape(2, a1 - a0, 32)
            if blend_overlap and index:
                _blend_committed_overlap(
                    clean_v[v0:committed_v], target_v[:overlap_v], time_dim=0
                )
                _blend_committed_overlap(
                    clean_a[:, a0:committed_a], target_a[:, :overlap_a], time_dim=1
                )
            clean_v[committed_v : v0 + vt].copy_(target_v[overlap_v:])
            clean_a[:, committed_a:a1].copy_(target_a[:, overlap_a:])
            previous_v = committed_v
            committed_v, committed_a = v0 + vt, a1
            if memory_variant != "A0":
                target_positions = packed["img_position_ids"][
                    packed["img_pos"][positive.update_mask]
                ]
                target_times = target_positions[::frame_rows, 0]

                def source(local_index, role):
                    # Preserve the actual source grid, including its summation order.
                    rgb_offset = round(
                        float(_video_t_grid(vt, 0.0)[local_index]) * 3 / 5
                    )
                    return dict(
                        role=role,
                        source_chunk=index,
                        latent_index=v0 + local_index,
                        source_rgb_frame=window.start + rgb_offset,
                        absolute_temporal_position=float(target_times[local_index]),
                        shape=[frame_rows, 96],
                        dtype=str(clean_v.dtype),
                        clean_receipt=f"{batch.request_id}:chunk{index}:latent{v0 + local_index}:committed",
                    )

                if index == 0:
                    # Exclude the tail used only as the next chunk's overlap guide.
                    tail = (
                        minimax_h3_video_latent_t(windows[1].overlap)
                        if len(windows) > 1
                        else 0
                    )
                    available = vt - tail
                    if available < 3:
                        raise ValueError(
                            "First chunk has too few committed anchor frames"
                        )
                    anchors = [source(1, "G0")]
                    if memory_variant in ("A2", "A3"):
                        anchors.append(source(max(2, available // 2), "G1"))
                bridge_local = overlap_v + (committed_v - previous_v) // 2
                bridge_sources.append(source(bridge_local, "bridge"))
            receipt = dict(
                chunk=index,
                frames=[window.start, window.stop],
                audio_grid=[a0, a1],
                blend_overlap=blend_overlap,
                guide_video_t=overlap_v,
                guide_audio_t=overlap_a,
                media_origin=float(emb["text_len"]) + window.start * (40.0 / 24.0),
                committed_video_t=committed_v,
                committed_audio_t=committed_a,
                scheduler_updates=updates,
                dit_evaluations=evaluations,
                blocks_per_forward=block_counts,
                memory_variant=memory_variant,
                persistent_references=references,
                persistent_reference_tokens=len(references) * frame_rows,
            )
            positions = packed["img_position_ids"]
            target_pos = packed["img_pos"][positive.update_mask]
            receipt["target_video_rope"] = [
                float(positions[target_pos[0], 0]),
                float(positions[target_pos[-1], 0]),
            ]
            if index:
                guide_pos = packed["img_pos"][~positive.update_mask][
                    -overlap_v * frame_rows :
                ]
                receipt["guide_video_rope"] = [
                    float(positions[guide_pos[0], 0]),
                    float(positions[guide_pos[-1], 0]),
                ]
                guide_audio_pos = packed["audio_pos"][~positive.audio_update_mask]
                receipt["guide_audio_rope"] = [
                    float(positions[guide_audio_pos[0], 0]),
                    float(positions[guide_audio_pos[-1], 0]),
                ]
            receipts.append(receipt)
            logger.info(
                "H3 latent continuation request=%s rank=%d receipt=%s",
                batch.request_id,
                get_world_rank(),
                receipt,
                main_process_only=False,
                local_main_process_only=False,
            )
            # Release this packed workspace before allocating the next one.
            del positive, initial_v, initial_a, video, audio, target_v, target_a
        if (committed_v, committed_a) != (ctx.latent_t, ctx.audio_t):
            raise RuntimeError("Latent continuation produced incomplete AV coverage")
        batch.latents = minimax_h3_unpatchify_video_tokens(
            clean_v.reshape(-1, 96),
            latent_shape=[ctx.latent_t, ctx.latent_h // 2, ctx.latent_w // 2, 24],
            patch_size=[1, 2, 2],
        )
        batch.audio_latents = minimax_h3_unpack_audio_tokens(
            clean_a.reshape(-1, 32),
            audio_t=ctx.audio_t * 2,
            audio_channel=2,
        )
        if os.getenv("SGLANG_H3_NIGHT_AUDIT"):
            from .night_a3_audit import write

            write(
                "geometry",
                batch.request_id,
                dict(
                    geometry=dict(
                        chunks=[
                            {
                                key: value
                                for key, value in row.items()
                                if key not in ("blocks_per_forward",)
                            }
                            for row in receipts
                        ]
                    )
                ),
            )
        batch.extra["minimax_h3_continuation_receipt"] = receipts
        if os.getenv("SGLANG_H3_CONTINUATION_RECEIPTS") == "1":
            logger.info(
                "H3_CONTINUATION_RECEIPT %s",
                json.dumps(
                    dict(
                        request_id=batch.request_id,
                        rank=get_world_rank(),
                        chunks=receipts,
                    )
                ),
                main_process_only=False,
                local_main_process_only=False,
            )
        logger.info(
            "H3 denoise execution request=%s rank=%d scheduler_updates=%d dit_evaluations=%d",
            batch.request_id,
            get_world_rank(),
            sum(r["scheduler_updates"] for r in receipts),
            sum(r["dit_evaluations"] for r in receipts),
            main_process_only=False,
            local_main_process_only=False,
        )
        if get_world_rank() == 0:
            logger.info(
                "H3 denoise mode=latent-continuation scheduler_updates=%d dit_evaluations=%d "
                "request=%s phase=request policy=- sigma_video=%s sigma_audio=%s",
                sum(r["scheduler_updates"] for r in receipts),
                sum(r["dit_evaluations"] for r in receipts),
                batch.request_id,
                sigmas_v,
                sigmas_a,
            )
            if count_blocks:
                counts = [n for r in receipts for n in r["blocks_per_forward"]]
                logger.info(
                    "H3 block executions request=%s cfg_forwards=%d cache_mounted=False blocks_per_forward=%s",
                    batch.request_id,
                    len(counts),
                    counts,
                )
    finally:
        anchors.clear()
        bridge_sources.clear()
        if coordinate_cache is not None:
            coordinate_cache.clear()
        for hook in hooks:
            hook.remove()
        stage._finish_active_component_use()
