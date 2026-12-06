# SPDX-License-Identifier: Apache-2.0
"""MiniMax H3 denoise sink for packed-token DiT stepping, CFG-distilled
single-branch execution, and payload validation.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from typing import Any

import torch

from sglang.multimodal_gen.runtime.cache.cache_dit_integration import (
    CacheDitConfig,
    disable_cache_on_transformer,
)
from sglang.multimodal_gen.runtime.distributed import get_world_rank
from sglang.multimodal_gen.runtime.layers.attention.backends.ascend_fa import (
    AscendFAMetadata,
    AscendFAMetadataBuilder,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.cube_sparse_attn import (
    CubeSparseAttentionMetadata,
    CubeSparseAttentionMetadataBuilder,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.component_manager import (
    ComponentUse,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.component_residency_strategies import (
    is_fsdp_managed_module,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import (
    DenoisingStage,
    toggle_quality_fusions,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.constants import (
    MINIMAX_H3_HIGH_QUALITY_CACHE_DIT_PHASES,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.resolved_plan import (
    minimax_h3_plan_from_batch,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.task_profiles import (
    MINIMAX_H3_FL2VA_KEYFRAME_SIGNATURES,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.validators import (
    StageValidators as V,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.validators import (
    VerificationResult,
)
from sglang.multimodal_gen.runtime.platforms import (
    AttentionBackendEnum,
    current_platform,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.runtime.utils.nvtx_pytorch_hooks import maybe_nvtx_range
from sglang.multimodal_gen.runtime.utils.perf_logger import (
    StageProfiler,
    capture_memory_snapshot,
)
from sglang.multimodal_gen.runtime.utils.profiler import maybe_record_function

logger = init_logger(__name__)


def _log_window_parity(batch, point, step, tensors):
    """Record exact values without retaining device tensors across steps."""
    fingerprints = {}
    for name, tensor in tensors.items():
        value = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        fingerprints[name] = (
            str(tensor.dtype),
            list(tensor.shape),
            hashlib.sha256(value.numpy()).hexdigest(),
        )
    logger.info(
        "H3 window parity request=%s rank=%d point=%s step=%d tensors=%s",
        batch.request_id,
        get_world_rank(),
        point,
        step,
        json.dumps(fingerprints, sort_keys=True, separators=(",", ":")),
        main_process_only=False,
        local_main_process_only=False,
    )


_REF2VA_VIDEO_CHAINS = {
    "video.reference_preserve",
    "video_audio.reference_preserve",
}
_REFINED_PROMPT_EMBEDS_KEY = "_minimax_h3_refined_prompt_embeds"


def minimax_h3_condition_noise_aug(sampling: Any) -> tuple[float, float]:
    """Resolve condition timesteps using the model defaults."""

    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.denoise_loop import (
        MINIMAX_H3_AUDIO_REF_COND_TIMESTEP,
        MINIMAX_H3_IMGVID_COND_TIMESTEP,
    )

    imgvid_noise_aug = getattr(
        sampling,
        "imgvid_cond_noise_aug_for_inference",
        None,
    )
    if imgvid_noise_aug is None:
        # The model default uses imgvid noise aug 0.999. A request selecting
        # imgvid noise aug 1.0 still overrides this.
        imgvid_noise_aug = MINIMAX_H3_IMGVID_COND_TIMESTEP
    audio_noise_aug = getattr(
        sampling,
        "audio_cond_noise_aug_for_inference",
        None,
    )
    if audio_noise_aug is None:
        audio_noise_aug = MINIMAX_H3_AUDIO_REF_COND_TIMESTEP
    return float(imgvid_noise_aug), float(audio_noise_aug)


def _image_packed_seq_len(used_rows: int) -> int:
    """Used rows (text + target + references) rounded up to 16, plus 16 rows."""
    return ((used_rows + 15) // 16) * 16 + 16


def _image_branch_inputs(
    embedding: Mapping[str, Any],
    ref_blocks: list[dict[str, Any]],
    latent_h: int,
    latent_w: int,
):
    """Pack one image branch: ref2va block layout (no reference blocks for t2i)."""
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.denoise_loop import (
        PackedBranchInputs,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.packed_sequence import (
        minimax_h3_packed_sequence_ref2va_blocks,
    )

    length = embedding["text_len"]
    hidden, text_tags = embedding["hidden_states"], embedding["text_token_tags"]
    used_rows = length + latent_h * latent_w // 4
    used_rows += sum(block["latent_h"] * block["latent_w"] // 4 for block in ref_blocks)
    packed = minimax_h3_packed_sequence_ref2va_blocks(
        text_len=length,
        latent_t=1,
        latent_h=latent_h,
        latent_w=latent_w,
        audio_t=0,
        ref_blocks=ref_blocks,
        seq_len=_image_packed_seq_len(used_rows),
    )
    tags = packed["token_tags"].clone()
    tags[packed["text_pos"].view(-1)] = text_tags
    return PackedBranchInputs(packed=packed, text_embeddings=hidden, token_tags=tags)


def _validate_keyframe_payload(plan: Any, keyframe: Any) -> None:
    """Reject stale/middle/reordered keyframe payloads at the DiT sink."""

    task = None if plan is None else str(plan.task)
    if task not in {"fl2va", "ref2va"}:
        if keyframe is not None:
            raise ValueError(
                "keyframe condition rows require plan.task='fl2va' or 'ref2va'"
            )
        return
    if keyframe is None:
        if task == "fl2va":
            raise ValueError("fl2va denoising requires encoded keyframe condition rows")
        return
    if not isinstance(keyframe, Mapping):
        raise ValueError("encoded keyframe condition rows must be a mapping")

    semantic_indices = tuple(keyframe.get("semantic_frame_indices") or ())
    if semantic_indices not in MINIMAX_H3_FL2VA_KEYFRAME_SIGNATURES:
        raise ValueError(
            "keyframe denoising requires semantic_frame_indices in "
            f"{MINIMAX_H3_FL2VA_KEYFRAME_SIGNATURES!r}, "
            f"got {semantic_indices!r}"
        )
    frame_count = keyframe.get("frame_count")
    if isinstance(frame_count, bool) or not isinstance(frame_count, int):
        raise ValueError("keyframe payload requires an integer frame_count")
    if frame_count <= 1:
        raise ValueError("keyframe payload frame_count must be greater than one")
    pixel_indices = keyframe.get("pixel_frame_indices")
    expected_pixel_indices = [
        frame_count - 1 if index == -1 else index for index in semantic_indices
    ]
    if pixel_indices != expected_pixel_indices:
        raise ValueError(
            "keyframe denoising requires pixel_frame_indices resolved from the "
            "semantic anchors, "
            f"got {pixel_indices!r} for frame_count={frame_count}"
        )

    entries = keyframe.get("keyframes")
    if (
        not isinstance(entries, list)
        or len(entries) != len(semantic_indices)
        or any(not isinstance(entry, Mapping) for entry in entries)
    ):
        raise ValueError(
            "keyframe denoising requires one encoded keyframe per semantic anchor"
        )
    if [entry.get("frame_index") for entry in entries] != list(semantic_indices):
        raise ValueError("encoded keyframes must remain in semantic anchor order")
    if [
        entry.get("resolved_frame_index") for entry in entries
    ] != expected_pixel_indices:
        raise ValueError(
            "encoded keyframes must carry matching resolved_frame_index values"
        )

    latent_h = int(keyframe.get("latent_h") or 0)
    latent_w = int(keyframe.get("latent_w") or 0)
    rows = keyframe.get("rows")
    expected_rows = len(semantic_indices) * (latent_h // 2) * (latent_w // 2)
    if (
        latent_h <= 0
        or latent_w <= 0
        or not isinstance(rows, torch.Tensor)
        or int(rows.shape[0]) != expected_rows
    ):
        actual_rows = None if not isinstance(rows, torch.Tensor) else int(rows.shape[0])
        raise ValueError(
            "encoded keyframe rows do not match target-canvas blocks: "
            f"expected={expected_rows}, actual={actual_rows}"
        )


def _imgvid_condition_shapes(
    *,
    ref2va_blocks: list[dict[str, int | str]] | None,
    keyframe: Any,
    is_ref2va: bool,
) -> list[tuple[int, int, int]]:
    """Return visual-condition ``(T,H,W)`` in packed anchor-row order."""

    shapes = []
    if isinstance(keyframe, Mapping):
        entries = keyframe.get("keyframes")
        if isinstance(entries, list) and entries:
            shapes.extend(
                (1, int(entry["latent_h"]), int(entry["latent_w"])) for entry in entries
            )
        else:
            latent_h = int(keyframe["latent_h"])
            latent_w = int(keyframe["latent_w"])
            frame_rows = (latent_h // 2) * (latent_w // 2)
            rows = keyframe["rows"]
            if frame_rows <= 0 or int(rows.shape[0]) % frame_rows:
                raise ValueError(
                    "legacy keyframe rows cannot be split into visual-condition frames"
                )
            shapes.extend(
                [(1, latent_h, latent_w)] * (int(rows.shape[0]) // frame_rows)
            )
    if ref2va_blocks is not None:
        for block in ref2va_blocks:
            kind = str(block["kind"])
            if kind == "image":
                shapes.append((1, int(block["latent_h"]), int(block["latent_w"])))
            elif kind in {"video", "video_audio"}:
                shapes.append(
                    (
                        int(block["latent_t"]),
                        int(block["latent_h"]),
                        int(block["latent_w"]),
                    )
                )
        return shapes

    if is_ref2va:
        # ref2va always carries a resolved plan, so ordered blocks are
        # supplied above; reaching here indicates an upstream bug.
        raise ValueError("ref2va visual-condition shapes require ordered blocks")

    return shapes


def _ref2va_payload_entry(
    payload: Any,
    *,
    list_key: str,
    condition_index: int,
    path: str,
) -> Mapping[str, Any]:
    if not isinstance(payload, Mapping):
        raise ValueError(f"{path} is required for ref2va condition rows")
    entries = payload.get(list_key)
    if isinstance(entries, list):
        for entry in entries:
            if (
                isinstance(entry, Mapping)
                and entry.get("condition_index") is not None
                and int(entry["condition_index"]) == int(condition_index)
            ):
                return entry
        if len(entries) == 1 and isinstance(entries[0], Mapping):
            return entries[0]
        raise ValueError(
            f"{path}.{list_key} missing entry for condition_index={condition_index}"
        )
    if payload.get("condition_index") is None or int(payload["condition_index"]) == int(
        condition_index
    ):
        return payload
    raise ValueError(
        f"{path}.{list_key} missing entry for condition_index={condition_index}"
    )


def _cat_optional(rows: list[torch.Tensor]) -> torch.Tensor | None:
    if not rows:
        return None
    return rows[0] if len(rows) == 1 else torch.cat(rows, dim=0)


def _ref2va_ordered_blocks_and_rows(
    *,
    plan: Any,
    ref_image: Any,
    ref_audio: Any,
    ref_video: Any,
) -> tuple[list[dict[str, int | str]], torch.Tensor | None, torch.Tensor | None]:
    blocks: list[dict[str, int | str]] = []
    visual_rows: list[torch.Tensor] = []
    audio_rows: list[torch.Tensor] = []
    for material in plan.materials:
        chain = str(material.material_chain)
        condition_index = int(material.condition_index)
        if chain == "image.target_canvas":
            continue
        if chain == "image.reference_preserve":
            entry = _ref2va_payload_entry(
                ref_image,
                list_key="images",
                condition_index=condition_index,
                path="batch.extra.minimax_h3_reference_image_rows",
            )
            blocks.append(
                {
                    "kind": "image",
                    "latent_h": int(entry["latent_h"]),
                    "latent_w": int(entry["latent_w"]),
                }
            )
            visual_rows.append(entry["rows"])
        elif chain == "audio":
            entry = _ref2va_payload_entry(
                ref_audio,
                list_key="audios",
                condition_index=condition_index,
                path="batch.extra.minimax_h3_reference_audio_rows",
            )
            ref_audio_t = int(entry["ref_audio_t"])
            blocks.append({"kind": "audio", "ref_audio_t": ref_audio_t})
            if ref_audio_t > 0:
                audio_rows.append(entry["rows"])
        elif chain in _REF2VA_VIDEO_CHAINS:
            video_entry = _ref2va_payload_entry(
                ref_video,
                list_key="videos",
                condition_index=condition_index,
                path="batch.extra.minimax_h3_reference_video_rows",
            )
            audio_entry = _ref2va_payload_entry(
                ref_audio,
                list_key="audios",
                condition_index=condition_index,
                path="batch.extra.minimax_h3_reference_audio_rows",
            )
            ref_audio_t = int(audio_entry["ref_audio_t"])
            blocks.append(
                {
                    "kind": (
                        "video_audio"
                        if chain == "video_audio.reference_preserve"
                        else "video"
                    ),
                    "ref_audio_t": ref_audio_t,
                    "latent_t": int(video_entry["latent_t"]),
                    "latent_h": int(video_entry["latent_h"]),
                    "latent_w": int(video_entry["latent_w"]),
                }
            )
            visual_rows.append(video_entry["rows"])
            if ref_audio_t > 0:
                audio_rows.append(audio_entry["rows"])
        else:
            raise ValueError(f"unsupported ref2va material chain {chain!r}")
    return blocks, _cat_optional(visual_rows), _cat_optional(audio_rows)


def _resolve_denoise_model(
    transformer: Any,
    device: torch.device,
    *,
    placement_managed: bool = False,
) -> Any:
    """Resolve the DiT module and place it for denoise.

    ComponentManager and FSDP own their device placement; move only unmanaged
    plain modules.
    """
    model = getattr(transformer, "model", transformer)
    if placement_managed or is_fsdp_managed_module(model):
        if model.training:
            model.eval()
        return model
    return model.to(device).eval()


def _build_cube_attn_metadata(
    server_args: ServerArgs,
    *,
    packed: dict[str, Any],
    num_steps: int,
    device: torch.device,
) -> CubeSparseAttentionMetadata | None:
    """Build cube sparse attention metadata when that backend is selected."""
    transformer_backend = (server_args.component_attention_backends or {}).get(
        "transformer", server_args.attention_backend
    )
    if str(transformer_backend).lower() != "cube_sparse_attn":
        return None

    config = server_args.attention_backend_config or {}
    local_cube_size = config.get("local_cube_size")
    topk_ratio_list = config.get("topk_ratio_list")
    if not local_cube_size or not topk_ratio_list:
        raise ValueError(
            "cube_sparse_attn requires --attention-backend-config with "
            "local_cube_size and topk_ratio_list"
        )
    metadata = CubeSparseAttentionMetadataBuilder().build(
        packed=packed,
        local_cube_size=local_cube_size,
        topk_ratio_list=topk_ratio_list,
        num_steps=num_steps,
        device=device,
    )
    logger.debug(
        "cube sparse attention enabled: local_cube_size=%s "
        "topk_ratio_list(len=%d, min=%.4f, max=%.4f)",
        list(local_cube_size),
        len(metadata.topk_ratio_list),
        min(metadata.topk_ratio_list),
        max(metadata.topk_ratio_list),
    )
    return metadata


def _precompute_refined_prompt_embeds(
    model: Any,
    positive: Any,
    *,
    device: torch.device,
    shared_conditioning: dict[str, Any] | None = None,
) -> bool:
    """Refine text once for outputs that share the encoded presentation."""
    refine = getattr(model, "refine_prompt_embeds", None)
    if not callable(refine):
        return False

    static_kwargs = positive.static_kwargs
    prompt_embeds = static_kwargs["prompt_embeds"]
    refined = (
        shared_conditioning.get(_REFINED_PROMPT_EMBEDS_KEY)
        if shared_conditioning is not None
        else None
    )
    if refined is None:
        refiner_params = static_kwargs["refiner_packed_seq_params"]
        if isinstance(refiner_params, dict):
            refiner_cu = refiner_params["cu_seqlens_q"]
        else:
            refiner_cu = refiner_params.cu_seqlens_q
        with torch.inference_mode():
            refined = refine(prompt_embeds, refiner_cu, device=device)
    if not torch.is_tensor(refined):
        raise TypeError("MiniMax H3 refine_prompt_embeds must return a torch.Tensor")
    if int(refined.shape[0]) != int(prompt_embeds.shape[0]):
        raise ValueError(
            "MiniMax H3 refined prompt row count changed: "
            f"{int(prompt_embeds.shape[0])} -> {int(refined.shape[0])}"
        )
    if shared_conditioning is not None:
        shared_conditioning.setdefault(_REFINED_PROMPT_EMBEDS_KEY, refined)
    static_kwargs["prompt_embeds"] = refined
    static_kwargs["refined_prompt_embeds_length"] = int(refined.shape[0])
    return True


def _precompute_rope_cache(
    model: Any,
    positive: Any,
    *,
    device: torch.device,
) -> bool:
    """Move request-static RoPE construction out of the denoise hot loop."""
    build = getattr(model, "build_rope_cache", None)
    if not callable(build):
        return False
    static_kwargs = positive.static_kwargs
    with torch.inference_mode():
        static_kwargs["rope_cache"] = build(
            static_kwargs["img_position_ids"],
            device=device,
        )
    return True


def _high_quality_steps_computation_mask(num_inference_steps: int) -> list[int]:
    # 1 runs the DiT stack, 0 reuses the cached residual; the final step always runs
    mask = [1] * num_inference_steps
    for start, end, period in MINIMAX_H3_HIGH_QUALITY_CACHE_DIT_PHASES:
        for step in range(start, min(end, num_inference_steps)):
            mask[step] = int((step - start) % period == period - 1)
    mask[-1] = 1
    return mask


class MiniMaxH3DenoisingStage(DenoisingStage):
    def __init__(
        self,
        transformer,
        pipeline=None,
        stochastic_sampling: bool = False,
        transformer_2=None,
    ) -> None:
        # transformer_2: the Ref2VA DiT of a fl2va+ref2va server, which
        # denoises the ref2va requests
        super().__init__(
            transformer=transformer,
            scheduler=None,
            pipeline=pipeline,
            transformer_2=transformer_2,
        )
        # the release's few-step re-noising update (release metadata)
        self.stochastic_sampling = stochastic_sampling
        self._minimax_h3_quality = "exact"
        self._minimax_h3_cache_mode: str | None = None
        self._mounted_fusion_quality: str | None = None

    def component_uses(
        self, server_args: ServerArgs, stage_name: str | None = None
    ) -> list[ComponentUse]:
        pipeline = self.pipeline() if self.pipeline else None
        if pipeline is not None and not pipeline.is_video_pipeline:
            # Image releases have no residency plan: a plain DiT use, with no
            # phase, prefetch or keep-ready-after-request policy.
            return [ComponentUse(self._component_stage_name(stage_name), "transformer")]
        uses = super().component_uses(server_args, stage_name)
        if self.transformer_2 is None:
            return uses
        # fl2va+ref2va: only the request says which DiT it runs, so the manager
        # must not prefetch the first one declared. Under the automatic policy
        # the DiT that ran last stays on the GPU; _begin_dit_use releases it
        # when a request runs the other one.
        keep_ready = server_args.performance_mode == "auto"
        return [
            (
                replace(
                    use,
                    allow_prefetch=False,
                    keep_ready_after_request=keep_ready
                    and server_args.explicit_residency_mode(use.component_name) is None,
                )
                if use.component_name in ("transformer", "transformer_2")
                else use
            )
            for use in uses
        ]

    def _owns_compile_warmup_lifecycle(self) -> bool:
        return True

    def _cache_dit_requested(self) -> bool:
        return (
            getattr(self, "_minimax_h3_quality", "exact") == "high"
            or super()._cache_dit_requested()
        )

    def _maybe_enable_cache_dit(
        self, num_inference_steps: int | tuple[int, int], batch: Req
    ) -> None:
        quality = getattr(batch.sampling_params, "quality", "lossless")
        explicit_fields = getattr(batch.sampling_params, "_explicit_fields", ())
        enable_override = batch.sampling_params.enable_cache_dit
        generic_enabled = (
            super()._cache_dit_requested()
            if enable_override is None
            else enable_override
        )
        generic_requested = generic_enabled and "quality" not in explicit_fields
        if enable_override is False:
            # The per-request kill switch wins over quality="high".
            desired_mode = None
        elif batch.sampling_params.enable_spectrum:
            # Spectrum skips the block stack; Cache-DiT wraps those blocks.
            desired_mode = None
        elif quality == "high":
            desired_mode = "high"
        else:
            desired_mode = "generic" if generic_requested else None
        current_mode = getattr(self, "_minimax_h3_cache_mode", None)
        self._minimax_h3_quality = quality

        if self.server_args.enable_breakable_cuda_graph:
            if desired_mode is not None:
                super()._maybe_enable_cache_dit(num_inference_steps, batch)
            return

        # H3 is monolithic-only, and the scheduler executes one worker batch at
        # a time. Combined with `quality` in the dynamic-batch signature, this
        # makes the process-wide hook transition safe at this batch boundary.
        if self._cache_dit_enabled and current_mode != desired_mode:
            # Unmount first: the blocks must stay preserved for as long as
            # Cache-DiT still holds references to their inputs. Settle the state
            # fields before restoring the in-place path, so a failure there
            # costs throughput rather than leaving the stage inconsistent.
            self._unmount_cache_dit()
            self._minimax_h3_cache_mode = None
            self._set_cache_dit_input_preservation(False)

        if desired_mode is None:
            return

        # Arm before delegating whenever this H3 stage requests caching,
        # without predicting whether the parent will accept the mount.
        # cache_dit.enable_cache swaps `blocks` for a single CachedBlocks
        # wrapper, so the real blocks are only reachable beforehand -- and a
        # wrong prediction would hand Cache-DiT unpreserved blocks, whose
        # residuals read as zero, which is silent. Arming is one boolean per
        # block and nothing runs before the parent decides, so guessing
        # conservatively costs approximately nothing.
        was_enabled = self._cache_dit_enabled
        if not was_enabled:
            self._set_cache_dit_input_preservation(True)
        try:
            super()._maybe_enable_cache_dit(num_inference_steps, batch)
        except Exception:
            if not was_enabled:
                self._disarm_after_failed_mount()
            raise

        if self._cache_dit_enabled:
            self._minimax_h3_cache_mode = desired_mode
        elif not was_enabled:
            # The parent declined to mount, for example because breakable
            # CUDA graphs are enabled or this is an ordinary warmup. Nothing
            # holds the block inputs, so go back to the in-place path.
            self._set_cache_dit_input_preservation(False)

    def _disarm_after_failed_mount(self) -> None:
        """Restore the in-place path only once Cache-DiT is confirmed gone.

        cache_dit.enable_cache swaps the block list before the rest of the mount
        runs, so a later failure can leave caching attached. Disarming then
        would hand Cache-DiT unpreserved blocks and silently reproduce the
        zero-residual bug, so if the unmount does not succeed we stay armed and
        pay throughput instead.
        """
        try:
            self.transformer = disable_cache_on_transformer(self.transformer)
        except Exception:
            logger.warning(
                "Could not unmount Cache-DiT after a failed mount; leaving "
                "MiniMax-H3 input preservation on",
                exc_info=True,
            )
            return
        # The parent may have flipped these before failing; leaving them set
        # would send the next request down the refresh path with nothing
        # mounted.
        self._cache_dit_enabled = False
        self._cache_dit_active_key = None
        self._minimax_h3_cache_mode = None
        self._set_cache_dit_input_preservation(False)

    def _set_cache_dit_input_preservation(self, enabled: bool) -> None:
        """Flip input preservation on the H3 model, failing closed.

        Skipping this silently would put us back where this stage started: cache
        mounted, residuals reading as zero, no hits and nothing logged. If the
        model cannot be reached, that is a wiring bug and should surface here.
        """
        model = self.transformer
        for _ in range(4):  # unwrap compile/parallel wrappers, if any
            if hasattr(model, "set_cache_dit_input_preservation"):
                break
            inner = getattr(model, "_orig_mod", None) or getattr(model, "module", None)
            if inner is None:
                break
            model = inner
        setter = getattr(model, "set_cache_dit_input_preservation", None)
        if not callable(setter):
            raise TypeError(
                "MiniMax-H3 Cache-DiT requires set_cache_dit_input_preservation() "
                f"on the transformer, but {type(self.transformer).__name__} does "
                "not expose it"
            )
        setter(enabled)

    def _cache_dit_scm_masks(
        self, primary_num_steps: int, secondary_num_steps: int | None = None
    ) -> tuple[str, str, list[int] | None, list[int] | None]:
        if getattr(self, "_minimax_h3_quality", "exact") == "high":
            return (
                "none",
                "static",
                _high_quality_steps_computation_mask(primary_num_steps),
                None,
            )
        return super()._cache_dit_scm_masks(primary_num_steps, secondary_num_steps)

    def _build_cache_dit_config(
        self,
        num_inference_steps: int,
        steps_computation_mask: list[int] | None,
        scm_policy: str,
        *,
        secondary: bool = False,
    ) -> CacheDitConfig:
        if secondary or getattr(self, "_minimax_h3_quality", "exact") != "high":
            return super()._build_cache_dit_config(
                num_inference_steps,
                steps_computation_mask,
                scm_policy,
                secondary=secondary,
            )
        # the static mask decides every step, so the residual threshold and the
        # consecutive-reuse cap are never consulted
        return CacheDitConfig(
            enabled=True,
            Fn_compute_blocks=1,
            Bn_compute_blocks=0,
            max_warmup_steps=MINIMAX_H3_HIGH_QUALITY_CACHE_DIT_PHASES[0][0],
            residual_diff_threshold=0.0,
            max_continuous_cached_steps=-1,
            enable_taylorseer=False,
            taylorseer_order=1,
            num_inference_steps=num_inference_steps,
            steps_computation_mask=steps_computation_mask,
            steps_computation_policy=scm_policy,
        )

    @torch.no_grad()
    def _maybe_toggle_quality_fusions(self, batch: Req) -> None:
        quality = getattr(getattr(batch, "sampling_params", None), "quality", None)
        if quality is None or quality == self._mounted_fusion_quality:
            return
        toggle_quality_fusions([self.transformer], quality)
        self._mounted_fusion_quality = quality

    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        self._maybe_toggle_quality_fusions(batch)
        try:
            with self._offload_for_torch_compile_warmup(batch):
                return self._forward_native(batch, server_args)
        finally:
            for name in ("transformer", "transformer_2"):
                model = getattr(self, name, None)
                if model is not None and hasattr(model, "finish_adaln_request"):
                    model.finish_adaln_request()

    def _forward_native(self, batch: Req, server_args: ServerArgs) -> Req:
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.constants import (
            MINIMAX_H3_DENOISE_STATE_EXTRA_KEY,
            MINIMAX_H3_SIGMAS_EXTRA_KEY,
            MINIMAX_H3_TEXT_EMBEDDINGS_EXTRA_KEY,
        )

        if MINIMAX_H3_TEXT_EMBEDDINGS_EXTRA_KEY in batch.extra:
            for required in (
                MINIMAX_H3_DENOISE_STATE_EXTRA_KEY,
                MINIMAX_H3_SIGMAS_EXTRA_KEY,
            ):
                if required not in batch.extra:
                    raise ValueError(
                        f"direct full-loop denoise requires batch.extra[{required!r}]"
                    )
            plan = minimax_h3_plan_from_batch(batch)
            continuation = os.getenv("SGLANG_H3_LATENT_CONTINUATION", "0")
            if continuation not in ("0", "1"):
                raise ValueError("SGLANG_H3_LATENT_CONTINUATION must be 0 or 1")
            if continuation == "1" and not batch.is_warmup:
                from ..continuation import run_latent_continuation

                run_latent_continuation(self, batch, server_args)
            elif plan is not None and plan.output_modality == "image":
                self._run_image_loop(batch, plan, server_args)
            else:
                self._run_full_loop(batch, server_args)
            return batch
        if (
            batch.latents is not None
            or batch.audio_latents is not None
            or batch.timestep is not None
            or batch.timesteps is not None
        ):
            raise NotImplementedError(
                "MiniMaxH3DenoisingStage requires the canonical direct pipeline "
                "to populate text embeddings, denoise state, and sigma schedules."
            )
        return batch

    def _run_full_loop(self, batch: Req, server_args: ServerArgs) -> None:
        """Assemble the cfg-distilled positive input and run the full loop.

        The heavy lifting is decomposed into per-phase helpers:
        context/payload resolution, condition-row assembly, packed-layout
        construction, condition noise augmentation, initial-row expansion,
        the denoise loop itself, and output publication.
        """
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.denoise_loop import (
            MiniMaxH3DenoiseBranch,
            _minimax_h3_subblock_video_query_indices,
            minimax_h3_denoise_loop,
        )

        prepost_case = os.getenv("SGLANG_H3_PREPOST_CASE", "P0")
        if prepost_case not in ("P0", "P1", "P2"):
            raise ValueError("Supported pre/post cases: P0, P1, P2")
        coordinate_cache = {} if prepost_case == "P1" else None
        index_cache = {} if prepost_case == "P2" else None
        ctx = _resolve_full_loop_context(batch)
        wp = int(os.getenv("SGLANG_H3_WINDOW_PARALLEL", "1"))
        if wp not in (1, 2, 4):
            raise ValueError("H3 supports WP1/2/4; WP8 remains gated")
        if wp > 1:
            from sglang.srt.hardware_backend.npu.utils import is_ascend_950

            if (
                not current_platform.is_npu()
                or is_ascend_950()
                or server_args.num_gpus not in (8, 16)
                or server_args.tp_size * server_args.sp_degree * wp
                != server_args.num_gpus
                or server_args.tp_size not in (1, 2, 4, 8)
                or server_args.ring_degree != 1
                or server_args.dp_size != 1
                or server_args.cfg_parallel_degree != wp
                or server_args.use_fsdp_inference
                or server_args.dit_cpu_offload
                or server_args.dit_layerwise_offload
                or os.getenv("SGLANG_H3_QUANT_METHOD", "bf16") != "bf16"
                or ctx.plan is None
                or ctx.plan.task != "t2va"
                or ctx.is_ref2va
                or ctx.keyframe is not None
                or batch.do_classifier_free_guidance
            ):
                raise ValueError(
                    "WP requires eight or sixteen A3 NPUs, TP1/2/4/8, fixed resident groups, BF16 T2VA and real CFG disabled"
                )
            if os.getenv("SGLANG_H3_WINDOW_MODE") != "global-local":
                raise ValueError("WP requires explicit windows; no native fallback")

        if not (
            current_platform.is_cuda()
            or current_platform.is_hip()
            or current_platform.is_cpu()
            or current_platform.is_mps()
            or current_platform.is_npu()
            or current_platform.is_xpu()
            or current_platform.is_out_of_tree()
        ):
            raise RuntimeError(
                "MiniMax H3 full-loop denoise requires CPU, CUDA, ROCm, MPS, XPU, "
                "Ascend NPU, or an out-of-tree platform"
            )

        device = current_platform.get_local_torch_device()
        sigmas_video = [float(v) for v in ctx.sigmas["video"]]
        if getattr(self.transformer, "hyperflow", None) is not None:
            if self._cache_dit_requested_for_batch(batch):
                raise ValueError("HyperFlow currently requires Cache-DiT disabled")
        count_blocks = os.getenv("SGLANG_H3_COUNT_BLOCKS") == "1"
        if count_blocks and not hasattr(self, "_research_original_blocks"):
            from sglang.multimodal_gen.runtime.models.dits.minimax_h3 import (
                MiniMaxH3DiTBlock,
            )

            # Cache-DiT replaces the public block list during its first mount.
            self._research_original_blocks = tuple(
                block
                for block in self.transformer.modules()
                if isinstance(block, MiniMaxH3DiTBlock)
            )
        self._maybe_enable_cache_dit_and_torch_compile(
            len(sigmas_video) - 1,
            batch,
        )

        _assemble_condition_rows(ctx)

        emb = ctx.embeddings["positive"]
        subblock_enabled = server_args.pipeline_config.uses_subblock_attention(
            server_args
        )
        packed = _build_packed_layout(
            ctx,
            emb,
            include_video_pos=subblock_enabled,
        )
        tags = packed["token_tags"]
        tags[packed["text_pos"].view(-1)] = (
            emb["text_token_tags"].view(-1).to(torch.long)
        )
        video_query_indices = None
        if subblock_enabled:
            text_video_token_mask = emb.get("text_video_token_mask")
            # Legacy/precomputed presentations may lack this optional
            # provenance. The helper then keeps their Qwen rows dense while
            # retaining packed reference/target video rows as sparse.
            video_query_indices = _minimax_h3_subblock_video_query_indices(
                packed,
                text_video_token_mask,
            )

        sampling = batch.sampling_params
        imgvid_noise_aug, audio_noise_aug = minimax_h3_condition_noise_aug(sampling)
        _apply_condition_noise_aug(
            ctx,
            sampling=sampling,
            imgvid_noise_aug=imgvid_noise_aug,
            audio_noise_aug=audio_noise_aug,
            stochastic_sampling=self.stochastic_sampling,
        )
        attn_metadata = _build_cube_attn_metadata(
            server_args,
            packed=packed,
            num_steps=len(sigmas_video) - 1,
            device=device,
        )
        transformer_backend = (server_args.component_attention_backends or {}).get(
            "transformer", server_args.attention_backend
        )
        if current_platform.is_npu() and (
            transformer_backend is None or transformer_backend.lower() == "fa"
        ):
            attn_metadata = AscendFAMetadataBuilder().build(
                attention_backend_config=server_args.attention_backend_config,
                ring_degree=server_args.ring_degree,
            )

        transformer = self._begin_dit_use(ctx.is_ref2va, batch)
        block_hooks = []
        placement_managed = self._component_residency_manager is not None
        try:
            model = _resolve_denoise_model(
                transformer,
                device,
                placement_managed=placement_managed,
            )
            build_vsa_h3_step_metadata = _maybe_prepare_vsa_h3_step_metadata(
                model=model,
                packed=packed,
                is_ref2va=ctx.is_ref2va,
                latent_shape=(ctx.latent_t, ctx.latent_h, ctx.latent_w),
                server_args=server_args,
                device=device,
            )
            if build_vsa_h3_step_metadata is None:
                from sglang.multimodal_gen.runtime.models.dits.minimax_h3_vdn_attention import (
                    prepare_hybrid_attention_metadata,
                )

                build_vsa_h3_step_metadata = prepare_hybrid_attention_metadata(
                    model=model,
                    packed=packed,
                    latent_shape=(ctx.latent_t, ctx.latent_h, ctx.latent_w),
                    server_args=server_args,
                    device=device,
                )
            if server_args.minimax_h3_ffn_active_fraction < 1.0:
                if (
                    server_args.enable_torch_compile
                    or server_args.enable_breakable_cuda_graph
                    or self._cache_dit_requested_for_batch(batch)
                    or getattr(batch, "rollout", False)
                    or batch.sampling_params.enable_spectrum
                ):
                    raise ValueError(
                        "Selective FFN requires eager execution without caches or rollout"
                    )
            positive = MiniMaxH3DenoiseBranch(
                packed=packed,
                text_embeddings=emb["hidden_states"],
                token_tags=tags,
                video_query_indices=video_query_indices,
                device=device,
                ffn_active_fraction=server_args.minimax_h3_ffn_active_fraction,
            )
            _precompute_refined_prompt_embeds(
                model,
                positive,
                device=device,
                shared_conditioning=emb,
            )
            _precompute_rope_cache(
                model,
                positive,
                device=device,
            )
            mode = (
                None
                if batch.is_warmup and wp == 1
                else os.getenv("SGLANG_H3_WINDOW_MODE")
            )
            window_count = (
                2
                if batch.is_warmup and wp == 1
                else int(os.getenv("SGLANG_H3_WINDOW_COUNT", "2"))
            )
            if window_count not in (2, 3, 4, 5, 6, 8) or (
                window_count >= 3 and mode != "global-local"
            ):
                raise ValueError(
                    "H3 counts 3/4/5/6/8 require global-local mode; count 2 retains legacy modes"
                )
            parity = (
                not batch.is_warmup
                and mode in (None, "repack")
                and os.getenv("SGLANG_H3_WINDOW_PARITY") == "1"
            )
            num_steps = len(sigmas_video) - 1
            evaluations = 0
            updates = 0
            consumer_counts = {}
            if mode is not None or os.getenv("SGLANG_H3_LOG_DENOISE") == "1":
                for layer in model.modules():
                    method = getattr(layer, "quant_method", None)
                    if hasattr(method, "quant_matmul_calls"):
                        method.consumer_weight_format = None
                        consumer_counts[layer.prefix] = (
                            method,
                            method.quant_matmul_calls,
                        )
            producer_counts = {}
            if os.getenv("SGLANG_H3_NPU_SWIGLU_QUANT") == "1":
                for layer in model.modules():
                    method = getattr(layer, "quant_method", None)
                    prefix = getattr(layer, "prefix", "")
                    if prefix.endswith(".mlp.fc2") and hasattr(
                        method, "swiglu_quant_calls"
                    ):
                        producer_counts[prefix] = (method, method.swiglu_quant_calls)

            block_counts = []
            count_blocks = count_blocks and not batch.is_warmup
            block_total = 0

            def count_block(_module, _args):
                nonlocal block_total
                block_total += 1

            def forward_dit(model, kwargs, step):
                nonlocal evaluations, block_total
                if parity:
                    tensors = {
                        key: kwargs[key]
                        for key in (
                            "x",
                            "audio_x",
                            "img_position_ids",
                            "block_token_tags",
                            "update_mask",
                            "unique_timesteps",
                            "inverse_indices",
                            "block_combined_indices",
                        )
                    }
                    for key in ("img_pos_info", "audio_pos_info", "text_pos_info"):
                        tensors[key] = kwargs[key]["position_ids"]
                    tensors["cu_seqlens_q"] = kwargs["packed_seq_params"][
                        "cu_seqlens_q"
                    ]
                    _log_window_parity(batch, "input", step, tensors)
                block_total = 0
                result = self._forward_dit(
                    model,
                    kwargs,
                    step,
                    batch=batch,
                    attn_metadata=attn_metadata,
                    build_vsa_h3_step_metadata=build_vsa_h3_step_metadata,
                    num_steps=num_steps,
                )
                if count_blocks:
                    block_counts.append(block_total)
                if parity:
                    _log_window_parity(
                        batch,
                        "prediction",
                        step,
                        dict(video=result[0], audio=result[1]),
                    )
                evaluations += 1
                return result

            r5 = os.getenv("SGLANG_H3_R5") == "1"
            windows = None
            window_forward = None
            window_policy = None
            window_timestep_bits = None
            if mode is not None:
                if mode not in ("single", "repack", "local", "global-local"):
                    raise ValueError("Invalid SGLANG_H3_WINDOW_MODE")
                if (
                    ctx.is_ref2va
                    or ctx.include_cond
                    or ctx.audio_ref_rows is not None
                    or self.stochastic_sampling
                    or getattr(model, "hyperflow", None) is not None
                    or model.final_layer._pdd_heads is not None
                    or server_args.enable_torch_compile
                    or server_args.enable_breakable_cuda_graph
                    or self._cache_dit_requested_for_batch(batch)
                    or sampling.enable_spectrum
                    or getattr(batch, "rollout", False)
                    or server_args.minimax_h3_ffn_active_fraction != 1.0
                    or (transformer_backend or "fa").lower()
                    not in ("fa", "laser_attn", "torch_sdpa")
                    or subblock_enabled
                    or attn_metadata is not None
                    and not isinstance(attn_metadata, AscendFAMetadata)
                    or build_vsa_h3_step_metadata is not None
                ):
                    raise ValueError(
                        "H3 windowing requires eager deterministic T2VA with dense attention"
                    )
                if num_steps not in (4, 8):
                    raise ValueError(
                        "H3 windowing requires a verified 4- or 8-step schedule"
                    )
                if mode != "single":
                    from ..windowing import (
                        boundary_offsets,
                        boundary_costs,
                        choose_boundary,
                        half_shift_plan,
                        independent_boundary_offsets,
                        prepare_windows,
                    )

                    window_policy = "L" * num_steps
                    if mode == "global-local":
                        window_policy = os.getenv("SGLANG_H3_WINDOW_POLICY")
                        if window_policy is None:
                            prefix = int(
                                os.getenv(
                                    "SGLANG_H3_WINDOW_GLOBAL_STEPS", str(num_steps // 4)
                                )
                            )
                            if not 0 <= prefix < num_steps:
                                raise ValueError("Invalid H3 global-step prefix")
                            window_policy = "G" * prefix + "L" * (num_steps - prefix)
                        if (
                            len(window_policy) != num_steps
                            or set(window_policy) - {"G", "L", "P", "R"}
                            or "L" not in window_policy
                        ):
                            raise ValueError(
                                "H3 window policy needs one G/L per step and at least one L"
                            )
                    seam_policy = os.getenv("SGLANG_H3_SEAM_POLICY", "fixed")
                    half_shift = seam_policy in ("half-overlap", "half-window")
                    if seam_policy not in (
                        "fixed",
                        "shifted",
                        "adaptive",
                        "context",
                        "cosine",
                        "half-overlap",
                        "half-window",
                    ):
                        raise ValueError("Invalid H3 seam policy")
                    if seam_policy != "fixed" and mode != "global-local":
                        raise ValueError(
                            "H3 seam policies require global-local windowing"
                        )
                    if (
                        not r5
                        and window_count >= 3
                        and seam_policy not in ("fixed", "shifted", "cosine", "half-overlap", "half-window")
                    ):
                        raise ValueError(
                            "Multiple H3 windows support only fixed/shifted seams"
                        )
                    if (
                        not r5
                        and wp > 1
                        and (
                            window_policy not in ("LLLL", "PLRL", "PRLL")
                            or seam_policy not in ("fixed", "shifted")
                            or (
                                window_policy != "LLLL"
                                and (wp != 2 or window_count != 4)
                            )
                            or (window_count % wp and (window_count, wp) != (6, 4))
                        )
                    ):
                        raise ValueError(
                            "WP requires balanced LLLL or fixed WP2 W4 PLRL/PRLL"
                        )
                    overlap = float(os.getenv("SGLANG_H3_WINDOW_OVERLAP", "0.08"))
                    step_offsets = None
                    if half_shift:
                        if r5 or wp != 1 or num_steps != 4 or set(window_policy) - {"G", "L"}:
                            raise ValueError("Half shifts require four-step sequential G/L windowing")
                        step_offsets = half_shift_plan(ctx.latent_t, overlap, window_count, window_policy, seam_policy)
                    offsets = (
                        boundary_offsets(ctx.latent_t, overlap, window_count)
                        if seam_policy in ("shifted", "adaptive")
                        else (0,)
                    )
                    if step_offsets is not None:
                        offsets = tuple(dict.fromkeys((0, *(off for off in step_offsets if off is not None))))
                    plans = {}
                    specs = None
                    if r5:
                        from ..r5_planning import step_specs

                        if num_steps != 4 or seam_policy not in (
                            "fixed",
                            "shifted",
                            "cosine",
                        ):
                            raise ValueError(
                                "R5 requires four native steps and fixed/shifted/cosine seams"
                            )
                        specs = step_specs(os.environ, window_policy, window_count)
                        entries = [(i, 0, spec["kind"]) for i, spec in enumerate(specs)]
                    else:
                        entries = [
                            (off if kind == "L" else (off, kind), off, kind)
                            for off in offsets
                            for kind in sorted(set(window_policy) - {"G"})
                        ]

                    def build_plan(key, offset, kind):
                        nonlocal window_timestep_bits
                        spec = specs[key] if specs is not None else {}
                        plan = prepare_windows(
                            packed,
                            tags,
                            emb["hidden_states"],
                            latent_shape=(ctx.latent_t, ctx.latent_h, ctx.latent_w),
                            audio_t=ctx.audio_t,
                            sigmas=ctx.sigmas,
                            overlap=spec.get("overlap", overlap),
                            coordinate_cache=coordinate_cache,
                            index_cache=index_cache,
                            device=device,
                            full_window=mode == "repack" or spec.get("count") == 1,
                            offset=offset,
                            cosine=seam_policy == "cosine"
                            or (
                                r5 and os.getenv("SGLANG_H3_WINDOW_FUSION") == "cosine"
                            ),
                            anchors=seam_policy == "context"
                            or (r5 and os.getenv("SGLANG_H3_GLOBAL_ANCHORS") == "1"),
                            reuse_workspace=os.getenv("SGLANG_H3_WINDOW_WORKSPACE")
                            == "1",
                            window_count=spec.get("count", window_count),
                            grouping=kind,
                            **{
                                name: spec[name]
                                for name in (
                                    "halo",
                                    "blend",
                                    "audio_halo",
                                    "audio_blend",
                                )
                                if name in spec
                            },
                        )
                        for window in plan.windows:
                            bits = tuple(entry.fp32_bits for entry in window.timesteps)
                            if window_timestep_bits is None:
                                window_timestep_bits = bits
                            elif bits != window_timestep_bits:
                                raise ValueError(
                                    "H3 windows prepared different AdaLN timestep plans"
                                )
                            _precompute_refined_prompt_embeds(
                                model,
                                window.branch,
                                device=device,
                                shared_conditioning=emb,
                            )
                            _precompute_rope_cache(model, window.branch, device=device)
                        return plan

                    quality = (
                        "baseline"
                        if batch.is_warmup
                        else os.getenv("SGLANG_H3_WINDOW_QUALITY", "baseline")
                    )
                    if quality not in (
                        "baseline",
                        "independent-seams",
                        "confidence-fusion",
                    ):
                        raise ValueError("Unknown H3 window quality case")
                    if quality != "baseline" and (
                        window_count not in (3, 4)
                        or wp != 1
                        or num_steps != 4
                        or window_policy != "LLLL"
                        or mode != "global-local"
                        or seam_policy != "fixed"
                        or r5
                    ):
                        raise ValueError(
                            "Quality cases require sequential fixed W3/W4 LLLL, four updates"
                        )
                    for key, offset, kind in entries:
                        plans[key] = build_plan(key, offset, kind)
                    windows = plans[0]
                    if get_world_rank() == 0:
                        logger.info(
                            "H3 window geometry request=%s count=%d overlap_units=%s plans=%s",
                            batch.request_id,
                            window_count,
                            "full_latent_time"
                            if window_count == 2
                            else "nominal_window_time",
                            {offset: plan.ranges for offset, plan in plans.items()},
                        )

                    def window_forward(model, video, audio, step, slot):
                        offset = 0
                        scores = None
                        decision_ms = None
                        reason = "fixed"
                        if step_offsets is not None:
                            offset = step_offsets[step]
                            reason = seam_policy
                        elif seam_policy == "shifted" and len(offsets) == 3:
                            offset = (0, offsets[1], offsets[2], 0)[step % 4]
                            reason = "step_schedule"
                        elif seam_policy == "adaptive" and step and len(offsets) > 1:
                            from sglang.multimodal_gen.runtime.distributed.parallel_state import (
                                get_replica_group,
                            )

                            group = get_replica_group()
                            started = time.perf_counter() if batch.profile else None
                            costs = (
                                boundary_costs(plans, video, audio)
                                if group.rank_in_group == 0
                                else torch.empty(
                                    len(offsets),
                                    device=video.device,
                                    dtype=torch.float32,
                                )
                            )
                            # The host needs the selected plan before launching either window.
                            scores = group.broadcast(costs, src=0).tolist()
                            offset = choose_boundary(offsets, scores)
                            if started is not None:
                                decision_ms = (time.perf_counter() - started) * 1000
                            reason = (
                                "previous_state"
                                if all(math.isfinite(score) for score in scores)
                                else "nonfinite_center_fallback"
                            )
                        elif seam_policy == "adaptive":
                            reason = "initial_center" if not step else "single_bucket"
                        kind = window_policy[step]
                        plan = plans[
                            step if r5 else (offset if kind == "L" else (offset, kind))
                        ]
                        if quality == "independent-seams":
                            from sglang.multimodal_gen.runtime.distributed.parallel_state import (
                                get_replica_group,
                            )

                            group = get_replica_group()
                            if group.rank_in_group == 0:
                                selected, scores = independent_boundary_offsets(
                                    video,
                                    (ctx.latent_t, ctx.latent_h, ctx.latent_w),
                                    window_count,
                                    overlap,
                                )
                                selected_tensor = torch.tensor(
                                    selected, device=video.device, dtype=torch.int64
                                )
                            else:
                                selected_tensor = torch.empty(
                                    window_count - 1,
                                    device=video.device,
                                    dtype=torch.int64,
                                )
                            offset = tuple(
                                group.broadcast(selected_tensor, src=0).tolist()
                            )
                            plan = build_plan(0, offset, "L")
                            boundaries = [
                                round(i * ctx.latent_t / window_count) + delta
                                for i, delta in enumerate(offset, 1)
                            ]
                            logger.info(
                                "H3 independent seams request=%s step=%d offsets=%s boundaries=%s rope=%s costs=%s ranges=%s",
                                batch.request_id,
                                step,
                                offset,
                                boundaries,
                                [float(plan.video_times[i]) for i in boundaries],
                                scores,
                                plan.ranges,
                                main_process_only=False,
                                local_main_process_only=False,
                            )
                            reason = "independent_latent_energy"
                        report = (
                            {}
                            if batch.profile
                            and get_world_rank() == 0
                            and mode != "repack"
                            else None
                        )
                        output = plan.predict(
                            forward_dit,
                            model,
                            video,
                            audio,
                            step,
                            slot,
                            profile=current_platform.is_npu() and batch.profile,
                            diagnostics=report,
                            execution_id=batch.request_id,
                        )
                        if report is not None:
                            if len(plan.ranges) != 2 or window_count >= 3:
                                report.update(
                                    ranges=plan.ranges,
                                    offset=offset,
                                    reason=reason,
                                    overlap_units="nominal_window_time",
                                    packed_rows=[
                                        w.branch.static_kwargs[
                                            "img_position_ids"
                                        ].shape[1]
                                        for w in plan.windows
                                    ],
                                    video_rope_bounds=[
                                        plan.video_times[[start, stop - 1]].tolist()
                                        for start, stop, _, _ in plan.ranges
                                    ],
                                    audio_rope_bounds=[
                                        plan.audio_times[[start, stop - 1]].tolist()
                                        for _, _, start, stop in plan.ranges
                                    ],
                                    video_overlap_frames=[
                                        left[1] - right[0]
                                        for left, right in zip(
                                            plan.ranges, plan.ranges[1:]
                                        )
                                    ],
                                    audio_overlap_frames=[
                                        left[3] - right[2]
                                        for left, right in zip(
                                            plan.ranges, plan.ranges[1:]
                                        )
                                    ],
                                )
                            else:
                                (_, stop, _, audio_stop), (start, _, audio_start, _) = (
                                    plan.ranges
                                )
                                report.update(
                                    ranges=plan.ranges,
                                    offset=offset,
                                    scores=scores,
                                    reason=reason,
                                    adaptive_decision_host_ms=decision_ms,
                                    extra_context_tokens=sum(
                                        w.context.numel()
                                        for w in plan.windows
                                        if w.context is not None
                                    ),
                                    video_rope_bounds=plan.video_times[
                                        [start, stop]
                                    ].tolist(),
                                    audio_rope_bounds=plan.audio_times[
                                        [audio_start, audio_stop]
                                    ].tolist(),
                                    video_overlap_seconds=(
                                        (
                                            plan.video_times[[start, stop]]
                                            - plan.video_times[0]
                                        )
                                        / 40
                                    ).tolist(),
                                    audio_overlap_seconds=(
                                        (
                                            plan.audio_times[[audio_start, audio_stop]]
                                            - plan.audio_times[0]
                                        )
                                        / 40
                                    ).tolist(),
                                    video_ramp_endpoints=plan.video_ramp[
                                        [0, -1]
                                    ].tolist(),
                                    audio_ramp_endpoints=plan.audio_ramp[
                                        [0, -1]
                                    ].tolist(),
                                    context_rows=[
                                        w.context.numel()
                                        if w.context is not None
                                        else 0
                                        for w in plan.windows
                                    ],
                                    packed_rows=[
                                        w.branch.static_kwargs[
                                            "img_position_ids"
                                        ].shape[1]
                                        for w in plan.windows
                                    ],
                                )
                            logger.info(
                                "H3 seam request=%s step=%d %s",
                                batch.request_id,
                                step,
                                report,
                            )
                        return output

            initial_video, initial_audio = _expand_initial_rows(ctx, positive)
            if parity:
                _log_window_parity(
                    batch, "initial", -1, dict(video=initial_video, audio=initial_audio)
                )
            if model.final_layer._pdd_heads is not None:
                initial_video, initial_audio = _scale_pdd_initial_noise(
                    ctx, positive, initial_video, initial_audio
                )
            rollout_ctx = None
            if getattr(batch, "rollout", False):
                from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.minimax_h3_rollout import (
                    MiniMaxH3RolloutCollector,
                    MiniMaxH3RolloutCtx,
                )
                from sglang.multimodal_gen.runtime.post_training.rl_dataclasses import (
                    RolloutTrajectoryData,
                )

                task = str(getattr(batch.sampling_params, "task", "") or "t2va").lower()
                if task not in ("t2va",):
                    raise ValueError(
                        f"MiniMax H3 rollout currently supports task=t2va only, got {task!r}"
                    )
                generator = torch.Generator(device=device)
                seed = getattr(batch.sampling_params, "seed", 0)
                if isinstance(seed, list):
                    seed = seed[0]
                generator.manual_seed(int(seed))
                collector = MiniMaxH3RolloutCollector(sigmas_video=sigmas_video)
                packed_cpu = {
                    k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v)
                    for k, v in packed.items()
                }
                collector.pos_cond_kwargs = {
                    "encoder_hidden_states": emb["hidden_states"].detach().cpu(),
                    "h3_packed_layout": packed_cpu,
                    "h3_token_tags": tags.detach().cpu(),
                    "h3_video_target_start": positive.video_target_start,
                }
                rollout_ctx = MiniMaxH3RolloutCtx(
                    batch=batch,
                    generator=generator,
                    sigmas_video=sigmas_video,
                    collector=collector,
                )
                batch.rollout_trajectory_data = RolloutTrajectoryData()
            renoise_generator = None
            if self.stochastic_sampling:
                # The plan carries this output's own seed after output expansion
                # (42 is latent preparation's default). A device generator keeps
                # the stream independent of the CPU generators seeded with the
                # same value for the initial and condition noise.
                seed = 42 if ctx.plan.seed is None else int(ctx.plan.seed)
                renoise_generator = torch.Generator(device=device).manual_seed(seed)
            if count_blocks:
                for block in self._research_original_blocks:
                    block_hooks.append(block.register_forward_pre_hook(count_block))
            with (
                maybe_nvtx_range("denoising_loop", self.current_use_nvtx),
                self.progress_bar(
                    total=len(sigmas_video) - 1,
                    batch=batch,
                    desc="minimax_h3 denoise",
                ) as progress_bar,
            ):

                def on_step(_step, _video_rows, _audio_rows):
                    nonlocal updates
                    updates += 1
                    if parity:
                        _log_window_parity(
                            batch,
                            "update",
                            _step,
                            dict(video=_video_rows, audio=_audio_rows),
                        )
                    self.check_cancelled(batch)
                    progress_bar.update()
                    if not batch.is_warmup:
                        self.step_profile()

                if os.getenv("SGLANG_H3_NIGHT_AUDIT") and not batch.is_warmup:
                    from ..night_a3_audit import plan_geometry, write

                    write(
                        "geometry",
                        batch.request_id,
                        dict(
                            geometry=dict(
                                native_shape=[
                                    ctx.latent_t,
                                    ctx.latent_h,
                                    ctx.latent_w,
                                    ctx.audio_t,
                                ],
                                step_policy=window_policy or "G" * num_steps,
                                plans={
                                    str(key): plan_geometry(
                                        value,
                                        specs[key]["count"]
                                        if specs is not None
                                        else window_count,
                                    )
                                    for key, value in plans.items()
                                }
                                if windows is not None
                                else {},
                                shifted_step_offsets=[0, offsets[1], offsets[2], 0]
                                if windows is not None and len(offsets) == 3
                                else [0] * num_steps,
                            )
                        ),
                    )

                video_rows, audio_rows = minimax_h3_denoise_loop(
                    model=model,
                    model_forward=forward_dit,
                    window_forward=window_forward,
                    window_policy=window_policy,
                    distributed_global_windows=r5,
                    window_timestep_bits=window_timestep_bits,
                    positive=positive,
                    initial_video_rows=initial_video,
                    initial_audio_rows=initial_audio,
                    keyframe_cond_rows=ctx.cond_rows,
                    audio_ref_rows=ctx.audio_ref_rows,
                    sigmas_video=sigmas_video,
                    sigmas_audio=[float(v) for v in ctx.sigmas["audio"]],
                    device=device,
                    imgvid_cond_noise_aug_for_inference=float(imgvid_noise_aug),
                    audio_cond_noise_aug_for_inference=float(audio_noise_aug),
                    attn_metadata=attn_metadata,
                    on_step=on_step,
                    step_profiler=partial(
                        self._profile_denoising_step,
                        batch=batch,
                    ),
                    rollout_ctx=rollout_ctx,
                    renoise_generator=renoise_generator,
                )
                if mode is not None or os.getenv("SGLANG_H3_LOG_DENOISE") == "1":
                    if consumer_counts:
                        logger.info(
                            "H3 W8A8 consumer request=%s rank=%d operator=npu_quant_matmul receipts=%s",
                            batch.request_id,
                            get_world_rank(),
                            {
                                prefix: {
                                    "dispatches": method.quant_matmul_calls - before,
                                    "weight_format": method.consumer_weight_format,
                                }
                                for prefix, (method, before) in consumer_counts.items()
                            },
                            main_process_only=False,
                            local_main_process_only=False,
                        )
                    if producer_counts:
                        logger.info(
                            "H3 W8A8 producer request=%s rank=%d operator=npu_dequant_swiglu_quant dispatches=%s",
                            batch.request_id,
                            get_world_rank(),
                            {
                                prefix: method.swiglu_quant_calls - before
                                for prefix, (method, before) in producer_counts.items()
                            },
                            main_process_only=False,
                            local_main_process_only=False,
                        )
                    logger.info(
                        "H3 denoise execution request=%s rank=%d scheduler_updates=%d dit_evaluations=%d",
                        batch.request_id,
                        get_world_rank(),
                        updates,
                        evaluations,
                        main_process_only=False,
                        local_main_process_only=False,
                    )
                    if get_world_rank() == 0:
                        logger.info(
                            "H3 denoise mode=%s scheduler_updates=%d dit_evaluations=%d "
                            "request=%s phase=%s policy=%s seam_policy=%s profiled=%d diagnostic=%d "
                            "video_rows=%d audio_rows=%d window_rows=%s sigma_video=%s sigma_audio=%s",
                            mode or "native",
                            updates,
                            (
                                sum(len(plan.windows) for plan in plans.values())
                                if r5
                                else sum(
                                    {"L": window_count, "P": 2, "R": 3}[kind]
                                    for kind in window_policy
                                )
                            )
                            if wp > 1
                            else evaluations,
                            batch.request_id,
                            "server-warmup" if batch.is_warmup else "request",
                            window_policy or "-",
                            os.getenv("SGLANG_H3_SEAM_POLICY", "-"),
                            int(bool(batch.profile)),
                            int(parity or count_blocks),
                            video_rows.shape[0],
                            audio_rows.shape[0],
                            [
                                (w.video.stop - w.video.start, w.audio.numel())
                                for w in windows.windows
                            ]
                            if windows is not None
                            else [],
                            sigmas_video,
                            ctx.sigmas["audio"],
                        )
                if windows is not None and get_world_rank() == 0:
                    workspaces = [
                        plan.workspace
                        for plan in plans.values()
                        if plan.workspace is not None
                    ]
                    if workspaces:
                        logger.info(
                            "H3 window workspace request=%s allocations=%d logical_bytes=%d",
                            batch.request_id,
                            sum(workspace.allocations for workspace in workspaces),
                            sum(
                                t.numel() * t.element_size()
                                for workspace in workspaces
                                for t in workspace.buffers or ()
                            ),
                        )
                if count_blocks and get_world_rank() == 0:
                    logger.info(
                        "H3 block executions request=%s cfg_forwards=%d cache_mounted=%s blocks_per_forward=%s",
                        batch.request_id,
                        len(block_counts),
                        self._cache_dit_enabled,
                        block_counts,
                    )
                if rollout_ctx is not None:
                    batch.rollout_trajectory_data = (
                        rollout_ctx.collector.build_trajectory_data()
                    )
        finally:
            for cache in (coordinate_cache, index_cache):
                if cache is not None:
                    cache.clear()
            for hook in block_hooks:
                hook.remove()
            self._finish_active_component_use()
        _publish_full_loop_outputs(
            ctx,
            batch=batch,
            positive=positive,
            video_rows=video_rows,
            audio_rows=audio_rows,
        )

    def _begin_dit_use(self, is_ref2va: bool, batch: Req) -> Any:
        """The DiT this request runs, placed by the residency manager when there
        is one: a fl2va+ref2va server runs ref2va requests (the ones with
        reference rows) on transformer_2."""
        name = (
            "transformer_2"
            if is_ref2va and self.transformer_2 is not None
            else "transformer"
        )
        transformer = getattr(self, name)
        manager = self._component_residency_manager
        if manager is None:
            return transformer
        if self.transformer_2 is None:
            self._manage_dit_use_site(transformer, name, batch)
            return transformer
        # The DiT that ran last may still be on the GPU. Release the one this
        # request does not run before placing the other: both may not fit.
        idle = "transformer" if name == "transformer_2" else "transformer_2"
        self.finish_unused_declared_component(
            component_name=idle, module=getattr(self, idle)
        )
        manager.begin_use(
            self._declared_component_use(component_name=name), module=transformer
        )
        return transformer

    def _run_image_loop(self, batch: Req, plan: Any, server_args: ServerArgs) -> None:
        """Run the image loop over the published latent and reference rows."""
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.constants import (
            MINIMAX_H3_DENOISE_STATE_EXTRA_KEY,
            MINIMAX_H3_REFERENCE_IMAGE_ROWS_EXTRA_KEY,
            MINIMAX_H3_SIGMAS_EXTRA_KEY,
            MINIMAX_H3_TEXT_EMBEDDINGS_EXTRA_KEY,
        )
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.denoise_loop import (
            MINIMAX_H3_VIDEO_ROW_WIDTH,
            minimax_h3_image_denoise_loop,
        )
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.image_noise import (
            minimax_h3_image_anchor_rows,
        )
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.packed_tokens import (
            minimax_h3_unpatchify_video_tokens,
        )

        self._maybe_enable_cache_dit_and_torch_compile(len(batch.sigmas) - 1, batch)
        state = batch.extra[MINIMAX_H3_DENOISE_STATE_EXTRA_KEY]
        latent_h, latent_w = state["latent_h"], state["latent_w"]
        # Clean reference rows from visual encoding; absent for t2i.
        payload = batch.extra.get(MINIMAX_H3_REFERENCE_IMAGE_ROWS_EXTRA_KEY)
        references = [] if payload is None else payload["images"]
        blocks = [
            {"kind": "image", "latent_h": ref["latent_h"], "latent_w": ref["latent_w"]}
            for ref in references
        ]
        rows = [ref["rows"] for ref in references]
        embeddings = batch.extra[MINIMAX_H3_TEXT_EMBEDDINGS_EXTRA_KEY]
        positive = _image_branch_inputs(
            embeddings["positive"], blocks, latent_h, latent_w
        )
        anchors = torch.empty((0, MINIMAX_H3_VIDEO_ROW_WIDTH), dtype=torch.float32)
        if rows:
            # Noised anchors from draw 2 of the request generator (image_noise.py).
            anchors = minimax_h3_image_anchor_rows(batch, rows)
        initial_rows = torch.cat((anchors, state["initial_video_rows"]), dim=0)
        with self.use_declared_component(
            component_name="transformer", module=self.transformer
        ) as transformer:
            self.transformer = transformer
            if transformer.final_layer._pdd_heads is None:
                raise ValueError(
                    "MiniMax H3 image serves PDD releases only, but the "
                    "transformer has no fused PDD output heads"
                )

            def prepare_branch(branch):
                _precompute_refined_prompt_embeds(
                    transformer, branch, device=self.device
                )
                _precompute_rope_cache(transformer, branch, device=self.device)

            with self.progress_bar(
                total=len(batch.sigmas) - 1,
                batch=batch,
                desc="minimax_h3 image denoise",
            ) as progress_bar:

                def on_step(_step):
                    progress_bar.update()
                    if not batch.is_warmup:
                        self.step_profile()

                output = minimax_h3_image_denoise_loop(
                    model=transformer,
                    model_forward=partial(
                        self._forward_dit,
                        batch=batch,
                        attn_metadata=positive.attn_metadata,
                        num_steps=len(batch.sigmas) - 1,
                    ),
                    positive=positive,
                    initial_video_rows=initial_rows,
                    keyframe_cond_rows=anchors,
                    sigmas=batch.sigmas,
                    adaln_sigmas=batch.extra[MINIMAX_H3_SIGMAS_EXTRA_KEY].get("full")
                    if batch.is_warmup
                    else None,
                    prewarm_both_tasks=batch.is_warmup
                    and len(server_args.pipeline_config.get_supported_task_types())
                    == 2,
                    prepare_branch=prepare_branch,
                    device=self.device,
                    on_step=on_step,
                    step_profiler=partial(self._profile_denoising_step, batch=batch),
                )
        target = output[positive.packed["update_mask"].to(output.device)]
        batch.latents = minimax_h3_unpatchify_video_tokens(
            target,
            latent_shape=(1, latent_h // 2, latent_w // 2, 24),
            patch_size=(1, 2, 2),
        )

    @contextmanager
    def _profile_denoising_step(self, step_index: int, *, batch: Req):
        step_name = f"denoising_step_{step_index}"
        trace_npu = current_platform.is_npu() and batch.profile and not batch.is_warmup
        with (
            maybe_nvtx_range(step_name, self.current_use_nvtx),
            maybe_record_function(step_name, enabled=trace_npu),
            StageProfiler(
                step_name,
                logger=logger,
                metrics=batch.metrics,
                perf_dump_path_provided=batch.perf_dump_path is not None,
                record_as_step=True,
            ),
        ):
            if trace_npu:
                rank = get_world_rank()
                before = capture_memory_snapshot().to_dict()
            yield
            if trace_npu:
                logger.info(
                    "H3 NPU step memory request=%s rank=%d step=%d before=%s after=%s",
                    batch.request_id,
                    rank,
                    step_index + 1,
                    before,
                    capture_memory_snapshot().to_dict(),
                    main_process_only=False,
                    local_main_process_only=False,
                )

    def _forward_dit(
        self,
        model: Any,
        call_kwargs: dict[str, Any],
        step_index: int,
        *,
        batch: Req,
        attn_metadata: AscendFAMetadata | CubeSparseAttentionMetadata | None = None,
        build_vsa_h3_step_metadata: Callable[[int], Any] | None = None,
        num_steps: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Route the custom full loop through the native denoising runner."""

        from sglang.multimodal_gen.runtime.managers.forward_context import (
            set_forward_context,
        )

        # H3 resolves transformer component overrides lazily, so its actual
        # model backend may differ from the stage's default metadata backend.
        backend_enum = getattr(model, "_resolved_attention_backend", None)
        if not isinstance(backend_enum, AttentionBackendEnum):
            backend = getattr(self, "attn_backend", None)
            backend_enum = backend.get_enum() if backend is not None else None
        if backend_enum == AttentionBackendEnum.ASCEND_SPARSE_ATTN:
            from sglang.multimodal_gen.runtime.layers.attention.backends.ascend_sparse_attn import (
                AscendSparseAttentionMetadataBuilder,
            )

            packed_params = call_kwargs["packed_seq_params"]
            metadata_kwargs = dict(self.server_args.attention_backend_config or {})
            metadata_kwargs.update(
                current_timestep=step_index,
                num_steps=num_steps,
                video_spans=packed_params.get("video_spans"),
            )
            attn_metadata = AscendSparseAttentionMetadataBuilder().build(
                **metadata_kwargs
            )
        with set_forward_context(
            current_timestep=step_index,
            attn_metadata=(
                build_vsa_h3_step_metadata(step_index)
                if build_vsa_h3_step_metadata is not None
                else attn_metadata
            ),
            forward_batch=batch,
        ):
            runner = self._maybe_get_bcg_runner(model)
            capture = os.getenv("SGLANG_H3_QUANT_CAPTURE")
            if (
                capture
                and not batch.is_warmup
                and batch.profile
                and step_index
                in {0, batch.num_inference_steps // 2, batch.num_inference_steps - 1}
            ):
                if runner is not None or self._cache_dit_enabled:
                    raise ValueError(
                        "BF16 layer capture requires eager execution and cache off"
                    )
                from sglang.multimodal_gen.runtime.loader.minimax_h3_precision import (
                    capture_precision_replay,
                )

                with capture_precision_replay(
                    model,
                    call_kwargs,
                    capture,
                    request_id=batch.request_id,
                    step=step_index,
                ):
                    return model(**call_kwargs)
            if runner is None:
                return model(**call_kwargs)
            # timestep bits are eager memo keys, not graph specialization inputs
            call_kwargs.pop("adaln_timestep_bits", None)
            return self._bcg_run(runner, call_kwargs, model)

    def verify_input(self, batch: Req, server_args: ServerArgs) -> VerificationResult:
        # The base checks minus batch.generator: H3 seeds its own noise from
        # plan.seed, and image releases skip InputValidationStage, so
        # batch.generator may be None.
        result = VerificationResult()
        result.add_check("timesteps", batch.timesteps, [V.is_tensor, V.min_dims(1)])
        result.add_check(
            "prompt_embeds",
            batch.prompt_embeds,
            self._get_prompt_embeds_validator(batch),
        )
        result.add_check("image_embeds", batch.image_embeds, V.is_list)
        result.add_check(
            "num_inference_steps", batch.num_inference_steps, V.positive_int
        )
        result.add_check("guidance_scale", batch.guidance_scale, V.non_negative_float)
        result.add_check("eta", batch.eta, V.non_negative_float)
        result.add_check(
            "do_classifier_free_guidance",
            batch.do_classifier_free_guidance,
            V.bool_value,
        )
        result.add_check(
            "negative_prompt_embeds",
            batch.negative_prompt_embeds,
            self._get_negative_prompt_embeds_validator(batch),
        )
        return result

    def verify_output(self, batch: Req, server_args: ServerArgs) -> VerificationResult:
        result = VerificationResult()
        result.add_check("latents", batch.latents, [V.is_tensor, V.with_dims(5)])
        plan = minimax_h3_plan_from_batch(batch)
        if plan is None or plan.output_modality != "image":
            result.add_check(
                "audio_latents",
                batch.audio_latents,
                [V.is_tensor, V.with_dims(3)],
            )
        return result


class _FullLoopContext:
    """Mutable per-request state threaded through the full-loop phases."""

    __slots__ = (
        "plan",
        "keyframe",
        "ref_image",
        "ref_audio",
        "ref_video",
        "is_ref2va",
        "embeddings",
        "state",
        "sigmas",
        "latent_t",
        "latent_h",
        "latent_w",
        "audio_t",
        "ref2va_positive_blocks",
        "cond_rows",
        "audio_ref_rows",
        "include_cond",
        "keyframe_frame_indices",
        "keyframe_frame_count",
    )

    def __init__(self) -> None:
        for name in self.__slots__:
            setattr(self, name, None)
        self.is_ref2va = False
        self.include_cond = False


def _resolve_full_loop_context(batch: Req) -> _FullLoopContext:
    """Read/validate extras and the denoise state into a loop context.

    Validates task payloads and cross-checks the resolved latent dims.
    """
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.constants import (
        MINIMAX_H3_DENOISE_STATE_EXTRA_KEY,
        MINIMAX_H3_KEYFRAME_COND_ROWS_EXTRA_KEY,
        MINIMAX_H3_REFERENCE_AUDIO_ROWS_EXTRA_KEY,
        MINIMAX_H3_REFERENCE_IMAGE_ROWS_EXTRA_KEY,
        MINIMAX_H3_REFERENCE_VIDEO_ROWS_EXTRA_KEY,
        MINIMAX_H3_SIGMAS_EXTRA_KEY,
        MINIMAX_H3_TEXT_EMBEDDINGS_EXTRA_KEY,
    )

    ctx = _FullLoopContext()
    ctx.embeddings = batch.extra[MINIMAX_H3_TEXT_EMBEDDINGS_EXTRA_KEY]
    ctx.state = batch.extra[MINIMAX_H3_DENOISE_STATE_EXTRA_KEY]
    ctx.sigmas = batch.extra[MINIMAX_H3_SIGMAS_EXTRA_KEY]
    ctx.plan = minimax_h3_plan_from_batch(batch)
    ctx.keyframe = batch.extra.get(MINIMAX_H3_KEYFRAME_COND_ROWS_EXTRA_KEY)
    ctx.ref_image = batch.extra.get(MINIMAX_H3_REFERENCE_IMAGE_ROWS_EXTRA_KEY)
    ctx.ref_audio = batch.extra.get(MINIMAX_H3_REFERENCE_AUDIO_ROWS_EXTRA_KEY)
    ctx.ref_video = batch.extra.get(MINIMAX_H3_REFERENCE_VIDEO_ROWS_EXTRA_KEY)
    ctx.is_ref2va = (
        ctx.ref_image is not None
        or ctx.ref_audio is not None
        or ctx.ref_video is not None
    )
    _validate_keyframe_payload(ctx.plan, ctx.keyframe)

    ctx.latent_t = int(ctx.state["latent_t"])
    ctx.latent_h = int(ctx.state["latent_h"])
    ctx.latent_w = int(ctx.state["latent_w"])
    ctx.audio_t = int(ctx.state["audio_t"])
    return ctx


def _assemble_condition_rows(ctx: _FullLoopContext) -> None:
    """Populate cond/audio reference rows and keyframe metadata per task."""

    ctx.include_cond = (
        ctx.keyframe is not None
        or ctx.ref_image is not None
        or ctx.ref_video is not None
    )
    if ctx.is_ref2va:
        if ctx.plan is None:
            raise ValueError(
                "ref2va reference extras require a resolved plan; "
                "plan-less ref2va requests are unsupported"
            )
        ctx.ref2va_positive_blocks, ref_rows, ctx.audio_ref_rows = (
            _ref2va_ordered_blocks_and_rows(
                plan=ctx.plan,
                ref_image=ctx.ref_image,
                ref_audio=ctx.ref_audio,
                ref_video=ctx.ref_video,
            )
        )
        condition_parts = []
        if ctx.keyframe is not None:
            condition_parts.append(ctx.keyframe["rows"])
        if ref_rows is not None:
            condition_parts.append(ref_rows)
        ctx.cond_rows = _cat_optional(condition_parts)
        ctx.include_cond = ctx.cond_rows is not None
    else:
        ctx.cond_rows = ctx.keyframe["rows"] if ctx.include_cond else None
        ctx.audio_ref_rows = (
            ctx.ref_audio["rows"] if ctx.ref_audio is not None else None
        )
    if ctx.keyframe is not None:
        raw_indices = ctx.keyframe.get("semantic_frame_indices")
        ctx.keyframe_frame_indices = [int(v) for v in raw_indices]
        ctx.keyframe_frame_count = int(ctx.keyframe["frame_count"])


def _maybe_prepare_vsa_h3_step_metadata(
    *,
    model: Any,
    packed: Mapping[str, torch.Tensor],
    is_ref2va: bool,
    latent_shape: tuple[int, int, int],
    server_args: ServerArgs,
    device: torch.device,
    native_layout: bool = True,
) -> Callable[[int], Any] | None:
    """Per-step VSA-H3 metadata builder over the request-static packed layout,
    or None off the VSA path.

    Ref2VA regions are read from the native packed layout's stream_layout;
    ``native_layout=False`` marks a layout serialized by ComfyUI, whose
    stream_layout does not tell reference images from reference videos."""
    model._resolve_attention_backend_once()
    if (
        model._resolved_attention_backend
        is not AttentionBackendEnum.VIDEO_SPARSE_ATTN_H3
    ):
        return None
    if is_ref2va and not native_layout:
        raise NotImplementedError(
            "VSA-H3 tiles Ref2VA references on SGLang's native packed layout; "
            "a ComfyUI-serialized Ref2VA layout is not tiled. Use "
            "--attention-backend fa for it."
        )
    config = server_args.attention_backend_config or {}
    pipeline_config = server_args.pipeline_config
    tile_size = int(config.get("vsa_tile_size", pipeline_config.vsa_tile_size))
    ref_keep_rate = config.get("vsa_ref_keep_rate", pipeline_config.vsa_ref_keep_rate)
    default_sparsity = pipeline_config.vsa_sparsity
    sparsity = float(
        config.get("VSA_sparsity", config.get("sparsity", default_sparsity))
    )
    if not 0.0 <= sparsity < 1.0:
        raise ValueError(f"VSA sparsity must be in [0, 1), got {sparsity}")
    mode = str(config.get("vsa_mode", "exempt"))
    if mode not in ("exempt", "compete"):
        raise ValueError(f"vsa_mode must be 'exempt' or 'compete', got {mode!r}")
    dense_first_n_steps = int(config.get("vsa_dense_first_n_steps", 0))
    dense_layers = tuple(int(layer) for layer in config.get("vsa_dense_layers", ()))

    text_len = int(packed["text_pos"].numel())
    video_rows = int(packed["update_mask"].sum())
    cond_rows = int(packed["img_pos"].numel()) - video_rows
    audio_rows = int(packed["audio_pos"].numel())
    patch_size = server_args.pipeline_config.dit_config.arch_config.patch_size
    packed_segments = (
        _ref2va_vsa_segments(packed, latent_shape, patch_size) if is_ref2va else None
    )

    from sglang.multimodal_gen.runtime.layers.attention.backends.video_sparse_attn_h3 import (
        VideoSparseAttentionH3MetadataBuilder,
    )

    builder = VideoSparseAttentionH3MetadataBuilder()

    def build(step_index: int):
        return builder.build(
            current_timestep=step_index,
            raw_latent_shape=latent_shape,
            patch_size=patch_size,
            VSA_sparsity=sparsity,
            prefix_segments=(text_len, cond_rows, audio_rows),
            device=device,
            exempt=mode == "exempt",
            dense_layers=dense_layers,
            dense_first_n_steps=dense_first_n_steps,
            packed_segments=packed_segments,
            tile_size=tile_size,
            ref_keep_rate=None if ref_keep_rate is None else float(ref_keep_rate),
        )

    return build


def _ref2va_vsa_segments(
    packed: Mapping[str, Any],
    latent_shape: tuple[int, int, int],
    patch_size: tuple[int, int, int],
) -> tuple[int | tuple[int, int, int], ...]:
    """Ref2VA packed order as VSA-H3 segments: text, keyframes, then each
    reference (images and audio dense, videos as their own token-grid
    regions), target audio, and the generated video's token grid last."""
    layout = packed["stream_layout"]
    shapes = layout["cond_image_shapes"]
    roles = layout["cond_image_roles"]
    audio_lens = layout["cond_audio_stream_lens"]
    reference_visual_rows = sum(math.prod(shape) for shape in shapes)
    cond_rows = int(packed["img_pos"].numel()) - int(packed["update_mask"].sum())
    segments: list[int | tuple[int, int, int]] = [
        int(packed["text_pos"].numel()),
        cond_rows - reference_visual_rows,
    ]
    for kind, index in layout["cond_event_orders"]:
        if kind == "audio":
            segments.append(int(audio_lens[index]))
        elif roles[index] == "independent_cube":
            segments.append(tuple(int(v) for v in shapes[index]))
        else:
            segments.append(math.prod(shapes[index]))
    segments.append(int(packed["audio_pos"].numel()) - sum(audio_lens))
    segments.append(tuple(int(n) // int(p) for n, p in zip(latent_shape, patch_size)))
    return tuple(segments)


def _build_packed_layout(
    ctx: _FullLoopContext,
    emb: Mapping[str, Any],
    *,
    include_video_pos: bool = False,
) -> dict[str, Any]:
    """Build the per-task packed layout for the positive branch."""

    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.packed_sequence import (
        minimax_h3_packed_sequence,
        minimax_h3_packed_sequence_ref2va_blocks,
    )

    if ctx.is_ref2va:
        if ctx.ref2va_positive_blocks is None:
            raise ValueError("ref2va ordered reference blocks missing")
        packed = minimax_h3_packed_sequence_ref2va_blocks(
            text_len=int(emb["text_len"]),
            latent_t=ctx.latent_t,
            latent_h=ctx.latent_h,
            latent_w=ctx.latent_w,
            audio_t=ctx.audio_t,
            ref_blocks=ctx.ref2va_positive_blocks,
            keyframe_frame_indices=ctx.keyframe_frame_indices,
            frame_count=ctx.keyframe_frame_count,
            include_video_pos=include_video_pos,
        )
    else:
        packed = minimax_h3_packed_sequence(
            text_len=int(emb["text_len"]),
            latent_t=ctx.latent_t,
            latent_h=ctx.latent_h,
            latent_w=ctx.latent_w,
            audio_t=ctx.audio_t,
            include_keyframe_cond=ctx.include_cond,
            keyframe_frame_indices=(
                ctx.keyframe_frame_indices if ctx.include_cond else None
            ),
            frame_count=ctx.keyframe_frame_count,
            include_video_pos=include_video_pos,
        )
    return packed


def _condition_audio_lengths(ctx: _FullLoopContext) -> list[int]:
    """Per-task condition audio T list for the noise-aug recipe."""

    condition_audio_t: list[int] = []
    if ctx.ref2va_positive_blocks is not None:
        for block in ctx.ref2va_positive_blocks:
            if str(block["kind"]) in {"audio", "video", "video_audio"}:
                ref_audio_t = int(block["ref_audio_t"])
                if ref_audio_t > 0:
                    condition_audio_t.append(ref_audio_t)
    elif isinstance(ctx.ref_audio, Mapping):
        entries = ctx.ref_audio.get("audios")
        if isinstance(entries, list):
            condition_audio_t.extend(
                int(entry["ref_audio_t"])
                for entry in entries
                if int(entry["ref_audio_t"]) > 0
            )
        elif ctx.ref_audio.get("ref_audio_t") is not None:
            ref_audio_t = int(ctx.ref_audio["ref_audio_t"])
            if ref_audio_t > 0:
                condition_audio_t.append(ref_audio_t)
    return condition_audio_t


def _apply_condition_noise_aug(
    ctx: _FullLoopContext,
    *,
    sampling: Any,
    imgvid_noise_aug: float,
    audio_noise_aug: float,
    stochastic_sampling: bool = False,
) -> None:
    """Apply condition noise augmentation to cond rows."""

    if stochastic_sampling and ctx.cond_rows is not None:
        # Cached anchors are on CPU; the release draws and mixes on the DiT device.
        ctx.cond_rows = ctx.cond_rows.to(current_platform.get_local_torch_device())
        if not ctx.is_ref2va:
            # The released FL2VA adapter rounds clean conditioning to BF16 first.
            ctx.cond_rows = ctx.cond_rows.to(torch.bfloat16).float()

    noise_visual_conditions = (
        ctx.cond_rows is not None and float(imgvid_noise_aug) < 1.0
    )
    noise_audio_conditions = (
        ctx.audio_ref_rows is not None and float(audio_noise_aug) < 1.0
    )
    if not (noise_visual_conditions or noise_audio_conditions):
        return

    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.condition_noise import (
        minimax_h3_audio_cond_noise_aug_rows,
        minimax_h3_imgvid_cond_noise_aug_rows,
    )

    noise_seed = getattr(ctx.plan, "seed", None) if ctx.plan is not None else None
    if noise_seed is None:
        noise_seed = getattr(sampling, "seed", None)
    if noise_seed is None:
        noise_seed = 42

    if noise_visual_conditions:
        condition_shapes = _imgvid_condition_shapes(
            ref2va_blocks=ctx.ref2va_positive_blocks,
            keyframe=ctx.keyframe,
            is_ref2va=ctx.is_ref2va,
        )
        imgvid_cond_num_frames = len(condition_shapes)
        if not condition_shapes:
            raise ValueError("imgvid condition rows are missing shape metadata")
        # Imgvid conditions (ref2va blocks / keyframes) contribute one frame
        # count per condition entry.
        ctx.cond_rows = minimax_h3_imgvid_cond_noise_aug_rows(
            ctx.cond_rows,
            condition_shapes=condition_shapes,
            target_latent_t=ctx.latent_t,
            imgvid_cond_num_frames=imgvid_cond_num_frames,
            seed=int(noise_seed),
            noise_aug=float(imgvid_noise_aug),
            generator=(
                torch.Generator(device=ctx.cond_rows.device).manual_seed(
                    int(noise_seed) + 7919
                )
                if stochastic_sampling
                else None
            ),
        )

    if noise_audio_conditions:
        condition_audio_t = _condition_audio_lengths(ctx)
        if not condition_audio_t:
            raise ValueError("audio condition rows are missing length metadata")
        ctx.audio_ref_rows = minimax_h3_audio_cond_noise_aug_rows(
            ctx.audio_ref_rows,
            condition_audio_t=condition_audio_t,
            seed=int(noise_seed),
            noise_aug=float(audio_noise_aug),
        )


def _expand_initial_rows(
    ctx: _FullLoopContext,
    positive: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scatter target-row noise into the full packed layout when cond rows exist."""

    initial_video = ctx.state["initial_video_rows"]
    if ctx.include_cond:
        # layout target rows = noise; cond anchors appended by the loop
        n_video = positive.img_pos.shape[0]
        full = torch.zeros(int(n_video), initial_video.shape[1], dtype=torch.float32)
        full[positive.update_mask] = initial_video
        initial_video = full

    initial_audio = ctx.state["initial_audio_rows"]
    if ctx.audio_ref_rows is not None:
        n_audio = positive.audio_pos.shape[0]
        full_audio = torch.zeros(
            int(n_audio), initial_audio.shape[1], dtype=torch.float32
        )
        full_audio[positive.audio_update_mask] = initial_audio
        initial_audio = full_audio
    return initial_video, initial_audio


def _scale_pdd_initial_noise(
    ctx: _FullLoopContext,
    positive: Any,
    initial_video: torch.Tensor,
    initial_audio: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Start PDD targets at the first node's noise level, as the students are
    trained (``sigma_0 * eps``); condition rows stay as they are. A no-op on
    grids that start at sigma 1."""
    initial_video = initial_video.clone()
    initial_audio = initial_audio.clone()
    initial_video[positive.video_target_slice] *= float(ctx.sigmas["video"][0])
    initial_audio[positive.audio_target_slice] *= float(ctx.sigmas["audio"][0])
    return initial_video, initial_audio


def _publish_full_loop_outputs(
    ctx: _FullLoopContext,
    *,
    batch: Req,
    positive: Any,
    video_rows: torch.Tensor,
    audio_rows: torch.Tensor,
) -> None:
    """Compose the generated target latents onto the batch."""

    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.packed_tokens import (
        minimax_h3_unpack_audio_tokens,
        minimax_h3_unpatchify_video_tokens,
    )

    target_rows = video_rows[positive.video_target_slice]
    # Keep latents on CUDA so decode can reuse them without a device round-trip;
    # decode autocast is enabled only for CUDA inputs.
    batch.latents = minimax_h3_unpatchify_video_tokens(
        target_rows,
        latent_shape=[ctx.latent_t, ctx.latent_h // 2, ctx.latent_w // 2, 24],
        patch_size=[1, 2, 2],
    )
    audio_target_rows = audio_rows[positive.audio_target_slice]
    batch.audio_latents = minimax_h3_unpack_audio_tokens(
        audio_target_rows, audio_t=ctx.audio_t * 2, audio_channel=2
    )


__all__ = [
    "MiniMaxH3DenoisingStage",
    "minimax_h3_condition_noise_aug",
]
