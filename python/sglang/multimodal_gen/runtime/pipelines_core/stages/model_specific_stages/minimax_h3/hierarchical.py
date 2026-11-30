# SPDX-License-Identifier: Apache-2.0
"""Target-only same-step window fusion with immutable full AV guide conditioning."""

import torch

from .denoise_loop import MiniMaxH3DenoiseBranch
from .packed_sequence import (
    minimax_h3_packed_sequence,
    minimax_h3_packed_sequence_ref2va_blocks,
)
from .windowing import boundary_offsets, prepare_windows


class _GuidedBranch:
    def __init__(self, branch, owner):
        self.branch, self.owner = branch, owner

    def forward_kwargs(self, *, video_rows, audio_rows, **kwargs):
        return self.branch.forward_kwargs(
            video_rows=torch.cat((self.owner.guide_video, video_rows)),
            audio_rows=torch.cat((self.owner.guide_audio, audio_rows)),
            **kwargs,
        )


class HierarchicalPredictions:
    def __init__(
        self,
        packed,
        embeddings,
        *,
        latent_shape,
        audio_t,
        guide_video_t,
        guide_audio_t,
        sigmas,
        overlap,
        count,
        device,
        prepare_branch,
        shifted=True,
    ):
        frames, height, width = latent_shape
        frame_rows = height // 2 * (width // 2)
        self.guide_video_rows = guide_video_t * frame_rows
        self.guide_audio_rows = guide_audio_t * 2
        self.guide_video = self.guide_audio = None
        self.plans = {}
        target = minimax_h3_packed_sequence(
            text_len=packed["txt_len"],
            latent_t=frames,
            latent_h=height,
            latent_w=width,
            audio_t=audio_t,
            include_keyframe_cond=False,
        )
        video_mask = packed["update_mask"]
        audio_mask = packed.get(
            "audio_update_mask", torch.ones_like(packed["audio_pos"], dtype=torch.bool)
        )
        source_video = packed["img_pos"][video_mask]
        source_audio = packed["audio_pos"][audio_mask].reshape(2, audio_t)
        guide_video = packed["img_pos"][~video_mask]
        guide_audio = packed["audio_pos"][~audio_mask]
        if (guide_video.numel(), guide_audio.numel()) != (
            self.guide_video_rows,
            self.guide_audio_rows,
        ):
            raise ValueError("Guide masks differ from the continuation contract")

        def repack(layout, sources):
            local = torch.cat(
                (layout["text_pos"], layout["audio_pos"], layout["img_pos"])
            )
            source = torch.cat(sources)
            if len(local) != len(source):
                raise ValueError("Packed guide/target row mismatch")
            layout["img_position_ids"][local] = packed["img_position_ids"][source]
            layout["token_tags"][local] = packed["token_tags"][source]

        repack(target, (packed["text_pos"], source_audio.flatten(), source_video))
        self.offsets = (
            boundary_offsets(frames, overlap, count) if shifted and count > 1 else (0,)
        )
        for offset in self.offsets:
            plan = prepare_windows(
                target,
                target["token_tags"],
                embeddings,
                latent_shape=latent_shape,
                audio_t=audio_t,
                sigmas=sigmas,
                overlap=overlap,
                window_count=count if count > 1 else 2,
                full_window=count == 1,
                offset=offset,
                device=device,
                reuse_workspace=True,
            )
            for window, (v0, v1, a0, a1) in zip(plan.windows, plan.ranges):
                geometry = dict(
                    text_len=packed["txt_len"],
                    latent_t=v1 - v0,
                    latent_h=height,
                    latent_w=width,
                    audio_t=a1 - a0,
                )
                if guide_video_t:
                    layout = minimax_h3_packed_sequence_ref2va_blocks(
                        **geometry,
                        ref_blocks=[
                            dict(
                                kind="latent_guide",
                                latent_t=guide_video_t,
                                latent_h=height,
                                latent_w=width,
                                ref_audio_t=guide_audio_t,
                            )
                        ],
                    )
                else:
                    layout = minimax_h3_packed_sequence(
                        **geometry, include_keyframe_cond=False
                    )
                repack(
                    layout,
                    (
                        packed["text_pos"],
                        guide_audio,
                        source_audio[:, a0:a1].flatten(),
                        guide_video,
                        source_video[window.video],
                    ),
                )
                branch = MiniMaxH3DenoiseBranch(
                    packed=layout,
                    text_embeddings=embeddings,
                    token_tags=layout["token_tags"],
                    device=device,
                )
                prepare_branch(branch)
                window.timesteps = branch.prepare_timestep_plan(
                    video_timesteps=[1.0 - s for s in sigmas["video"][:-1]],
                    audio_timesteps=[1.0 - s for s in sigmas["audio"][:-1]],
                    imgvid_cond_noise_aug=1.0,
                    audio_ref_cond_noise_aug=1.0,
                )
                window.branch = _GuidedBranch(branch, self)
            self.plans[offset] = plan

    def predict(self, forward, model, video, audio, step, slot):
        self.guide_video = video[: self.guide_video_rows]
        self.guide_audio = audio[: self.guide_audio_rows]
        offset = (
            (0, self.offsets[1], self.offsets[2], 0)[step % 4]
            if len(self.offsets) == 3
            else 0
        )
        plan = self.plans[offset]
        index = 0

        def target_forward(model, kwargs, step):
            nonlocal index
            branch = plan.windows[index].branch.branch
            index += 1
            v, a = forward(model, kwargs, step)
            return v, a[branch.audio_target_slice]

        v, a = plan.predict(
            target_forward,
            model,
            video[self.guide_video_rows :],
            audio[self.guide_audio_rows :],
            step,
            slot,
        )
        # The native scheduler reads target suffixes only; guides never enter fusion.
        return v, torch.cat(
            (torch.zeros_like(self.guide_audio), a)
        )
