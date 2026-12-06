# SPDX-License-Identifier: Apache-2.0
"""Request-owned preparation templates preserve exact packed coordinates."""

import pytest
import torch

from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.packed_sequence import (
    _spatial_grid,
    minimax_h3_packed_sequence,
    minimax_h3_packed_sequence_ref2va_blocks,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.windowing import (
    prepare_windows,
)


def equal_packed(left, right):
    assert left.keys() == right.keys()
    for name in left:
        if torch.is_tensor(left[name]):
            assert torch.equal(left[name], right[name]), name
        else:
            assert left[name] == right[name], name


def test_spatial_cache_request_isolation_and_bound():
    first, second = {}, {}
    grid = _spatial_grid(4, 8, first)
    assert _spatial_grid(4, 8, first)[2] is grid[2]
    assert _spatial_grid(4, 8, second)[2] is not grid[2]
    for h in range(4, 24, 2):
        _spatial_grid(h, 8, first)
    assert len(first) == 8
    first.clear()
    assert not first


@pytest.mark.parametrize("offset", [0, 198.33333333333334, 396.6666666666667])
def test_fp64_offsets_and_mixed_references(offset):
    kwargs = dict(
        text_len=3,
        latent_t=27,
        latent_h=4,
        latent_w=8,
        audio_t=150,
        ref_blocks=[
            dict(kind="image", latent_h=4, latent_w=8),
            dict(
                kind="latent_guide", latent_t=7, latent_h=4, latent_w=8, ref_audio_t=37
            ),
        ],
        temporal_offset=offset,
    )
    cache = {}
    baseline = minimax_h3_packed_sequence_ref2va_blocks(**kwargs)
    equal_packed(
        baseline,
        minimax_h3_packed_sequence_ref2va_blocks(**kwargs, coordinate_cache=cache),
    )
    previous = minimax_h3_packed_sequence_ref2va_blocks(
        **{**kwargs, "temporal_offset": 0}, coordinate_cache=cache
    )
    if offset:
        assert not torch.equal(
            previous["img_position_ids"], baseline["img_position_ids"]
        )
    assert len(cache) == 1


@pytest.mark.parametrize("count", [3, 4])
@pytest.mark.parametrize("case", ["P1", "P2"])
def test_window_templates_preserve_full_layout(count, case):
    packed = minimax_h3_packed_sequence(
        text_len=3,
        latent_t=107,
        latent_h=4,
        latent_w=4,
        audio_t=603,
        include_keyframe_cond=False,
    )
    kwargs = dict(
        latent_shape=(107, 4, 4),
        audio_t=603,
        sigmas={m: [1, 0.7, 0.4, 0.15, 0] for m in ("video", "audio")},
        overlap=0.15,
        device=torch.device("cpu"),
        window_count=count,
    )
    args = (packed, packed["token_tags"], torch.zeros(3, 8))
    baseline = prepare_windows(*args, **kwargs)
    cache = {}
    for _ in range(2):
        reused = prepare_windows(
            *args,
            **kwargs,
            **{("coordinate_cache" if case == "P1" else "index_cache"): cache},
        )
        assert baseline.ranges == reused.ranges
        for left, right in zip(baseline.windows, reused.windows):
            for name in (
                "img_pos",
                "audio_pos",
                "update_mask",
                "audio_update_mask",
                "img_cond_seq_idx",
                "img_target_seq_idx",
                "audio_target_seq_idx",
                "audio_ref_seq_idx",
            ):
                assert torch.equal(
                    getattr(left.branch, name), getattr(right.branch, name)
                ), name
            for name in ("img_position_ids", "block_token_tags"):
                assert torch.equal(
                    left.branch.static_kwargs[name], right.branch.static_kwargs[name]
                ), name
            assert torch.equal(left.audio, right.audio)
    assert len(cache) == 1
