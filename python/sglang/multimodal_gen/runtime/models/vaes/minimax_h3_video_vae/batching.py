# SPDX-License-Identifier: Apache-2.0
"""Order-preserving batches of complete H3 tiles and temporal windows."""

from collections.abc import Callable, Iterator, Sequence

import torch


def partitions(
    values: Sequence[torch.Tensor], *, capacity: int
) -> Iterator[tuple[int, int]]:
    """Group adjacent equal-shaped tensors without reordering samples."""
    if capacity < 1:
        raise ValueError("Batch capacity must be positive")
    start = 0
    while start < len(values):
        first = values[start]
        if first.shape[0] < 1:
            raise ValueError("Cannot batch empty sample dimensions")
        width = max(1, capacity // int(first.shape[0]))
        stop = start + 1
        key = (first.shape, first.dtype, first.device)
        while stop < len(values) and stop - start < width:
            value = values[stop]
            if (value.shape, value.dtype, value.device) != key:
                break
            stop += 1
        yield start, stop
        start = stop


def forward_many(
    values, *, forward: Callable, capacity: int, collector=None, observer=None
):
    """Run complete samples; collect class tokens for single-tile encoder calls."""
    outputs = []
    for start, stop in partitions(values, capacity=capacity):
        group = values[start:stop]
        batch = int(group[0].shape[0])
        x = group[0] if len(group) == 1 else torch.cat(group, dim=0)
        y = forward(x)
        if observer is not None:
            observer(
                dict(
                    tile_count=len(group),
                    sample_batch=int(x.shape[0]),
                    input_shape=list(x.shape),
                    input_stride=list(x.stride()),
                    input_dtype=str(x.dtype),
                    output_shape=list(y.shape),
                    padding="none; adjacent equal shapes only",
                    fallback_reason=(
                        "remaining local tiles or shape boundary"
                        if len(group) * batch < capacity
                        else None
                    ),
                )
            )
        if y.shape[0] != len(group) * batch:
            raise RuntimeError("Batched VAE changed the leading sample dimension")
        if collector is not None:
            collector.collect()
        outputs.extend(
            [y] if len(group) == 1 else y.unflatten(0, (len(group), batch)).unbind(0)
        )
    return outputs


def decode_windows(
    vae, z, *, head, tail, count: int, window_limit: int, owner_only: bool = False
) -> Iterator[tuple[int, torch.Tensor]]:
    """Only equal-shaped adjacent windows share a forward; time stays an axis."""
    if window_limit < 0:
        raise ValueError("Window batch limit cannot be negative")
    windows = []
    for index in range(count):
        start = index * vae.tokens_chunk_size
        value = z[:, :, start : start + vae.tokens_chunk_size + vae.token_overlap]
        if index == 0 and head is not None:
            value = torch.cat([head, value], dim=2)
        if index == count - 1 and tail is not None:
            value = torch.cat([value, tail], dim=2)
        windows.append(value)
    limit = window_limit or max(1, len(windows))
    for start, stop in partitions(windows, capacity=limit * int(z.shape[0])):
        group = windows[start:stop]
        value = group[0] if len(group) == 1 else torch.cat(group, dim=0)
        if getattr(vae, "_p02_receipt", None) is not None:
            vae._p02_window_context = dict(
                first_window=start,
                stop_window=stop,
                temporal_start=start * vae.tokens_chunk_size,
                token_overlap=vae.token_overlap,
                head_padding=head is not None and start == 0,
                tail_padding=tail is not None and stop == count,
            )
        output = vae._adaptive_decode(value, owner_only=owner_only)
        batch = int(group[0].shape[0])
        if output.shape[0] != len(group) * batch:
            raise RuntimeError("Window decode changed the sample count")
        decoded = (
            [output]
            if len(group) == 1
            else output.unflatten(0, (len(group), batch)).unbind(0)
        )
        for offset, result in enumerate(decoded):
            yield start + offset, result
        # Release the previous output batch before decoding the next group.
        del decoded, output, result
