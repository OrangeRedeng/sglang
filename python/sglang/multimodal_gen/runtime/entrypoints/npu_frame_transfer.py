# SPDX-License-Identifier: Apache-2.0
"""Bounded NPU uint8 transfers with explicitly owned host frames."""

import torch


def iter_npu_frames(sample, max_bytes=32 * 1024**2):
    if sample.ndim == 3:
        sample = sample.unsqueeze(1)
    if sample.ndim != 4 or sample.device.type != "npu":
        raise ValueError("Expected NPU CTHW video")
    frame_bytes = sample.shape[0] * sample.shape[2] * sample.shape[3]
    if frame_bytes > max_bytes or frame_bytes == 0:
        raise ValueError("Frame exceeds transfer slot budget")
    chunk = max(1, min(sample.shape[1], max_bytes // frame_bytes))
    module = torch.get_device_module(sample.device)
    producer = module.current_stream(sample.device)
    transfer = module.Stream(device=sample.device)
    # Retain both device staging and host buffers through their completion event.
    pending = []
    try:
        for start in range(0, sample.shape[1], chunk):
            frames = (
                (sample[:, start : start + chunk] * 255)
                .clamp(0, 255)
                .to(torch.uint8)
                .permute(1, 2, 3, 0)
                .contiguous()
            )
            ready = module.Event()
            ready.record(producer)
            host = torch.empty(
                frames.shape, dtype=torch.uint8, device="cpu", pin_memory=True
            )
            with module.stream(transfer):
                transfer.wait_event(ready)
                host.copy_(frames, non_blocking=True)
                done = module.Event()
                done.record(transfer)
            pending.append((host, frames, done))
            if len(pending) == 2:
                host, owned_device, done = pending.pop(0)
                done.synchronize()
                # Consumers may retain frames after the staging slot is released.
                yield from host.numpy().copy()
        for host, owned_device, done in pending:
            done.synchronize()
            yield from host.numpy().copy()
    finally:
        for host, owned_device, done in pending:
            done.synchronize()


class NpuFrameStream:
    """Replayable bounded frame source for encoder retries."""

    def __init__(self, sample):
        self.sample = sample

    def __len__(self):
        return self.sample.shape[1] if self.sample.ndim == 4 else 1

    def __iter__(self):
        return iter_npu_frames(self.sample)

    def __getitem__(self, index):
        if index != 0:
            raise IndexError(index)
        source = iter(self)
        try:
            return next(source)
        finally:
            source.close()
