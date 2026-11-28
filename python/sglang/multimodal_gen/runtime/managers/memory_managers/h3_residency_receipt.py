# SPDX-License-Identifier: Apache-2.0
"""Profile-only residency observations; no scheduling or placement decisions."""

import json
import time
from contextlib import contextmanager

import torch


def snapshot(stage):
    managers = []
    for name in ("transformer", "video_vae", "audio_vae", "text_encoder"):
        module = getattr(stage, name, None)
        for manager in getattr(module, "layerwise_offload_managers", ()) or ():
            managers.append(
                dict(
                    component=name,
                    enabled=manager.enabled,
                    prefetch_size=manager.prefetch_size,
                    resident_layers=manager.resident_layers,
                    gpu_layers=len(getattr(manager, "_gpu_layers", ())),
                    outstanding_copy_events=len(
                        getattr(manager, "_prefetch_events", {})
                    ),
                    courier_host_wait_s=getattr(manager, "_debug_collect_wait_s", 0),
                    mapped_bytes=getattr(manager, "_mapped_bytes", 0),
                    copy_stream=str(getattr(manager, "copy_stream", None)),
                )
            )
    device = torch.get_device_module()
    memory = {}
    if device.is_available():
        memory = dict(
            allocated=device.memory_allocated(),
            reserved=device.memory_reserved(),
            peak_allocated=device.max_memory_allocated(),
        )
    pss = None
    try:
        with open("/proc/self/smaps_rollup") as f:
            for line in f:
                if line.startswith("Pss:"):
                    pss = int(line.split()[1]) * 1024
    except OSError:
        pass
    return dict(managers=managers, allocator_bytes=memory, process_pss_bytes=pss)


@contextmanager
def observe(stage, batch, logger):
    device = torch.get_device_module()
    pair = None
    if device.is_available():
        stream = device.current_stream()
        pair = (device.Event(enable_timing=True), device.Event(enable_timing=True))
        pair[0].record(stream)
    before = snapshot(stage)
    started = time.monotonic_ns()
    failure = None
    try:
        yield
    except BaseException as error:
        failure = dict(type=type(error).__name__, message=str(error))
        raise
    finally:
        returned = time.monotonic_ns()
        elapsed = None
        if pair and failure is None:
            pair[1].record(stream)
            pair[1].synchronize()
            elapsed = pair[0].elapsed_time(pair[1])
        logger.info(
            "H3 P04 residency %s",
            json.dumps(
                dict(
                    schema="h3.residency.v1",
                    diagnostic=True,
                    request_id=batch.request_id,
                    rank=torch.distributed.get_rank()
                    if torch.distributed.is_initialized()
                    else 0,
                    stage=stage._component_stage_name(),
                    start_ns=started,
                    host_return_ns=returned,
                    completion_observed_ns=time.monotonic_ns()
                    if elapsed is not None
                    else None,
                    device_elapsed_ms=elapsed,
                    failure=failure,
                    before=before,
                    after=None if failure else snapshot(stage),
                    semantics="host monotonic and separate stream elapsed clocks; spans include waits, not proof of overlap",
                )
            ),
            main_process_only=False,
            local_main_process_only=False,
        )
