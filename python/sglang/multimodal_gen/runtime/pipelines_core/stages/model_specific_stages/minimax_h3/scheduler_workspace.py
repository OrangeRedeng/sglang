# SPDX-License-Identifier: Apache-2.0
"""Bounded leases for scheduler scratch; outputs and collective storage are excluded."""

from __future__ import annotations

import functools
import logging
import os
import threading
from contextvars import ContextVar

import torch

logger = logging.getLogger(__name__)
_ACTIVE = ContextVar("h3_scheduler_workspace", default=None)


class ScratchPool:
    def __init__(self, max_bytes=256 * 1024**2, max_entries=4):
        self.max_bytes, self.max_entries = max_bytes, max_entries
        self.entries, self.lock = [], threading.Lock()
        self.allocations = self.reuse_hits = self.fallbacks = 0

    def acquire(self, template, revision):
        key = (
            revision,
            template.shape,
            template.stride(),
            template.dtype,
            template.device,
        )
        size = template.numel() * template.element_size()
        with self.lock:
            for entry in self.entries:
                if (
                    entry["key"] == key
                    and not entry["leased"]
                    and (entry["event"] is None or entry["event"].query())
                ):
                    entry["leased"] = True
                    self.reuse_hits += 1
                    return entry
            # Eviction only follows completion, never a barrier or allocator flush.
            for entry in list(self.entries):
                if (
                    len(self.entries) < self.max_entries
                    and sum(e["bytes"] for e in self.entries) + size <= self.max_bytes
                ):
                    break
                if not entry["leased"] and (
                    entry["event"] is None or entry["event"].query()
                ):
                    self.entries.remove(entry)
            if (
                template.layout != torch.strided
                or template.dtype != torch.float32
                or size > self.max_bytes
                or len(self.entries) >= self.max_entries
                or sum(e["bytes"] for e in self.entries) + size > self.max_bytes
            ):
                self.fallbacks += 1
                return None
            entry = dict(
                key=key,
                tensor=torch.empty_like(template),
                bytes=size,
                leased=True,
                event=None,
            )
            self.entries.append(entry)
            self.allocations += 1
            return entry

    def release(self, entry):
        with self.lock:
            tensor = entry["tensor"]
            try:
                if tensor.device.type != "cpu":
                    module = torch.get_device_module(tensor.device)
                    entry["event"] = module.Event()
                    entry["event"].record(module.current_stream(tensor.device))
                entry["leased"] = False
            except BaseException:
                self.entries.remove(entry)
                raise

    def receipt(self):
        with self.lock:
            return dict(
                allocated_bytes=sum(e["bytes"] for e in self.entries),
                allocation_count=self.allocations,
                reuse_hits=self.reuse_hits,
                fallbacks=self.fallbacks,
                leased=sum(e["leased"] for e in self.entries),
            )


_POOL = ScratchPool()


def scratch_like(template):
    active = _ACTIVE.get()
    if active is None:
        return torch.empty_like(template)
    revision, entries = active
    entry = _POOL.acquire(template, revision)
    if entry is None:
        return torch.empty_like(template)
    entries.append(entry)
    return entry["tensor"]


def scheduler_workspace(fn):
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        enabled = os.getenv("SGLANG_H3_SCHEDULER_WORKSPACE") == "1"
        device = kwargs.get("device")
        if enabled and device is not None and torch.device(device).type != "cpu":
            module = torch.get_device_module(device)
            probe = getattr(module, "is_current_stream_capturing", None)
            enabled = callable(probe) and not probe()
        enabled = (
            enabled
            and not torch.compiler.is_compiling()
            and os.getenv("SGLANG_H3_VAE_NPU_GRAPH") != "1"
        )
        if not enabled:
            return fn(*args, **kwargs)
        entries = []
        token = _ACTIVE.set((id(kwargs.get("model")), entries))
        try:
            return fn(*args, **kwargs)
        finally:
            _ACTIVE.reset(token)
            for entry in entries:
                _POOL.release(entry)
            logger.info("H3 scheduler workspace %s", _POOL.receipt())

    return wrapped
