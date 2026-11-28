# SPDX-License-Identifier: Apache-2.0
"""Opt-in, request-local timing; host and device clocks stay separate."""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from pathlib import Path

import torch

KEY = "h3_research_timing_v1"
CURRENT = ContextVar("h3_timeline", default=None)


def host_intervals(rows):
    points = sorted({p for r in rows for p in (r["start_ns"], r["end_ns"])})
    exclusive, union = {}, 0
    for start, end in zip(points, points[1:]):
        active = [r for r in rows if r["start_ns"] <= start < r["end_ns"]]
        if active:
            union += end - start
        if len(active) == 1:
            name = active[0]["name"]
            exclusive[name] = exclusive.get(name, 0) + end - start
    return {"union_ns": union, "exclusive_ns": exclusive}


class Timeline:
    def __init__(self, request_id, directory, mode="host", limit=512):
        if mode not in {"host", "events", "sync"}:
            raise ValueError("H3 timing mode must be host/events/sync")
        self.request_id, self.directory, self.mode = request_id, Path(directory), mode
        self.rows, self.events, self.limit = [], [], limit
        self.dropped = 0
        self.lock = threading.Lock()
        self.origin = time.monotonic_ns()
        self.token = uuid.uuid4().hex
        self.rank = (
            torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        )

    @contextmanager
    def span(self, name, device=None):
        with self.lock:
            full = len(self.rows) >= self.limit
            if full:
                self.dropped += 1
        if full:
            yield
            return
        module, stream, pair = None, None, None
        if (
            self.mode != "host"
            and device is not None
            and torch.device(device).type != "cpu"
        ):
            module = torch.get_device_module(device)
            stream = module.current_stream(device)
            if self.mode == "sync":
                module.synchronize(device)
            else:
                pair = (
                    module.Event(enable_timing=True),
                    module.Event(enable_timing=True),
                )
                pair[0].record(stream)
        start = time.monotonic_ns()
        failed = False
        token = CURRENT.set(self)
        try:
            yield
        except BaseException:
            failed = True
            raise
        finally:
            CURRENT.reset(token)
            returned = time.monotonic_ns()
            if pair:
                pair[1].record(stream)
            if module and self.mode == "sync":
                module.synchronize(device)
            row = dict(
                name=name,
                start_ns=start,
                end_ns=returned,
                completion_observed_ns=time.monotonic_ns()
                if module and self.mode == "sync"
                else None,
                thread=threading.get_ident(),
                stream=str(stream) if stream else None,
                failed=failed,
            )
            with self.lock:
                if len(self.rows) < self.limit:
                    self.rows.append(row)
                    if pair:
                        self.events.append((row, pair))
                else:
                    self.dropped += 1

    def flush(self):
        for row, (start, end) in self.events:
            end.synchronize()  # Diagnostic only; never enabled by ordinary inference.
            row["device_elapsed_ms"] = start.elapsed_time(end)
            row["device_completion_observed_ns"] = time.monotonic_ns()
        receipt = dict(
            schema="h3.timing.v1",
            request_id=self.request_id,
            rank=self.rank,
            mode=self.mode,
            diagnostic=self.mode != "host",
            clock="host monotonic_ns, process-local",
            origin_ns=self.origin,
            boundary="first instrumented stage through worker transport return",
            wall_ns=time.monotonic_ns() - self.origin,
            device_clock="event elapsed only; no host calibration or absolute device timestamps",
            overlap="host intervals may nest; event spans include waits and are not compute occupancy",
            client_delivery_included=False,
            dropped=self.dropped,
            host_intervals=host_intervals(self.rows),
            spans=self.rows,
        )
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"{self.token}.rank{self.rank}.json"
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(receipt, indent=2) + "\n")
        temp.replace(path)
        return path


def timeline(batch, create=False):
    extra = getattr(batch, "extra", None)
    if extra is None:
        return None
    if (
        KEY not in extra
        and create
        and os.getenv("SGLANG_H3_TIMING_DIR")
        and not batch.is_warmup
    ):
        extra[KEY] = Timeline(
            batch.request_id,
            os.environ["SGLANG_H3_TIMING_DIR"],
            os.getenv("SGLANG_H3_TIMING_MODE", "host"),
        )
    return extra.get(KEY)


def span(batch, name, device=None):
    timer = timeline(batch)
    return timer.span(name, device) if timer else nullcontext()
