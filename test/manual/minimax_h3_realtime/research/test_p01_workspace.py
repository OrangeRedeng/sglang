# SPDX-License-Identifier: Apache-2.0
import importlib.util
import sys
from pathlib import Path

import pytest
import torch

PATH = (
    Path(__file__).resolve().parents[4]
    / "python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/scheduler_workspace.py"
)
spec = importlib.util.spec_from_file_location("scheduler_workspace", PATH)
w = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = w
spec.loader.exec_module(w)


def test_leases_isolate_concurrent_consumers_and_wait_for_completion():
    pool = w.ScratchPool(max_entries=2)
    tensor = torch.zeros(32)
    a, b = pool.acquire(tensor, "r0"), pool.acquire(tensor, "r0")
    assert a["tensor"].data_ptr() != b["tensor"].data_ptr()
    assert pool.acquire(tensor, "r0") is None
    pool.release(a)

    class Pending:
        def query(self):
            return False

    a["event"] = Pending()
    assert pool.acquire(tensor, "r0") is None
    a["event"] = None
    assert pool.acquire(tensor, "r0") is a
    assert pool.receipt()["reuse_hits"] == 1


def test_revision_shape_and_byte_limits():
    pool = w.ScratchPool(max_bytes=128, max_entries=2)
    a = pool.acquire(torch.zeros(16), "weights-v0")
    pool.release(a)
    b = pool.acquire(torch.zeros(16), "weights-v1")
    assert b is not a
    pool.release(b)
    c = pool.acquire(torch.zeros(32), "weights-v1")
    assert c["tensor"].shape == (32,)
    assert pool.receipt()["allocated_bytes"] <= 128
    assert pool.acquire(torch.zeros(33), "weights-v1") is None


def test_scheduler_parity_and_exception_cleanup(monkeypatch):
    pool = w.ScratchPool()
    monkeypatch.setattr(w, "_POOL", pool)

    @w.scheduler_workspace
    def scheduler(*, model, device="cpu", fail=False):
        x = torch.arange(32, dtype=torch.float32)
        out = w.scratch_like(x)
        torch.mul(x, 0.7, out=out)
        torch.add(x, out, out=out)
        if fail:
            raise RuntimeError("cancelled")
        return out.clone()

    model = object()
    reference = scheduler(model=model)
    monkeypatch.setenv("SGLANG_H3_SCHEDULER_WORKSPACE", "1")
    for _ in range(2):
        assert torch.equal(scheduler(model=model), reference)
    with pytest.raises(RuntimeError, match="cancelled"):
        scheduler(model=model, fail=True)
    assert pool.receipt()["leased"] == 0
    assert pool.receipt()["allocation_count"] == 1
