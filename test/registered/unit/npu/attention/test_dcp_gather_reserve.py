"""Host checks for the DCP runtime gather reserve.

These run the shipped ``runtime_gather_reserve_bytes`` with
``get_parallel`` replaced, so they pin the reserve arithmetic that sizes the
KV pool: page-aware padding of the gathered prefix, page-cycle-aligned local
rows, and one native-EP headroom that is counted exactly once. A wrong
reserve either over-commits HBM or leaves it idle, so the numbers are checked
against hand-computed values rather than only against inequalities.

Host checks do not prove native kernels, HCCL, or on-device memory safety.
"""

import ast
import logging
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

REPO = Path(__file__).resolve().parents[5]
SOURCE = "python/sglang/srt/hardware_backend/npu/attention/dcp_memory.py"
GiB = 1 << 30


def load_reserve():
    """Compile the shipped reserve function with only ``get_parallel`` replaced."""
    namespace = {}
    body = ast.parse((REPO / SOURCE).read_text()).body
    chosen = [
        node
        for node in body
        if isinstance(node, ast.FunctionDef)
        and node.name == "runtime_gather_reserve_bytes"
    ]
    assert chosen, f"{SOURCE}: runtime_gather_reserve_bytes not found"
    module = ast.Module(
        chosen
        + [
            node
            for node in body
            if isinstance(node, ast.ImportFrom)
            and any(alias.name == "get_parallel" for alias in node.names)
        ],
        type_ignores=[],
    )
    exec(compile(module, str(REPO / SOURCE), "exec"), namespace)
    return namespace["runtime_gather_reserve_bytes"]


class _Parallel:
    def __init__(self, dcp_size, moe_ep_size):
        self.dcp_size = dcp_size
        self.moe_ep_size = moe_ep_size


def _layer(latent, rope, hidden, element_size=2):
    """One DSA layer: its replicated V projection carries the per-row bytes."""
    return SimpleNamespace(
        w_vc=torch.empty(latent, dtype=torch.float32),
        use_dsa=True,
        o_proj=SimpleNamespace(output_size=hidden),
        kv_lora_rank=latent,
        qk_rope_head_dim=rope,
    )


class _Model:
    def __init__(self, *layers):
        self._layers = layers

    def modules(self):
        return iter(self._layers)


class TestDcpGatherReserve(CustomTestCase):
    def setUp(self):
        self.reserve = load_reserve()
        self._parallel = None
        self._logging = logging.getLogger("dcp-reserve-test")

    def reserve_for(self, model, tokens, parallel, **kwargs):
        namespace = self.reserve.__globals__
        saved = namespace.get("get_parallel")
        namespace["get_parallel"] = lambda: parallel
        try:
            return self.reserve(model, tokens, **kwargs)
        finally:
            if saved is not None:
                namespace["get_parallel"] = saved
            else:
                namespace.pop("get_parallel", None)

    def test_page_aware_prefix_and_local_rows(self):
        """The gathered prefix pads to a page per rank; local rows to a cycle."""
        model = _Model(_layer(latent=16, rope=4, hidden=32))
        tokens, context, page, dcp = 128, 5000, 128, 4
        # w_vc is float32 in the stub: element_size 4 -> 2 * tokens * hidden * 4.
        row_bytes = 2 * tokens * 32 * 4
        # (latent + rope) * kv_element_size(2) is the per-row prefix bytes.
        prefix_row_bytes = (16 + 4) * 2
        padded_context = context + page * (dcp - 1)  # 5000 + 384
        cycle = page * dcp  # 512
        local_rows = ((context + cycle - 1) // cycle) * page  # ceil(5000/512)*128
        prefix_bytes = 2 * padded_context * prefix_row_bytes
        local_sends = 4 * local_rows * prefix_row_bytes
        expected = (
            row_bytes + prefix_bytes + local_sends
        ) + 0  # EP=1 -> no native headroom
        got = self.reserve_for(
            model, tokens, _Parallel(dcp, moe_ep_size=1), context_tokens=context
        )
        self.assertEqual(got, expected)
        # The page-aware local-row count exceeds the naive per-rank share.
        self.assertGreater(local_rows, (context + dcp - 1) // dcp)

    def test_native_ep_headroom_is_counted_exactly_once(self):
        """EP > 1 adds one GiB of native headroom; EP == 1 adds none."""
        model = _Model(_layer(latent=16, rope=4, hidden=32))
        tokens, context = 128, 4096
        without_ep = self.reserve_for(
            model, tokens, _Parallel(4, moe_ep_size=1), context_tokens=context
        )
        with_ep = self.reserve_for(
            model, tokens, _Parallel(4, moe_ep_size=8), context_tokens=context
        )
        self.assertEqual(with_ep - without_ep, GiB)
        # And the caller no longer adds a second EP allowance on top.
        source = (
            REPO / "python/sglang/srt/mem_cache/kv_cache_configurator.py"
        ).read_text()
        self.assertNotIn(
            "slack_gb += 1",
            source.split("runtime_gather_reserve_bytes(")[1].split(
                "prefill_max_requests"
            )[0],
        )

    def test_no_dsa_layer_or_context_reserves_nothing(self):
        empty = _Model()
        self.assertEqual(
            self.reserve_for(empty, 128, _Parallel(4, 8), context_tokens=4096), 0
        )
        model = _Model(_layer(16, 4, 32))
        self.assertEqual(
            self.reserve_for(model, 128, _Parallel(4, 8), context_tokens=0), 0
        )


if __name__ == "__main__":
    unittest.main()
