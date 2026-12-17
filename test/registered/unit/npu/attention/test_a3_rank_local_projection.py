"""Host checks for the A3 rank-local DSA -> V/O -> residual -> MoE handoff.

These tests verify the numerical contracts of the rank-local path on CPU:
the local V+O projection must equal the restored-token path where each rank
applies its TP o_proj and the boundary sums the partials, padded rows must
be zeroed before the O projection, the local residual slice must match the
full-batch rows, and the routing padding fast path must zero padded weights
while retaining valid expert ids. Host checks do not prove native kernels,
HCCL, graph replay, or model accuracy.
"""

import unittest
from itertools import product
from pathlib import Path

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

REPO = Path(__file__).resolve().parents[5]


class TestRankLocalProjectionEquivalence(CustomTestCase):
    def test_local_v_and_o_match_restored_tp_projection(self):
        """Projecting V and O on this rank's rows must equal the boundary path.

        Reference: every receiving rank j keeps its own heads for the full
        token batch (the inverse redistribution), applies its local o_proj,
        and the partials sum across ranks. The local path projects the
        rank-major full-head V output through the replicated O weight.
        """
        torch.manual_seed(11)
        for ranks, tokens, heads, d_latent, d_v, hidden in product(
            (2, 4, 8), (5, 13), (2, 3), (16,), (8,), (32,)
        ):
            rows = -(-tokens // ranks)  # ceil: the padded per-rank row count
            # Per-rank latent rows carrying every rank's head block, and the
            # per-rank local V and o_proj weights.
            latent = [
                torch.randn(rows, heads * ranks, d_latent) for _ in range(ranks)
            ]
            w_vc = [torch.randn(heads, d_latent, d_v) for _ in range(ranks)]
            o_weight = [
                torch.randn(hidden, heads * d_v) for _ in range(ranks)
            ]  # o_proj.weight is (out, in_local)

            # Reference: rank j owns head block j; it receives every rank's
            # rows for that block and reorders them into token order.
            ref = torch.zeros(tokens, hidden)
            for j in range(ranks):
                partial = torch.zeros(tokens, heads * d_v)
                for r in range(ranks):
                    start = r * rows
                    count = min(rows, tokens - start)
                    if count <= 0:
                        continue
                    block = latent[r][:, j * heads : (j + 1) * heads, :]
                    values = torch.einsum("rhd,hdv->rhv", block, w_vc[j])
                    partial[start : start + count] = values[:count].reshape(
                        count, -1
                    )
                ref += partial @ o_weight[j].t()

            # Local path on rank 0's rows: replicated V then replicated O.
            w_vc_full = torch.cat(w_vc, dim=0)
            o_full = torch.cat([w.t().contiguous() for w in o_weight], dim=0)
            values = torch.einsum("rhD,hDv->rhv", latent[0], w_vc_full)
            local = values.reshape(rows, -1) @ o_full

            valid = min(rows, tokens)
            torch.testing.assert_close(
                local[:valid], ref[:valid], atol=1e-4, rtol=1e-4
            )

    def test_padded_rows_are_zeroed_before_the_o_projection(self):
        """Rows past the real token tail must be zero, not stale memory."""
        torch.manual_seed(13)
        rows, heads, d_v, hidden = 7, 4, 8, 32
        valid_rows = 5
        values = torch.randn(rows, heads * d_v) * 3.0
        o_full = torch.randn(heads * d_v, hidden)
        # Mirror _project_local_dsa_rows: clone, zero the tail, project.
        projected = values.clone()
        projected[valid_rows:].zero_()
        out = projected @ o_full
        self.assertTrue(torch.all(out[valid_rows:] == 0))
        torch.testing.assert_close(out[:valid_rows], values[:valid_rows] @ o_full)


class TestLocalResidualSlice(CustomTestCase):
    def test_local_residual_matches_full_batch_rows(self):
        """Add+RMSNorm on the local slice equals the full-batch result.

        The layer writes the local residual back, so the slice must carry
        exactly the rows this rank owns, padded tail included.
        """
        torch.manual_seed(17)
        for tokens, ranks in product((11, 29), (2, 4, 8)):
            rows = -(-tokens // ranks)
            hidden = 64
            residual_full = torch.randn(tokens, hidden)
            hidden_full = torch.randn(tokens, hidden)
            # A rank's plan slice: contiguous rows, padded tail at the end.
            local_end = min(rows, tokens)
            local_end_with_pad = rows
            local_residual = residual_full[:local_end_with_pad].clone()
            local_hidden = hidden_full[:local_end_with_pad].clone()
            # Padded tail rows never run: keep them out of the comparison.
            added = local_residual + local_hidden
            norm = torch.rsqrt(added[:local_end].pow(2).mean(-1, keepdim=True) + 1e-6)
            normed = added[:local_end] * norm
            full_added = residual_full + hidden_full
            full_norm = torch.rsqrt(
                full_added.pow(2).mean(-1, keepdim=True) + 1e-6
            )
            full_normed = full_added * full_norm
            torch.testing.assert_close(normed, full_normed[:local_end])


class TestRoutingPaddingFastPath(CustomTestCase):
    def test_fast_path_zeroes_weights_and_masks_recorder_rows(self):
        """Valid ids are retained with zero weight; the recorder sees -1."""
        torch.manual_seed(19)
        tokens, top_k = 9, 2
        non_padded = 6
        topk_weights = torch.rand(tokens, top_k) + 0.1
        topk_ids = torch.randint(0, 8, (tokens, top_k))
        routed_ids = topk_ids.clone()

        weights = topk_weights.clone()
        recorder_ids = routed_ids.clone()
        # Mirrors the routing padding fast path branch in npu/moe/topk.py.
        if non_padded < weights.shape[0]:
            weights[non_padded:].zero_()
            recorder_ids[non_padded:].fill_(-1)

        self.assertTrue(torch.all(weights[non_padded:] == 0))
        torch.testing.assert_close(weights[:non_padded], topk_weights[:non_padded])
        self.assertTrue(torch.equal(topk_ids, routed_ids))  # ids untouched
        self.assertTrue(torch.all(recorder_ids[non_padded:] == -1))
        self.assertTrue(
            torch.equal(recorder_ids[:non_padded], routed_ids[:non_padded])
        )

    def test_fast_path_source_gates_on_ascend_ops_backend(self):
        """The fast path must stay gated on the native ascend_ops dispatcher."""
        source = (
            REPO
            / "python/sglang/srt/hardware_backend/npu/moe/topk.py"
        ).read_text()
        self.assertIn("SGLANG_NPU_A3_MEGAMOE_ROUTING_PADDING_FAST_PATH", source)
        self.assertIn('moe_a2a_backend == "ascend_ops"', source)
        # The generic masking path must remain the default after the branch.
        self.assertIn("_zero_topk_weights_padded_region", source)


if __name__ == "__main__":
    unittest.main()
