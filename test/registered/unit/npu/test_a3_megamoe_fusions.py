import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.hardware_backend.npu import a3_fusions
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestA3MegaMoEFusions(unittest.TestCase):
    def test_native_candidate_declines_missing_kwargs_and_wrong_arity(self):
        # An op may be registered with the pre-CANN-9.2 wrapper schema.
        schema = SimpleNamespace(
            arguments=[SimpleNamespace(name="epsilon")], returns=(None,) * 5
        )
        ops = SimpleNamespace(
            npu=SimpleNamespace(
                npu_add_rms_norm_dynamic_quant=SimpleNamespace(
                    default=SimpleNamespace(_schema=schema)
                )
            )
        )
        with patch.object(a3_fusions.torch, "ops", ops):
            try:
                a3_fusions.a3_native_op.cache_clear()
                self.assertIsNone(a3_fusions.a3_dense_norm_quant_op())
                schema.arguments.extend(
                    SimpleNamespace(name=name) for name in ("output_mask", "y_dtype")
                )
                schema.returns = (None,) * 4
                a3_fusions.a3_native_op.cache_clear()
                self.assertIsNone(a3_fusions.a3_dense_norm_quant_op())
            finally:
                a3_fusions.a3_native_op.cache_clear()

    def test_norm_handoff_returns_the_residual_and_per_token_operand(self):
        hidden = torch.ones((4, 32), dtype=torch.bfloat16)
        residual = torch.full_like(hidden, 2)
        summed = hidden + residual
        quant = torch.full_like(hidden, 127, dtype=torch.int8)
        scale = torch.full((4,), 1.0 / 127)
        norm = SimpleNamespace(weight=torch.ones(32), variance_epsilon=1e-6)
        op = Mock(return_value=(quant, None, summed, scale, None))

        (actual_q, actual_scale), actual_residual = (
            a3_fusions.fused_a3_dense_norm_quant(op, hidden, residual, norm)
        )

        self.assertIs(actual_q, quant)
        self.assertIs(actual_scale, scale)
        self.assertIs(actual_residual, summed)
        self.assertEqual(op.call_args.kwargs["output_mask"], [True, False])
        self.assertEqual(op.call_args.kwargs["y_dtype"], torch.int8)

    def test_shared_swiglu_declines_unsupported_width(self):
        op = Mock()
        with patch.object(a3_fusions, "a3_native_op", return_value=op):
            too_wide = torch.empty((1, 8194), dtype=torch.bfloat16)
            self.assertIsNone(a3_fusions.shared_a3_swiglu_quant(too_wide))
            op.assert_not_called()


if __name__ == "__main__":
    unittest.main()
