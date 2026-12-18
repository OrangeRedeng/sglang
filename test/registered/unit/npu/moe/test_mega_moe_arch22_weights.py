import unittest
from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

import torch
from sglang.srt.hardware_backend.npu.moe import mega_moe
from sglang.srt.layers.moe.utils import AscendOpsConfig
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestArch22MegaMoEWeights(CustomTestCase):
    def test_dispatch_phases_keep_their_weight_representations(self):
        for prefill, decode in product(
            ("alltoallv", "fused_op"), ("low_latency", "fused_op")
        ):
            with (
                self.subTest(prefill=prefill, decode=decode),
                patch(
                    "sglang.srt.hardware_backend.npu.utils.is_npu_arch35",
                    return_value=False,
                ),
                patch.object(
                    mega_moe, "format_cast", side_effect=lambda x, _: x, create=True
                ),
                patch.object(
                    mega_moe,
                    "_arch22_expert_views",
                    side_effect=lambda stacked, **_: list(stacked.unbind()),
                ),
            ):
                config = AscendOpsConfig(prefill=prefill, decode=decode)
                original = torch.arange(64, dtype=torch.int8).reshape(2, 4, 8)
                layer = SimpleNamespace(
                    dispatcher=SimpleNamespace(moe_ascend_ops_config=config),
                    w2_weight=torch.nn.Parameter(original.clone(), requires_grad=False),
                )
                self.assertEqual(
                    mega_moe.prepare_mega_moe_arch22_weights(layer, "w2"),
                    config.uses_fused_op,
                )
                if config.uses_fused_op:
                    prepared = layer._mega_moe_w2_weights
                    torch.testing.assert_close(
                        layer.w2_weight, original.transpose(1, 2)
                    )
                    layer.w2_weight[1, 0, 0] = 127
                    self.assertEqual(prepared.experts[1][0, 0].item(), 127)

                    ptr = prepared.experts[0].data_ptr()
                    layer.w2_weight.data = original.clone() + 1
                    mega_moe.prepare_mega_moe_arch22_weights(layer, "w2")
                    self.assertEqual(prepared.experts[0].data_ptr(), ptr)
                    torch.testing.assert_close(
                        layer.w2_weight, (original + 1).transpose(1, 2)
                    )
                else:
                    self.assertFalse(hasattr(layer, "_mega_moe_w2_weights"))
                    torch.testing.assert_close(layer.w2_weight, original)

    def test_w4a8_bits_and_compensation_for_fused_phase(self):
        weight = torch.zeros((3, 2), dtype=torch.int32)
        scales = torch.arange(1, 17, dtype=torch.float32).view(1, -1)
        compensation = torch.arange(16, dtype=torch.float16).view(1, -1)
        layer = SimpleNamespace(
            _mega_moe_w2_weights=SimpleNamespace(experts=[weight]),
            w2_weight_scale=scales,
            w2_scale_bias=compensation,
        )

        # EPLB can rewrite the live tensors without running the weight loader.
        with patch.object(mega_moe, "get_exec") as get_exec:
            get_exec.return_value.moe.enable_eplb = True
            weights, packed, biases = mega_moe._arch22_expert_args(
                layer, "w2", int4=True, quantized=True
            )
            scales.fill_(0.5)
            compensation.fill_(7)
            _, migrated_scales, migrated_biases = mega_moe._arch22_expert_args(
                layer, "w2", int4=True, quantized=True
            )
        migrated_bits = migrated_scales[0].view(torch.int64)
        migrated = (migrated_bits & 0xFFFFFFFF).to(torch.int32).view(torch.float32)
        torch.testing.assert_close(migrated, scales[0])
        torch.testing.assert_close(migrated_biases[0], compensation[0].float())

        self.assertIs(weights[0], weight)
        self.assertEqual(packed[0].dtype, torch.uint64)
        bits = packed[0].view(torch.int64)
        self.assertTrue(((bits >> 46) == 1).all())
        decoded = (bits & 0xFFFFFFFF).to(torch.int32).view(torch.float32)
        torch.testing.assert_close(decoded, torch.arange(1, 17, dtype=torch.float32))
        torch.testing.assert_close(biases[0], torch.arange(16, dtype=torch.float32))


if __name__ == "__main__":
    unittest.main()
