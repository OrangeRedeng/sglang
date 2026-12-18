import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.moe import mega_moe
from sglang.srt.layers.moe.utils import AscendOpsConfig, MoeA2ABackend
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestNativeMegaMoEWorkspace(unittest.TestCase):
    def test_explicit_workspace_reserve_only_until_provider_allocation(self):
        group = object()
        buffers = {}
        with (
            envs.SGLANG_NPU_A5_MEGAMOE_WORKSPACE_GIB.override(12),
            patch(
                "sglang.srt.hardware_backend.npu.utils.is_npu_arch35", return_value=True
            ),
            patch(
                "sglang.srt.layers.moe.utils.get_moe_a2a_backend",
                return_value=MoeA2ABackend.ASCEND_OPS,
            ),
            patch(
                "sglang.srt.layers.moe.utils.get_moe_ascend_ops_config",
                return_value=AscendOpsConfig(prefill="fused_op"),
            ),
            patch(
                "sglang.srt.runtime_context.get_parallel",
                return_value=SimpleNamespace(
                    moe_ep_group=SimpleNamespace(device_group=group)
                ),
            ),
            patch.object(
                mega_moe, "get_resources", return_value=SimpleNamespace(buffers=buffers)
            ),
        ):
            self.assertEqual(mega_moe.unallocated_arch35_workspace_gib(), 12)
            buffers[mega_moe._BUFFER_NAME] = {group: object()}
            self.assertEqual(mega_moe.unallocated_arch35_workspace_gib(), 0)


if __name__ == "__main__":
    unittest.main()
