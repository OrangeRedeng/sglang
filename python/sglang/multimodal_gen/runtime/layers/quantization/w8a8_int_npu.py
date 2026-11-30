# SPDX-License-Identifier: Apache-2.0
"""Online W8A8 INT8 quantization for diffusion linear layers on Ascend NPU."""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any, Optional

import torch

from sglang.multimodal_gen.runtime.layers.linear import LinearBase, LinearMethodBase
from sglang.multimodal_gen.runtime.layers.quantization.configs.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from sglang.multimodal_gen.runtime.models.parameter import ModelWeightParameter
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.utils.weight_attrs import set_weight_attrs
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
    NPUW8A8Int8DynamicLinearMethod,
)
from sglang.srt.hardware_backend.npu.utils import NPUACLFormat, is_ascend_950
from sglang.srt.layers.quantization.utils import _module_path_match, is_layer_skipped

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _dense_swiglu_quant_op():
    packet = getattr(torch.ops.npu, "npu_dequant_swiglu_quant", None)
    op = getattr(packet, "default", None)
    if op is None:
        return None
    arguments = {argument.name: argument for argument in op._schema.arguments}
    if "x" not in arguments or str(arguments["x"].type) != "Tensor":
        return None
    optional_tensors = (
        "weight_scale",
        "activation_scale",
        "bias",
        "quant_scale",
        "quant_offset",
        "group_index",
    )
    if not all(
        name in arguments
        and arguments[name].has_default_value()
        and arguments[name].default_value is None
        and str(arguments[name].type) == "Optional[Tensor]"
        for name in optional_tensors
    ):
        return None
    if not all(
        name in arguments and str(arguments[name].type) == dtype
        for name, dtype in (
            ("activate_left", "bool"),
            ("quant_mode", "int"),
            ("swiglu_mode", "int"),
        )
    ):
        return None
    if any(
        not argument.has_default_value()
        for name, argument in arguments.items()
        if name not in {"x", "activate_left", "quant_mode", "swiglu_mode"}
    ):
        return None
    if any(
        name in arguments and arguments[name].default_value is not None
        for name in ("dst_type", "round_mode", "activate_dim")
    ):
        return None
    if len(op._schema.returns) != 2 or any(
        str(result.type) != "Tensor" for result in op._schema.returns
    ):
        return None
    return op


class NPUOnlineW8A8DiffusionConfig(QuantizationConfig):
    """Quantize full-precision diffusion transformer linears to W8A8."""

    def __init__(
        self,
        ignored_layers: list[str] | None = None,
        packed_modules_mapping: dict[str, list[str]] | None = None,
    ) -> None:
        super().__init__()
        if not current_platform.is_npu():
            raise ValueError("w8a8_int diffusion quantization requires Ascend NPU")
        self.ignored_layers = ignored_layers or []
        self.packed_modules_mapping = packed_modules_mapping or {}

    @classmethod
    def get_name(cls) -> str:
        return "w8a8_int"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.float16, torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> NPUOnlineW8A8DiffusionConfig:
        return cls(
            ignored_layers=cls.get_from_keys_or(config, ["ignored_layers"], None)
        )

    def is_layer_skipped(self, prefix: str) -> bool:
        return any(
            _module_path_match(ignored, prefix) for ignored in self.ignored_layers
        ) or is_layer_skipped(
            prefix,
            self.ignored_layers,
            fused_mapping=self.packed_modules_mapping,
        )

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> Optional[QuantizeMethodBase]:
        if not isinstance(layer, LinearBase):
            return None
        if self.is_layer_skipped(prefix):
            from sglang.multimodal_gen.runtime.layers.linear import (
                UnquantizedLinearMethod,
            )

            return UnquantizedLinearMethod()
        return NPUOnlineW8A8DiffusionLinearMethod(self)

    def get_scaled_act_names(self) -> list[str]:
        return []


class NPUOnlineW8A8DiffusionLinearMethod(LinearMethodBase):
    supports_rank_local_tp_source = True
    uses_explicit_npu_formats = True
    requires_local_weight_conversion = True

    def __init__(self, quant_config: NPUOnlineW8A8DiffusionConfig) -> None:
        self.quant_config = quant_config
        self.kernel = NPUW8A8Int8DynamicLinearMethod(online_weights=True)
        self.swiglu_quant_calls = 0
        self.quant_matmul_calls = 0
        self.consumer_weight_format = None

    def quantize_swiglu(self, layer: torch.nn.Module, x: torch.Tensor):
        if (
            x.device.type != "npu"
            or x.dtype != torch.bfloat16
            or x.ndim != 2
            or not x.is_contiguous()
            or not x.shape[0]
            or torch.is_grad_enabled()
            or torch.compiler.is_compiling()
            or layer.params_dtype != torch.bfloat16
            or not getattr(layer, "input_is_parallel", False)
            or layer.weight.dtype != torch.int8
            or x.shape[1] != 2 * layer.weight.shape[0]
            or layer.weight.shape[0] % 64
            or layer.bias is not None
        ):
            return None
        op = _dense_swiglu_quant_op()
        if op is None:
            return None
        import torch_npu

        if torch_npu.get_npu_format(x) != int(NPUACLFormat.ACL_FORMAT_ND):
            return None
        # Ascend/op-plugin 5760de6: dense BF16, no dequant/smoothing/grouping;
        # standard left activation matches H3's [gate, up] shard order.
        quantized, scale = op(x, activate_left=True, quant_mode=1, swiglu_mode=0)
        if (
            quantized.dtype != torch.int8
            or quantized.shape != (x.shape[0], x.shape[1] // 2)
            or scale.dtype != torch.float32
            or scale.shape != (x.shape[0],)
            or quantized.device != x.device
            or scale.device != x.device
        ):
            raise RuntimeError("Unexpected dense SwiGLU W8A8 output/scale layout")
        self.swiglu_quant_calls += 1
        return quantized, scale

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        weight = ModelWeightParameter(
            data=torch.empty(
                sum(output_partition_sizes),
                input_size_per_partition,
                dtype=params_dtype,
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=extra_weight_attrs.get("weight_loader"),
        )
        layer.register_parameter("weight", weight)

    def _process_weight_on_load(self, layer: torch.nn.Module) -> None:
        if getattr(layer, "_w8a8_weight_processed", False):
            return
        if not all(
            callable(getattr(torch.ops.npu, name, None))
            for name in ("npu_dynamic_quant", "npu_quant_matmul")
        ):
            raise RuntimeError(
                "W8A8 requires the Ascend dynamic-quant and quantized matmul operators"
            )
        weight = layer.weight.data
        if weight.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError(
                "w8a8_int diffusion quantization requires FP16 or BF16 "
                f"weights, got {weight.dtype}"
            )
        import torch_npu

        nz_requested = not envs.SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT.get()
        if nz_requested and not is_ascend_950():
            # The kernel casts the final INT8 [K, N] shard after replacement;
            # TorchNPU otherwise silently allocates ND for internal formats.
            torch_npu.npu.config.allow_internal_format = True
        self.kernel.process_weights_after_loading(layer)
        actual_format = torch_npu.get_npu_format(layer.weight)
        if nz_requested and actual_format != int(NPUACLFormat.ACL_FORMAT_FRACTAL_NZ):
            logger.warning(
                "W8A8 NZ fallback layer=%s shape=%s dtype=%s actual_format=%s",
                getattr(layer, "prefix", ""),
                tuple(layer.weight.shape),
                layer.weight.dtype,
                actual_format,
            )
        set_weight_attrs(layer.weight, {"input_dim": 1, "output_dim": 0})
        layer._w8a8_weight_processed = True

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        self._process_weight_on_load(layer)
        # Convert GEMM bias once instead of on every denoising step.
        if layer.bias is not None and not layer.skip_bias_add:
            layer.bias.data = layer.bias.data.to(torch.float32)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if isinstance(x, tuple):
            # SRT's tuple consumer returns BF16; keep this adapter contract explicit.
            quantized, scale = x
            if (
                layer.params_dtype != torch.bfloat16
                or quantized.dtype != torch.int8
                or quantized.ndim != 2
                or quantized.shape[1] != layer.weight.shape[0]
                or scale.dtype != torch.float32
                or scale.shape != (quantized.shape[0],)
                or quantized.device != layer.weight.device
                or scale.device != quantized.device
            ):
                raise ValueError(
                    "Prequantized W8A8 requires 2D INT8 rows and FP32 per-token scales for BF16 output"
                )
            return self._apply_kernel(layer, x, bias)
        input_shape = x.shape
        output_dtype = x.dtype
        if output_dtype not in (torch.float16, torch.bfloat16):
            raise ValueError(
                "w8a8_int diffusion quantization requires FP16 or BF16 "
                f"activations, got {output_dtype}"
            )
        x = x.reshape(-1, x.shape[-1])
        output = self._apply_kernel(layer, x, bias)
        return output.reshape(*input_shape[:-1], output.shape[-1])

    def _apply_kernel(self, layer, x, bias):
        if torch.compiler.is_compiling():
            return self.kernel.apply(layer, x, bias)
        if self.consumer_weight_format is None:
            import torch_npu

            # Sample the consumer's tensor once, without a device sync or cast.
            self.consumer_weight_format = torch_npu.get_npu_format(layer.weight)
        output = self.kernel.apply(layer, x, bias)
        self.quant_matmul_calls += 1
        return output
