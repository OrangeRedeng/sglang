"""Native A3 INT8 fusions for floating activations with matching consumers."""

from functools import lru_cache

import torch


@lru_cache(maxsize=None)
def a3_native_op(name, keywords, returns):
    op = getattr(torch.ops.npu, name, None)
    overload = getattr(op, "default", None)
    schema = getattr(overload, "_schema", None)
    if schema is None or len(schema.returns) != returns:
        return None
    if not set(keywords).issubset(arg.name for arg in schema.arguments):
        return None
    return op


def dynamic_int8_linear(layer):
    from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
        NPUW8A8Int8DynamicLinearMethod,
    )

    kernel = getattr(getattr(layer, "scheme", None), "kernel", None)
    return isinstance(
        kernel if kernel is not None else layer.quant_method,
        NPUW8A8Int8DynamicLinearMethod,
    )


def a3_dense_norm_quant_op():
    return a3_native_op(
        "npu_add_rms_norm_dynamic_quant", ("epsilon", "output_mask", "y_dtype"), 5
    )


def fused_a3_dense_norm_quant(op, hidden, residual, norm):
    quant, _, summed, scale, _ = op(
        hidden,
        residual,
        norm.weight,
        epsilon=norm.variance_epsilon,
        output_mask=[True, False],
        y_dtype=torch.int8,
    )
    return (quant, scale), summed


def shared_a3_swiglu_quant(gate_up):
    op = a3_native_op(
        "npu_swiglu_quant", ("activate_left", "quant_mode", "dst_type"), 2
    )
    if (
        op is None
        or gate_up.dtype != torch.bfloat16
        or gate_up.ndim != 2
        or gate_up.shape[0] == 0
        or gate_up.shape[1] % 2
        or gate_up.shape[1] > 8192
    ):
        return None
    return op(
        gate_up.contiguous(), activate_left=True, quant_mode=1, dst_type=torch.int8
    )
