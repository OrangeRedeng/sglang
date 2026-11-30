# SPDX-License-Identifier: Apache-2.0
"""Host admission checks for selective H3 W8A8; no NPU execution."""

from types import SimpleNamespace

import pytest

from sglang.multimodal_gen.runtime.models.dits import minimax_h3 as h3

_ARCH = SimpleNamespace(num_layers=3)


@pytest.fixture
def online_w8a8_selection(monkeypatch):
    from sglang.multimodal_gen.runtime.layers.quantization import w8a8_int_npu

    monkeypatch.setattr(w8a8_int_npu.current_platform, "is_npu", lambda: True)
    projections = ("mlp.fc1", "mlp.fc2", "attn.qkv_proj", "attn.out_proj")
    ignored = ["token_refiner", "final_layer", "condition_proj", "adaln_proj"]
    ignored += [
        f"blocks.{index}.{projection}"
        for index in range(3)
        for projection in projections
        if (index, projection) != (1, "mlp.fc2")
    ]
    return w8a8_int_npu.NPUOnlineW8A8DiffusionConfig(ignored_layers=ignored)


def test_online_adaln_accepts_protected_middle_w8a8(online_w8a8_selection):
    h3._validate_adaln_quantization(
        online_w8a8_selection,
        _ARCH,
        cache_path=None,
        weight_files=["native.safetensors"],
    )
    assert not online_w8a8_selection.is_layer_skipped("blocks.1.mlp.fc2")
    assert online_w8a8_selection.is_layer_skipped("blocks.1.adaln_proj.linear")
    assert online_w8a8_selection.is_layer_skipped("token_refiner.blocks.0.mlp.fc2")


@pytest.mark.parametrize(
    "protected", ["token_refiner", "final_layer", "condition_proj", "adaln_proj"]
)
def test_online_adaln_rejects_unprotected_w8a8(online_w8a8_selection, protected):
    online_w8a8_selection.ignored_layers.remove(protected)
    with pytest.raises(ValueError, match="protected projections"):
        h3._validate_adaln_quantization(
            online_w8a8_selection,
            _ARCH,
            cache_path=None,
            weight_files=["native.safetensors"],
        )


@pytest.mark.parametrize("index", [0, 2])
def test_online_adaln_rejects_quantized_edge_blocks(online_w8a8_selection, index):
    online_w8a8_selection.ignored_layers.remove(f"blocks.{index}.mlp.fc2")
    with pytest.raises(ValueError, match="edge blocks"):
        h3._validate_adaln_quantization(
            online_w8a8_selection,
            _ARCH,
            cache_path=None,
            weight_files=["native.safetensors"],
        )


@pytest.mark.parametrize(
    "cache_path,weight_files", [("sidecar.safetensors", None), (None, [])]
)
def test_adaln_w8a8_rejects_sidecar_or_missing_native_source(
    online_w8a8_selection, cache_path, weight_files
):
    with pytest.raises(ValueError, match="AdaLN cache requires"):
        h3._validate_adaln_quantization(
            online_w8a8_selection,
            _ARCH,
            cache_path=cache_path,
            weight_files=weight_files,
        )


@pytest.mark.parametrize(
    "projections", [["mlp.fc1"], ["mlp.fc2"], ["attn.qkv_proj"], ["mlp.fc1", "mlp.fc2"]]
)
def test_q3_projection_recipe_uses_matching_q0(
    tmp_path, monkeypatch, capsys, projections
):
    import json
    import runpy
    import sys
    from pathlib import Path

    script = (
        Path(__file__).resolve().parents[5]
        / "test/manual/minimax_h3_realtime/research/quantization_cases.py"
    )
    reference = dict(
        method="bf16",
        rank=0,
        checkpoint_manifest_sha256="checkpoint",
        placement="TP2/SP8",
        source_sha="source",
        layers={
            f"blocks.{index}.{projection}": dict(precision="bfloat16")
            for index in range(10)
            for projection in ("mlp.fc1", "mlp.fc2", "attn.qkv_proj", "attn.out_proj")
        },
    )
    path, output = tmp_path / "q0.json", tmp_path / "allowlist.json"
    path.write_text(json.dumps(reference))
    monkeypatch.setenv("H3_QUANT_REFERENCE", str(path))
    monkeypatch.delenv("H3_QUANT_ALLOWLIST", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(script),
            "Q3",
            "checkpoint",
            "TP2/SP8",
            "source",
            str(output),
            "--allowlist-only",
            "--projections",
            *projections,
        ],
    )
    module = runpy.run_path(str(script))
    module["main"]()
    selected = json.loads(output.read_text())
    assert selected == sorted(
        f"blocks.{i}.{projection}" for i in range(1, 9) for projection in projections
    )
    reference["source_sha"] = "stale"
    path.write_text(json.dumps(reference))
    with pytest.raises(SystemExit) as error:
        module["main"]()
    assert error.value.code == 2


def test_w8a8_tuple_consumer_does_not_requantize(monkeypatch):
    import torch
    from unittest.mock import Mock
    from sglang.multimodal_gen.runtime.layers.quantization.w8a8_int_npu import (
        NPUOnlineW8A8DiffusionLinearMethod,
    )

    import sys
    from types import ModuleType

    provider = ModuleType("torch_npu")
    provider.get_npu_format = Mock(return_value=29)
    monkeypatch.setitem(sys.modules, "torch_npu", provider)
    method = NPUOnlineW8A8DiffusionLinearMethod(None)
    output = torch.ones(3, 8, dtype=torch.bfloat16)
    method.kernel = SimpleNamespace(apply=Mock(return_value=output))
    layer = SimpleNamespace(
        params_dtype=torch.bfloat16, weight=torch.zeros(64, 8, dtype=torch.int8)
    )
    values = torch.zeros(3, 64, dtype=torch.int8), torch.ones(3)
    assert method.apply(layer, values) is output
    provider.get_npu_format.assert_called_once_with(layer.weight)
    assert method.consumer_weight_format == 29
    assert method.quant_matmul_calls == 1
    method.kernel.apply.assert_called_once_with(layer, values, None)
    layer.params_dtype = torch.float16
    with pytest.raises(ValueError, match="BF16 output"):
        method.apply(layer, values)
    method.kernel.apply.assert_called_once()


def test_dense_swiglu_schema_checks_keyword_abi(monkeypatch):
    import torch
    from sglang.multimodal_gen.runtime.layers.quantization import w8a8_int_npu as w8

    signature = "npu::npu_dequant_swiglu_quant(Tensor x, *, Tensor? weight_scale=None, Tensor? activation_scale=None, Tensor? bias=None, Tensor? quant_scale=None, Tensor? quant_offset=None, Tensor? group_index=None, bool activate_left=False, int quant_mode=0, int swiglu_mode=0) -> (Tensor, Tensor)"
    op = SimpleNamespace(_schema=torch._C.parse_schema(signature))
    monkeypatch.setattr(
        torch.ops,
        "npu",
        SimpleNamespace(npu_dequant_swiglu_quant=SimpleNamespace(default=op)),
    )
    w8._dense_swiglu_quant_op.cache_clear()
    try:
        assert w8._dense_swiglu_quant_op() is op
        op._schema = torch._C.parse_schema(
            signature.replace("int quant_mode=0", 'str quant_mode="dynamic"')
        )
        w8._dense_swiglu_quant_op.cache_clear()
        assert w8._dense_swiglu_quant_op() is None
        op._schema = torch._C.parse_schema(
            signature.replace(
                "int swiglu_mode=0", "int? dst_type=291, int swiglu_mode=0"
            )
        )
        w8._dense_swiglu_quant_op.cache_clear()
        assert w8._dense_swiglu_quant_op() is None
        op._schema = torch._C.parse_schema(
            signature.replace("Tensor? group_index=None", "Tensor? group_index")
        )
        w8._dense_swiglu_quant_op.cache_clear()
        assert w8._dense_swiglu_quant_op() is None
    finally:
        w8._dense_swiglu_quant_op.cache_clear()


def test_dense_swiglu_producer_order_scale_and_failure_contract(monkeypatch):
    import sys
    import torch
    from unittest.mock import Mock
    from sglang.multimodal_gen.runtime.layers.quantization import w8a8_int_npu as w8

    device = SimpleNamespace(type="npu")
    value = SimpleNamespace(
        device=device,
        dtype=torch.bfloat16,
        ndim=2,
        shape=(3, 128),
        is_contiguous=lambda: True,
    )
    layer = SimpleNamespace(
        params_dtype=torch.bfloat16,
        input_is_parallel=True,
        bias=None,
        weight=SimpleNamespace(dtype=torch.int8, shape=(64, 8)),
    )
    quantized = SimpleNamespace(dtype=torch.int8, shape=(3, 64), device=device)
    scale = SimpleNamespace(dtype=torch.float32, shape=(3,), device=device)
    op = Mock(return_value=(quantized, scale))
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(
            get_npu_format=lambda value: int(w8.NPUACLFormat.ACL_FORMAT_ND)
        ),
    )
    monkeypatch.setattr(w8, "_dense_swiglu_quant_op", lambda: op)
    method = w8.NPUOnlineW8A8DiffusionLinearMethod(None)
    with torch.inference_mode():
        assert method.quantize_swiglu(layer, value) == (quantized, scale)
        op.assert_called_once_with(
            value, activate_left=True, quant_mode=1, swiglu_mode=0
        )
        value.dtype = torch.float16
        assert method.quantize_swiglu(layer, value) is None
        op.assert_called_once()
        value.dtype = torch.bfloat16
        op.side_effect = RuntimeError("device operator failure")
        with pytest.raises(RuntimeError, match="device operator failure"):
            method.quantize_swiglu(layer, value)
        op.side_effect = None
        scale.dtype = torch.bfloat16
        with pytest.raises(RuntimeError, match="scale layout"):
            method.quantize_swiglu(layer, value)
    assert method.swiglu_quant_calls == 1


def test_shape_capture_keeps_true_m_for_later_windows(tmp_path, monkeypatch):
    import json
    import torch
    from sglang.multimodal_gen.runtime.layers.linear import LinearBase
    from sglang.multimodal_gen.runtime.loader import minimax_h3_precision as precision

    layer = LinearBase(4, 6, params_dtype=torch.bfloat16, prefix="blocks.1.mlp.fc2")
    layer.register_parameter(
        "weight",
        torch.nn.Parameter(torch.ones(6, 4, dtype=torch.bfloat16), requires_grad=False),
    )
    model = torch.nn.ModuleList([layer])
    capture_paths = tmp_path / "capture.json"
    capture_paths.write_text(json.dumps([layer.prefix]))
    monkeypatch.setattr(precision, "get_world_rank", lambda: 0)
    for name, value in dict(
        AUDIT=str(tmp_path),
        CHECKPOINT="checkpoint",
        PLACEMENT="TP2/SP8",
        SOURCE="source",
    ).items():
        monkeypatch.setenv(f"SGLANG_H3_QUANT_{name}", value)
    for rows in (16, 12):
        kwargs = dict(
            local_embedding_layout=dict(
                img_row_ids=torch.arange(rows - 4),
                audio_row_ids=torch.arange(rows - 4, rows),
            ),
            block_token_tags=torch.zeros(rows),
        )
        with precision.capture_precision_replay(
            model, kwargs, capture_paths, request_id="request", step=3
        ):
            result = layer.quant_method.apply(
                layer, torch.ones(rows, 4, dtype=torch.bfloat16)
            )
        assert result.shape == (rows, 6)
    receipts = [
        json.loads(line)
        for line in (tmp_path / "shapes-rank-0.jsonl").read_text().splitlines()
    ]
    assert [record["projections"][layer.prefix]["M"] for record in receipts] == [16, 12]
    assert [record["projections"][layer.prefix]["K"] for record in receipts] == [4, 4]
    assert [record["projections"][layer.prefix]["N"] for record in receipts] == [6, 6]
    assert [record["replay_tensor_capture"] for record in receipts] == [True, False]
    assert "apply" not in vars(layer.quant_method)


def test_adaln_quantization_preserves_existing_floating_and_fp8_admission():
    h3._validate_adaln_quantization(
        None, _ARCH, cache_path="sidecar", weight_files=None
    )
    online = SimpleNamespace(get_name=lambda: "fp8", is_checkpoint_fp8_serialized=False)
    h3._validate_adaln_quantization(
        online, _ARCH, cache_path=None, weight_files=["native.safetensors"]
    )
    with pytest.raises(ValueError, match="AdaLN cache requires"):
        h3._validate_adaln_quantization(
            online, _ARCH, cache_path="sidecar", weight_files=None
        )
    online.is_checkpoint_fp8_serialized = True
    with pytest.raises(ValueError, match="AdaLN cache requires"):
        h3._validate_adaln_quantization(
            online, _ARCH, cache_path=None, weight_files=["native.safetensors"]
        )


def test_online_adaln_rejects_empty_w8a8_selection(online_w8a8_selection):
    online_w8a8_selection.ignored_layers.append("blocks.1.mlp.fc2")
    with pytest.raises(ValueError, match="selected middle-block"):
        h3._validate_adaln_quantization(
            online_w8a8_selection,
            _ARCH,
            cache_path=None,
            weight_files=["native.safetensors"],
        )
