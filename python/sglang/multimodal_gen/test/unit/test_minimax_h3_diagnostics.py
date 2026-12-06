# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from sglang.multimodal_gen.runtime.utils.minimax_h3_diagnostics import (
    assert_error_no_worse_than_reference,
    capture_dit,
    error_metrics,
    load_matched_captures,
    record_activation,
)

WORKLOAD = dict(
    checkpoint_sha256="a" * 64,
    prompt_sha256="b" * 64,
    seed=1101,
    shape={"frame_count": 362},
    task="t2va",
    sigmas={"video": [1, 0]},
    topology=[16, 2, 8, 1],
)


def test_error_envelope_and_bf16_equality():
    expected = torch.tensor([1, 2], dtype=torch.bfloat16)
    eager = torch.tensor([1, 2.015625], dtype=torch.bfloat16)
    worse = torch.tensor([1, 2.03125], dtype=torch.bfloat16)
    assert error_metrics(expected, expected)["bf16_bitwise_equal"]
    assert not error_metrics(eager, expected)["bf16_bitwise_equal"]
    assert (
        assert_error_no_worse_than_reference(expected, eager, expected)["max_abs"] == 0
    )
    with pytest.raises(AssertionError, match="max_abs"):
        assert_error_no_worse_than_reference(worse, eager, expected)


def test_activation_capture_is_bounded_and_removes_hooks_on_failure(tmp_path):
    class Block(torch.nn.Module):
        layer_index = 0

        def forward(self, tensor):
            record_activation("scaled", tensor)
            return tensor + 1

    block = Block()
    model = torch.nn.Module()
    model.blocks = torch.nn.ModuleList([block])
    value = torch.zeros(128, 2, dtype=torch.bfloat16)
    with capture_dit(tmp_path, model, "cpu", 0, 0, workload=WORKLOAD) as capture:
        output = block(value)
        capture((output, value))
        value.fill_(10)
    saved = torch.load(next(tmp_path.glob("*.pt")), weights_only=True)["samples"]
    assert saved["block0/scaled/0"].shape == (32, 2)
    assert saved["noise_pred/audio"].sum() == 0
    assert saved["noise_pred/video"].sum() == 64
    with pytest.raises(RuntimeError, match="cancelled"):
        with capture_dit(tmp_path, model, "cpu", 0, 1, workload=WORKLOAD):
            raise RuntimeError("cancelled")
    assert not block._forward_hooks and not block._forward_pre_hooks
    assert len(list(tmp_path.glob("*.pt"))) == 1


def test_comparison_rejects_mismatched_capture_provenance(tmp_path):
    paths = [tmp_path / f"{i}.pt" for i in range(3)]
    data = {"noise_pred/video": torch.ones(3)}
    provenance = {"rank": 0, "step": 0, "workload": WORKLOAD}
    for path in paths:
        torch.save(
            {"provenance": provenance, "samples": data, "request_id": path.stem}, path
        )
    assert len(load_matched_captures(*paths)[0]) == 3
    for mismatch in (
        dict(provenance, rank=7),
        dict(provenance, step=1),
        dict(provenance, workload=dict(WORKLOAD, seed=123)),
    ):
        torch.save({"provenance": mismatch, "samples": data}, paths[2])
        with pytest.raises(ValueError, match="provenance differs"):
            load_matched_captures(*paths)
