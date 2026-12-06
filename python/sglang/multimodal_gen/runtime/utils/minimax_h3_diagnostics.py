# SPDX-License-Identifier: Apache-2.0
"""Bounded eager DiT activation capture for numerical comparisons."""

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
from pathlib import Path
from re import fullmatch

import torch

_active_capture = ContextVar("minimax_h3_capture", default=None)


def record_activation(name, tensor):
    capture = _active_capture.get()
    if capture is not None:
        capture(name, tensor)


@contextmanager
def capture_dit(
    directory, model, request_id, rank, step, *, workload, local_layout=None
):
    if not fullmatch(r"[0-9a-f]{64}", workload.get("checkpoint_sha256", "")):
        raise ValueError("DiT capture requires a verified checkpoint identity")
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    captures = {}
    selected = {0, len(model.blocks) // 2, len(model.blocks) - 1}
    handles = []
    active_block = None
    counters = Counter()
    modality_rows = {}
    if local_layout is not None:
        for modality, key in (("video", "img_row_ids"), ("audio", "audio_row_ids")):
            rows = local_layout[key]
            if rows.numel():
                modality_rows[modality] = rows[:: (rows.numel() + 31) // 32]

    def store(name, tensor):
        if tensor is not None and tensor.numel():
            stride = (tensor.shape[0] + 31) // 32
            captures[name] = tensor.detach()[::stride].to(device="cpu", copy=True)

    def record(name, tensor):
        if active_block is not None:
            key = f"block{active_block}/{name}"
            index = counters[key]
            counters[key] += 1
            if local_layout is None:
                store(f"{key}/{index}", tensor)
            else:
                for modality, rows in modality_rows.items():
                    store(f"{key}/{index}/{modality}", tensor.index_select(0, rows))

    def start(module, _args):
        nonlocal active_block
        active_block = module.layer_index

    def finish(_module, _args, output):
        nonlocal active_block
        record("output", output)
        active_block = None

    def predictions(output):
        for modality, tensor in zip(("video", "audio"), output[:2], strict=True):
            store(f"noise_pred/{modality}", tensor)

    token = _active_capture.set(record)
    try:
        for index in sorted(selected):
            block = model.blocks[index]
            handles.append(block.register_forward_pre_hook(start))
            handles.append(block.register_forward_hook(finish))
        yield predictions
        request = sha256(str(request_id).encode()).hexdigest()
        with (root / f"{request}-rank{rank}-step{step}.pt").open("xb") as output:
            torch.save(
                {
                    "provenance": {"rank": rank, "step": step, "workload": workload},
                    "request_id": str(request_id),
                    "samples": captures,
                },
                output,
            )
    finally:
        for handle in handles:
            handle.remove()
        _active_capture.reset(token)


def error_metrics(actual, expected):
    if actual.shape != expected.shape or actual.numel() == 0:
        raise ValueError("Activation samples must have the same nonempty shape")
    actual_flat = actual.flatten().double()
    expected_flat = expected.flatten().double()
    if not (actual_flat.isfinite().all() and expected_flat.isfinite().all()):
        raise ValueError("Activation samples must be finite")
    error = actual_flat - expected_flat
    expected_norm = expected_flat.norm().item()
    actual_norm = actual_flat.norm().item()
    error_norm = error.norm().item()
    cosine = (
        torch.dot(actual_flat, expected_flat).item() / (actual_norm * expected_norm)
        if actual_norm and expected_norm
        else float(actual_norm == expected_norm)
    )
    return {
        "max_abs": error.abs().max().item(),
        "mean_abs": error.abs().mean().item(),
        "relative_rms": error_norm / expected_norm if expected_norm else None,
        "cosine": max(-1.0, min(cosine, 1.0)),
        "bf16_bitwise_equal": (
            torch.equal(
                actual.contiguous().view(torch.int16),
                expected.contiguous().view(torch.int16),
            )
            if actual.dtype == expected.dtype == torch.bfloat16
            else None
        ),
    }


def assert_error_no_worse_than_reference(actual, eager, expected):
    candidate = error_metrics(actual, expected)
    reference = error_metrics(eager, expected)
    for metric in ("max_abs", "mean_abs", "relative_rms"):
        if reference[metric] is not None and candidate[metric] > reference[metric]:
            raise AssertionError(f"{metric}: {candidate[metric]} > {reference[metric]}")
    if candidate["cosine"] < reference["cosine"] - 1e-12:
        raise AssertionError(f"cosine: {candidate['cosine']} < {reference['cosine']}")
    return candidate


def load_matched_captures(*paths):
    captures = [
        torch.load(path, map_location="cpu", weights_only=True) for path in paths
    ]
    provenance = captures[0].get("provenance")
    if not provenance or any(item.get("provenance") != provenance for item in captures):
        raise ValueError(
            "Capture rank, step or workload provenance differs or is missing"
        )
    for key in (
        "checkpoint_sha256",
        "prompt_sha256",
        "seed",
        "shape",
        "task",
        "sigmas",
        "topology",
    ):
        if key not in provenance.get("workload", {}):
            raise ValueError(f"Capture workload provenance is missing {key}")
    return [item["samples"] for item in captures], provenance


def main():
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description="Compare matched H3 activation captures"
    )
    parser.add_argument("candidate", type=Path)
    parser.add_argument("eager", type=Path)
    parser.add_argument(
        "--expected", type=Path, help="Independent reference for the error envelope"
    )
    args = parser.parse_args()
    try:
        paths = [args.candidate, args.eager]
        if args.expected:
            paths.append(args.expected)
        samples, provenance = load_matched_captures(*paths)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    candidate, eager = samples[:2]
    expected = samples[2] if args.expected else None
    common = candidate.keys() & eager.keys()
    if not common:
        parser.error("The captures have no common activation samples")
    report = {
        "provenance": provenance,
        "missing_candidate": sorted(eager.keys() - candidate.keys()),
        "missing_eager": sorted(candidate.keys() - eager.keys()),
        "samples": {},
    }
    failures = []
    for key in sorted(common):
        metrics = error_metrics(candidate[key], eager[key])
        if expected is not None:
            if key not in expected:
                failures.append(f"{key}: no independent reference sample")
            else:
                try:
                    metrics["independent_reference"] = (
                        assert_error_no_worse_than_reference(
                            candidate[key], eager[key], expected[key]
                        )
                    )
                except AssertionError as error:
                    failures.append(f"{key}: {error}")
        report["samples"][key] = metrics
    report["envelope_failures"] = failures
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(
        bool(failures or expected is not None and (candidate.keys() != eager.keys()))
    )


if __name__ == "__main__":
    raise SystemExit(main())
