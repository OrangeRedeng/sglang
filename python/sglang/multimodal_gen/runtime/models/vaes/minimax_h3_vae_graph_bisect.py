# SPDX-License-Identifier: Apache-2.0
"""Opt-in real-decoder A/capture/A/A/B/A probe. No media or fake-graph verdicts."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import torch

from .minimax_h3_vae_npu_graph import npu_graph_api_available


def _rank():
    return torch.distributed.get_rank() if torch.distributed.is_initialized() else 0


def _metadata(tensor):
    return dict(
        shape=list(tensor.shape),
        stride=list(tensor.stride()),
        dtype=str(tensor.dtype),
        device=str(tensor.device),
    )


def raw_receipt(tensor):
    """Hash bounded CPU chunks in a declared axis order, without a full host copy."""
    axis = 2 if tensor.ndim == 5 else tensor.ndim - 1
    h = hashlib.sha256()
    width = 1 if tensor.ndim == 5 else 65536
    for index in range(0, tensor.shape[axis], width):
        value = (
            tensor.narrow(axis, index, min(width, tensor.shape[axis] - index))
            .detach()
            .to("cpu")
            .contiguous()
        )
        h.update(value.view(torch.uint8).numpy().tobytes())
    return dict(
        **_metadata(tensor),
        sha256=h.hexdigest(),
        chunk_axis=axis,
        chunk_width=width,
        ordering="ascending axis slices, contiguous bytes inside each slice",
    )


def bisect(vae, a, b, paths):
    if a.device.type != "npu" or not npu_graph_api_available():
        raise RuntimeError("P02 bisection requires real TorchNPU graph execution")
    if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
        raise ValueError("A and B must have the same bucket")
    if a.numel() * a.element_size() > 64 * 1024**2:
        raise ValueError("P02 small-tile input exceeds 64 MiB")
    if vae.training or getattr(vae.decoder, "mask_enabled", False):
        raise ValueError("Probe requires eval decoder with masking off")
    modules = dict(vae.named_modules())
    if len(paths) > 32 or any(path not in modules for path in paths):
        raise ValueError("Choose at most 32 existing decoder module paths")
    stream = torch.npu.current_stream(a.device)
    rows, handles, captured, metadata = [], [], {}, {}
    enabled = False

    def hook(path):
        def record(module, args, output):
            if enabled and isinstance(output, torch.Tensor):
                captured[path] = output.detach().clone()
                metadata[path] = dict(
                    operator=type(module).__module__ + "." + type(module).__qualname__,
                    input=_metadata(args[0])
                    if args and isinstance(args[0], torch.Tensor)
                    else None,
                    output=_metadata(output),
                )

        return record

    static = a.clone()
    vae.decode(static)
    stream.synchronize()
    # Keep the warm rotary state alive while other buckets are exercised later.
    state_refs = getattr(vae.decoder, "_rotary_pos_emb_cache", None)
    graph = torch.npu.NPUGraph()
    try:
        for path in paths:
            handles.append(modules[path].register_forward_hook(hook(path)))
        enabled = True
        eager_a = vae.decode(a).clone()
        eager_layers = {name: value.clone() for name, value in captured.items()}
        captured.clear()
        with torch.npu.graph(graph, stream=stream):
            output = vae.decode(static)
        stream.synchronize()
        graph_layers = dict(captured)
        enabled = False
        rows.append(
            dict(
                phase="capture A",
                exact=torch.equal(output, eager_a),
                semantics="observed capture output, separately reported from explicit replay",
            )
        )
        for label, value in (
            ("first replay A", a),
            ("repeat A", a),
            ("B", b),
            ("return A", a),
        ):
            # Collect matching eager intermediates without replacing graph-owned copies.
            enabled = True
            captured.clear()
            reference = vae.decode(value).clone()
            reference_layers = dict(captured)
            enabled = False
            if label == "return A" and a.numel() * a.element_size() * 2 <= 64 * 1024**2:
                # Replace the module's Python rotary cache, then replay the
                # original graph whose warmed cache references must stay alive.
                vae.decode(torch.cat((a, a), dim=0))
            static.copy_(value)
            graph.replay()
            stream.synchronize()
            comparisons = []
            for name in paths:
                actual, expected = graph_layers.get(name), reference_layers.get(name)
                comparisons.append(
                    dict(
                        path=name,
                        observed=actual is not None and expected is not None,
                        exact=torch.equal(actual, expected)
                        if actual is not None and expected is not None
                        else None,
                        metadata=metadata.get(name),
                    )
                )
            rows.append(
                dict(
                    phase=label,
                    exact=torch.equal(output, reference),
                    layers=comparisons,
                    first_divergence=next(
                        (x["path"] for x in comparisons if x["exact"] is False), None
                    ),
                )
            )
        return dict(
            schema="h3.vae_bisect.v1",
            diagnostic=True,
            input_a=_metadata(a),
            input_b=_metadata(b),
            selected_paths=paths,
            phases=rows,
            warm_state_retained=state_refs is not None,
            eager_repeat_a_exact=all(
                torch.equal(eager_layers[k], captured[k])
                for k in eager_layers
                if k in captured
            ),
            coverage="selected module outputs; not every primitive kernel; hooks add graph clone operations",
        )
    except BaseException as error:
        error.h3_probe_phases = rows
        raise
    finally:
        enabled = False
        for handle in handles:
            handle.remove()


def maybe_bisect(vae, tile):
    root = Path(os.environ["SGLANG_H3_VAE_GRAPH_BISECT_DIR"])
    if getattr(vae, "_p02_bisected", False):
        return
    vae._p02_bisected = True
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"rank-{_rank()}.json"
    if target.exists():
        raise FileExistsError(target)
    # Opt-in deterministic perturbation exercises changed input without changing shape.
    other = tile.clone().mul_(0.5)
    requested = os.getenv(
        "SGLANG_H3_VAE_GRAPH_BISECT_PATHS",
        "post_quant_conv,decoder.x_embedder,decoder.transformer_blocks.0,decoder.norm_out,decoder.proj_out",
    )
    paths = [path for path in requested.split(",") if path]
    report = dict(
        schema="h3.vae_bisect.v1", diagnostic=True, rank=_rank(), status="started"
    )
    try:
        with torch.no_grad():
            report = bisect(vae, tile, other, paths)
            if tile.device.type == "npu":
                original_stream = torch.npu.current_stream(tile.device)
                side = torch.npu.Stream(device=tile.device)
                side.wait_stream(original_stream)
                with torch.npu.stream(side):
                    report["other_stream"] = bisect(vae, tile, other, paths)
                original_stream.wait_stream(side)
            # A different batch bucket preserves each complete temporal tile.
            if tile.numel() * tile.element_size() * 2 <= 64 * 1024**2:
                different = torch.cat((tile, tile), dim=0)
                report["different_bucket"] = bisect(
                    vae, different, different.mul(0.5), paths
                )
                report["return_original_bucket"] = bisect(vae, tile, other, paths)
            report["status"] = (
                "observed; exactness requires all phases and selected paths"
            )
    except BaseException as error:
        report["error"] = dict(
            type=type(error).__name__,
            message=str(error),
            completed_phases=getattr(error, "h3_probe_phases", []),
        )
        report["status"] = "failed"
        raise
    finally:
        with target.open("x") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
