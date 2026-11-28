# SPDX-License-Identifier: Apache-2.0
"""Bounded final normalized AV latents. Artifacts are immutable CPU-owned copies."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path

import torch

SCHEMA = "h3.av_latents.v1"
STATE_KEY = "minimax_h3_denoise_state"
_EXPORT_LOCK = threading.Lock()
_EXPORTED = set()
ORDERS = {"video": "B,C,T,H,W", "audio": "audio_channel,latent_dim,T"}


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def source_identity():
    root = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(root), *args], text=True
        ).strip()

    return {
        "sha": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain")),
        "diff_sha256": hashlib.sha256(
            git("diff", "HEAD", "--", "python").encode()
        ).hexdigest(),
    }


def validate_identity(identity):
    if not isinstance(identity, dict) or not all(
        identity.get(k) for k in ("checkpoint", "video_decoder", "audio_decoder")
    ):
        raise ValueError(
            "Verified checkpoint/video_decoder/audio_decoder identities are required"
        )


def geometry(batch):
    state = batch.extra[STATE_KEY]
    result = {k: int(state[k]) for k in ("latent_t", "latent_h", "latent_w", "audio_t")}
    result.update(
        fps=int(batch.fps),
        num_frames=int(batch.num_frames),
        origin=[0, 0, 0],
        position="absolute full-frame; normalized final latents before decoder normalization",
    )
    if any(
        result[k] <= 0
        for k in ("latent_t", "latent_h", "latent_w", "audio_t", "fps", "num_frames")
    ):
        raise ValueError("Invalid H3 geometry")
    return result


def export_latents(
    path, tensors, *, identity, geometry, request_id, source, max_bytes=512 * 1024**2
):
    validate_identity(identity)
    if (
        set(tensors) != set(ORDERS)
        or tensors["video"].ndim != 5
        or tensors["audio"].ndim != 3
    ):
        raise ValueError("Final video and audio latents are required")
    size = sum(x.numel() * x.element_size() for x in tensors.values())
    if size > max_bytes or any(
        x.layout != torch.strided or not x.is_floating_point() for x in tensors.values()
    ):
        raise ValueError("Unsupported layout/dtype or latent byte limit exceeded")
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=".h3-latents-", dir=path.parent))
    try:
        metadata = {}
        for name, tensor in tensors.items():
            if tensor.device.type != "cpu":
                torch.get_device_module(tensor.device).synchronize(tensor.device)
            cpu = tensor.detach().to(device="cpu", copy=True).contiguous()
            file = temp / f"{name}.pt"
            torch.save(cpu, file)
            metadata[name] = dict(
                file=file.name,
                shape=list(cpu.shape),
                stride=list(cpu.stride()),
                source_stride=list(tensor.stride()),
                dtype=str(cpu.dtype),
                ordering=ORDERS[name],
                sha256=digest(file),
                file_bytes=file.stat().st_size,
                tensor_bytes=cpu.numel() * cpu.element_size(),
            )
        manifest = dict(
            schema=SCHEMA,
            identity=identity,
            geometry=geometry,
            request_id=request_id,
            source=source,
            tensors=metadata,
            synchronization="explicit export diagnostic",
            serialization="CPU-owned contiguous tensors, torch weights_only replay",
        )
        (temp / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        # mkdir prevents replacement of an existing artifact, including a racing writer.
        path.mkdir()
        for file in temp.iterdir():
            shutil.move(str(file), path / file.name)
    finally:
        shutil.rmtree(temp)
    return manifest


def load_latents(path, *, identity, geometry, max_bytes=512 * 1024**2):
    validate_identity(identity)
    path = Path(path)
    m = json.loads((path / "manifest.json").read_text())
    if (
        m.get("schema") != SCHEMA
        or m.get("identity") != identity
        or m.get("geometry") != geometry
    ):
        raise ValueError("Replay schema/decoder/checkpoint/geometry mismatch")
    if set(m["tensors"]) != set(ORDERS):
        raise ValueError("Replay requires both AV tensors")
    result = {}
    total = 0
    for name, order in ORDERS.items():
        meta = m["tensors"][name]
        if meta["file"] != f"{name}.pt" or meta["ordering"] != order:
            raise ValueError("Replay tensor ordering/path mismatch")
        file = path / meta["file"]
        total += file.stat().st_size
        if total > max_bytes + 1024 * 1024 or digest(file) != meta["sha256"]:
            raise ValueError("Replay checksum/byte limit mismatch")
        tensor = torch.load(file, map_location="cpu", weights_only=True)
        if (
            not isinstance(tensor, torch.Tensor)
            or list(tensor.shape) != meta["shape"]
            or list(tensor.stride()) != meta["stride"]
            or str(tensor.dtype) != meta["dtype"]
        ):
            raise ValueError("Replay tensor metadata mismatch")
        if tensor.numel() * tensor.element_size() != meta["tensor_bytes"]:
            raise ValueError("Replay tensor size mismatch")
        result[name] = tensor
    return result, m


def configured_identity():
    path = os.environ.get("SGLANG_H3_LATENT_IDENTITY")
    if not path:
        raise ValueError(
            "Set SGLANG_H3_LATENT_IDENTITY to the verified decoder/checkpoint JSON"
        )
    identity = json.loads(Path(path).read_text())
    validate_identity(identity)
    return identity


def rank_path(root):
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    return Path(root) / f"rank-{rank}"


def maybe_replay(batch):
    return bool(os.getenv("SGLANG_H3_LATENT_REPLAY")) and not batch.is_warmup


def decoder_identity(stage, server_args):
    identity = configured_identity()
    config = server_args.pipeline_config
    audio_arch = getattr(getattr(config, "audio_vae_config", None), "arch_config", None)
    identity["runtime_decoder"] = dict(
        model_path=str(server_args.model_path),
        lightvae_path=str(
            getattr(server_args, "minimax_h3_lightvae_decoder_path", None)
        ),
        video_class=type(stage.video_vae).__module__
        + "."
        + type(stage.video_vae).__qualname__,
        audio_class=type(stage.audio_vae).__module__
        + "."
        + type(stage.audio_vae).__qualname__,
        audio_normalization=(
            dict(mean=list(audio_arch.latents_mean), std=list(audio_arch.latents_std))
            if audio_arch is not None
            else None
        ),
        disable_autocast=bool(getattr(server_args, "disable_autocast", False)),
        video_precision=str(getattr(config, "vae_precision", None)),
        audio_precision=str(getattr(config, "audio_vae_precision", None)),
        visual_normalization=dict(
            mean=list(config.vae_config.arch_config.latents_mean),
            std=list(config.vae_config.arch_config.latents_std),
        ),
    )
    return identity


def runtime_device():
    from sglang.multimodal_gen.runtime.platforms import current_platform

    return current_platform.get_local_torch_device()


def replay_decode(stage, batch, server_args, path, identity):
    """Standalone seam: caller initializes the original decoder and parallel groups."""
    tensors, manifest = load_latents(path, identity=identity, geometry=geometry(batch))
    device = runtime_device()
    batch.latents = tensors["video"].to(device)
    batch.audio_latents = tensors["audio"].to(device)
    batch.extra["h3_latent_replay_receipt"] = {
        "producer": manifest["source"],
        "consumer": source_identity(),
        "dit_bypassed": True,
    }
    return stage.forward(batch, server_args)


def maybe_export(batch, identity=None):
    path = os.getenv("SGLANG_H3_LATENT_EXPORT")
    if path and not batch.is_warmup:
        target = rank_path(path).resolve()
        with _EXPORT_LOCK:
            if target in _EXPORTED:
                batch.extra["h3_latent_export_receipt"] = (
                    "per-process export limit reached"
                )
                return
            export_latents(
                target,
                {"video": batch.latents, "audio": batch.audio_latents},
                identity=identity or configured_identity(),
                geometry=geometry(batch),
                request_id=batch.request_id,
                source=source_identity(),
            )
            _EXPORTED.add(target)
            batch.extra["h3_latent_export_receipt"] = str(target)


def prepare_decode(batch, stage, server_args):
    replay = os.getenv("SGLANG_H3_LATENT_REPLAY")
    export = os.getenv("SGLANG_H3_LATENT_EXPORT")
    if not (replay or export) or batch.is_warmup:
        return
    identity = decoder_identity(stage, server_args)
    if replay:
        tensors, manifest = load_latents(
            rank_path(replay), identity=identity, geometry=geometry(batch)
        )
        device = runtime_device()
        batch.latents = tensors["video"].to(device)
        batch.audio_latents = tensors["audio"].to(device)
        batch.extra["h3_latent_replay_receipt"] = {
            "producer": manifest["source"],
            "consumer": source_identity(),
            "dit_bypassed": True,
        }
    maybe_export(batch, identity)
