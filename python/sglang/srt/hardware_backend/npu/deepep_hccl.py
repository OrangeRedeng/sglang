"""Startup sizing for the Ascend DeepEP normal-mode HCCL process group."""

import logging
import os

from sglang.srt.arg_groups.model_override_base import model_config_of
from sglang.srt.runtime_context import get_exec, get_parallel, get_schedule

logger = logging.getLogger(__name__)


def _required_mib(rows, hidden, topk, per_round, streamed_dispatch, streamed_combine):
    if min(rows, hidden, topk, per_round) <= 0:
        raise ValueError("DeepEP HCCL sizing needs positive model and token dimensions")
    round_payload = min(rows, per_round) * 3 * hidden * topk
    full_payload = rows * 2 * hidden * topk
    if streamed_combine:
        payload = round_payload
    elif streamed_dispatch:
        payload = max(round_payload, full_payload)
    else:
        payload = full_payload
    # Two directions, each with 106 MiB of framework and metadata, plus padding.
    mib = 1 << 20
    required = 2 * (106 * mib + payload) + 20 * mib
    quantum = 32 * mib
    size = (required + quantum - 1) // quantum * 32
    if size > 4096:
        raise ValueError(
            f"DeepEP normal dispatch requires {size} MiB of HCCL buffer "
            "under the startup estimate. Reduce prefill size or configure "
            "DEEPEP_HCCL_BUFFSIZE explicitly."
        )
    return size


def configure_deepep_hccl(server_args) -> None:
    moe = get_exec().moe
    if (
        moe.moe_a2a_backend != "deepep"
        or moe.deepep_mode not in ("normal", "auto")
        or get_parallel().moe_ep_size <= 1
        or os.environ.get("DEEP_USE_MODE", "default") != "default"
        or os.environ.get("DEEPEP_HCCL_BUFFSIZE")
        or os.environ.get("HCCL_BUFFSIZE")
    ):
        return

    schedule = get_schedule()
    rows = schedule.max_prefill_tokens
    if schedule.chunked_prefill_size is not None and schedule.chunked_prefill_size > 0:
        rows = min(rows, schedule.chunked_prefill_size)

    tokens = os.environ.get("DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS")
    rounds = os.environ.get("DEEPEP_NORMAL_LONG_SEQ_ROUND")
    streamed = tokens is not None and rounds is not None
    if (tokens is None) != (rounds is None):
        raise ValueError("Set both DeepEP normal-mode streaming dimensions together")
    per_round = int(tokens) if streamed else 8192
    if streamed:
        round_count = int(rounds)
        if not (
            32 <= per_round <= 8192
            and 1 <= round_count <= 256
            and per_round * round_count <= 131072
        ):
            raise ValueError("Invalid DeepEP normal-mode streaming dimensions")
    combine = int(os.environ.get("DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ", "0"))
    if not 0 <= combine <= 2147483647:
        raise ValueError("Invalid DeepEP normal-mode combine setting")

    model = model_config_of(server_args).hf_text_config
    if getattr(model, "num_experts_per_tok", None) is None:
        raise ValueError("DeepEP HCCL sizing requires num_experts_per_tok")
    size = _required_mib(
        rows,
        model.hidden_size,
        model.num_experts_per_tok,
        per_round,
        streamed,
        bool(combine),
    )
    os.environ["DEEPEP_HCCL_BUFFSIZE"] = str(size)
    logger.info("DeepEP normal dispatch HCCL buffer: %d MiB", size)
