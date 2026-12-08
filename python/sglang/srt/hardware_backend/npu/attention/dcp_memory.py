"""Bounded DCP runtime headroom for the packed read and gather prefetch."""

import logging

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_exec, get_parallel

logger = logging.getLogger(__name__)


def runtime_gather_reserve_bytes(
    model,
    tokens,
    *,
    context_tokens=0,
    kv_element_size=2,
    page_size=128,
):
    """Device bytes the DCP extend gather needs beyond the KV pool, so the
    pool sizing leaves them free. The caller gates on DCP enabled.
    """
    row_bytes = 0
    prefix_row_bytes = 0
    projection_bytes = 0
    stream_projection = (
        envs.SGLANG_NPU_A3_MEGAMOE_LOCAL_ROWS.get()
        and envs.SGLANG_NPU_A3_MEGAMOE_STREAM_LOCAL_PROJECTION.get()
        and get_exec().moe.fuseep_mode == 3
    )
    for layer in model.modules():
        # Prepared projection rings are already resident in the free-memory sample.
        projection = getattr(layer, "w_vc_qrep", None)
        if projection is None:
            projection = getattr(layer, "w_vc_stream_shard", None)
        if projection is None:
            projection = getattr(layer, "w_vc", None)
        if projection is not None and getattr(layer, "use_dsa", False):
            hidden = layer.o_proj.output_size
            row_bytes = max(row_bytes, 2 * tokens * hidden * projection.element_size())
            prefix_row_bytes = max(
                prefix_row_bytes,
                (layer.kv_lora_rank + layer.qk_rope_head_dim) * kv_element_size,
            )
            if stream_projection:
                tp = get_parallel().attn_tp_size
                heads = layer.num_local_heads * tp
                value_width = heads * layer.v_head_dim
                local_rows = (tokens + tp - 1) // tp
                # Budget O's full weight and send buffer, V's full weight
                # when it isn't resident, and the full-head local V output.
                projection_elements = (
                    value_width * hidden
                    + (value_width // tp) * hidden
                    + local_rows * value_width
                )
                if getattr(layer, "w_vc_full", None) is None:
                    projection_elements += value_width * layer.kv_lora_rank
                projection_bytes = max(
                    projection_bytes, projection_elements * projection.element_size()
                )
    if not prefix_row_bytes or not context_tokens:
        return 0
    parallel = get_parallel()
    # Only one request uses the packed buffers. Charge both persistent slots
    # and their transient local reads/padding alongside the existing budget
    # for the position-ordered fallback.
    dcp_size = parallel.dcp_size
    cycle = page_size * dcp_size
    padded_context = context_tokens + page_size * (dcp_size - 1)
    local_rows = ((context_tokens + cycle - 1) // cycle) * page_size
    prefix_bytes = 2 * padded_context * prefix_row_bytes
    local_sends = 4 * local_rows * prefix_row_bytes
    # Native EP kernels also need non-Torch memory.
    ep_size = parallel.moe_ep_size
    native_headroom = (1 << 30) if ep_size > 1 else 0
    if native_headroom and get_exec().moe.fuseep_mode == 3:
        from deep_ep import Buffer

        geometries = {
            (layer.hidden_size, layer.num_experts)
            for layer in model.modules()
            if getattr(layer, "moe_ep_size", 1) > 1
            and hasattr(layer, "hidden_size")
            and hasattr(layer, "num_experts")
        }
        if not geometries:
            raise RuntimeError(
                "Cannot budget MegaMoE communication without expert geometry"
            )
        capacity = envs.SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK.get()
        communication_bytes = max(
            Buffer.get_low_latency_rdma_size_hint(capacity, hidden, ep_size, experts)
            for hidden, experts in geometries
        )
        logger.info(
            "MegaMoE memory reserve: communication hint=%d bytes; native workspace allowance=%d bytes",
            communication_bytes,
            native_headroom,
        )
        native_headroom += communication_bytes
    return row_bytes + prefix_bytes + local_sends + native_headroom + projection_bytes
