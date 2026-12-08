#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
port=${PORT:-30000}

if [[ ${1:-} == bench ]]; then
    [[ $# == 2 ]] || { printf '%s\n' 'Usage: launch.sh bench AISBENCH_DIR' >&2; exit 2; }
    cd -- "$2"
    curl --fail --silent --show-error -X POST "http://127.0.0.1:$port/flush_cache"
    exec python3 aisbench_test.py --input_len 1000000 --output_len 1 \
        --request_rate 0 --dataset_type prefix_cache --prefix_test \
        --seed 4 --repeat_rate 0.99 --data_num 16 --concurrency 16
fi

[[ $# == 3 && $1 == server ]] || {
    printf '%s\n' 'Usage: launch.sh server ARM MODEL_PATH' >&2
    exit 2
}

arms=(
    SGLANG_NPU_A3_MEGAMOE_KEEP_LOCAL_RESIDUAL
    SGLANG_NPU_A3_MEGAMOE_PREFETCH_O
    SGLANG_NPU_A3_MEGAMOE_RESIDENT_O_LAYERS
    SGLANG_NPU_A3_MEGAMOE_O_REDUCE_SCATTER
    SGLANG_NPU_DCP_PACKED_CHUNKS
    SGLANG_NPU_DCP_PACKED_INTERLEAVE_KV
    SGLANG_NPU_DCP_DISABLE_PG_PRIORITY
    SGLANG_NPU_DSA_CACHE_OPERATOR_METADATA
    SGLANG_NPU_DSA_PAIRED_KV_SCATTER
    SGLANG_NPU_DSA_REUSE_Q_LORA_INT8
    SGLANG_NPU_A3_MEGAMOE_OVERLAP_SHARED
    SGLANG_NPU_A3_MEGAMOE_SHARED_SWIGLU_QUANT
    SGLANG_NPU_A3_MEGAMOE_DENSE_NORM_QUANT
)
unset "${arms[@]}"
unset HTTP_PROXY http_proxy HTTPS_PROXY https_proxy ALL_PROXY all_proxy
export PYTHONPATH="$root/python${PYTHONPATH:+:$PYTHONPATH}"
export HCCL_BUFFSIZE=256 DEEPEP_HCCL_BUFFSIZE=2500
export HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo HCCL_OP_EXPANSION_MODE=AIV
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True STREAMS_PER_DEVICE=32
export SGLANG_SET_CPU_AFFINITY=1 SGLANG_DISABLE_OVERLAP_AFTER_PREFILL=1
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1 SGLANG_NPU_USE_MULTI_STREAM=0
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=2048
export SGLANG_NPU_ENABLE_DSA_TOKEN_SHARD_NARROW_A2A=1
export SGLANG_NPU_A3_MEGAMOE_LOCAL_ROWS=1
export SGLANG_NPU_A3_MEGAMOE_ROUTING_PADDING_FAST_PATH=1
export SGLANG_NPU_A3_MEGAMOE_STREAM_LOCAL_PROJECTION=1
export SGLANG_NPU_DSA_CACHE_EXTEND_QUERY_LENS=1
export SGLANG_NPU_DCP_DECODE_Q_PREISSUE=0

case "$2" in
    base) ;;
    residual) export SGLANG_NPU_A3_MEGAMOE_KEEP_LOCAL_RESIDUAL=1 ;;
    prefetch-o) export SGLANG_NPU_A3_MEGAMOE_PREFETCH_O=1 ;;
    resident-o) export SGLANG_NPU_A3_MEGAMOE_RESIDENT_O_LAYERS=4 ;;
    reduce-scatter-o) export SGLANG_NPU_A3_MEGAMOE_O_REDUCE_SCATTER=1 ;;
    chunks-4) export SGLANG_NPU_DCP_PACKED_CHUNKS=4 ;;
    interleave-kv) export SGLANG_NPU_DCP_PACKED_INTERLEAVE_KV=1 ;;
    default-pg) export SGLANG_NPU_DCP_DISABLE_PG_PRIORITY=1 ;;
    metadata) export SGLANG_NPU_DSA_CACHE_OPERATOR_METADATA=1 ;;
    paired-kv-write) export SGLANG_NPU_DSA_PAIRED_KV_SCATTER=1 ;;
    reuse-int8-q) export SGLANG_NPU_DSA_REUSE_Q_LORA_INT8=1 ;;
    overlap-shared) export SGLANG_NPU_A3_MEGAMOE_OVERLAP_SHARED=1 ;;
    shared-swiglu) export SGLANG_NPU_A3_MEGAMOE_SHARED_SWIGLU_QUANT=1 ;;
    dense-norm) export SGLANG_NPU_A3_MEGAMOE_DENSE_NORM_QUANT=1 ;;
    *)
        printf 'Unknown arm %s\n' "$2" >&2
        exit 2
        ;;
esac

printf 'A3 MegaMoE arm %s, SGLang %s\n' "$2" "$(git -C "$root" rev-parse HEAD)" >&2
env | LC_ALL=C sort | sed -n -E '/^(SGLANG_NPU_(A3_MEGAMOE|DSA|DCP|ENABLE_DSA_TOKEN_SHARD)|HCCL_|DEEPEP_HCCL_BUFFSIZE)/p' >&2
exec python3 -m sglang.launch_server \
    --model-path "$3" --load-format auto --random-seed 4 \
    --device npu --attention-backend ascend --trust-remote-code \
    --quantization modelslim --dtype bfloat16 --model-impl sglang \
    --disable-shared-experts-fusion --moe-a2a-backend ascend_fuseep \
    --fuseep-mode 3 --deepep-mode auto --ep-size 16 --tp-size 16 --dcp-size 16 \
    --indexer-kv-cache-dtype int8 --page-size 128 --context-length 1048576 \
    --chunked-prefill-size 32768 --max-prefill-tokens 16384 \
    --max-running-requests 1 --prefill-max-requests 1 --max-total-tokens 63488 \
    --cuda-graph-backend-prefill disabled --cuda-graph-backend-decode disabled \
    --watchdog-timeout 7200 --mem-fraction-static 0.8 --port "$port" --enable-metrics
