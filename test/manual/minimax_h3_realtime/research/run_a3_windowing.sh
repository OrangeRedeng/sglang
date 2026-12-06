#!/usr/bin/env bash
set -euo pipefail

for key in ${!H3_LORA@} ${!SGLANG_LORA@}; do
    echo "Runtime LoRA is prohibited in MiniMax-H3 research ($key)." >&2
    exit 2
done

if [[ ${1:-} != --inside ]]; then
    root=$(cd "$(dirname "$0")/../../../.." && pwd)
    container=${H3_CONTAINER:-sglang-a3-diffusion}
    checkout=${H3_CONTAINER_REPO:-$root}
    script=test/manual/minimax_h3_realtime/research/run_a3_windowing.sh
    command -v docker >/dev/null || { echo "Run this on the A3 Docker host." >&2; exit 1; }
    env_args=()
    for key in SGLANG_H3_INTERLEAVE_WINDOWS SGLANG_H3_PREPOST_CASE SGLANG_H3_CONTINUATION_RECEIPTS SGLANG_H3_WINDOW_QUALITY H3_CHECKPOINT_MANIFEST H3_CHECKPOINT_RECEIPT H3_EXPECTED_CHECKPOINT_SHA H3_MODEL H3_LIGHTVAE H3_STEPS H3_FLOW_SHIFT H3_PORT H3_MASTER_PORT H3_B3_DEVICES \
        H3_MERGED_FLASHGEN H3_LASER16 H3_WINDOW_POLICY SGLANG_PROFILE_RECORD_SHAPES \
        H3_NATIVE_REFERENCE H3_NATIVE_VAE H3_QUALITY H3_ATTENTION_BACKEND H3_ATTENTION_CONFIG \
        H3_FFN_ACTIVE_FRACTION SGLANG_H3_NPU_ADALN_MEMO SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS SGLANG_H3_LASER_HEAD_ALIGN \
        H3_SP_SIZE H3_RING_SIZE SGLANG_H3_LASER_SP8_PAD_HEADS \
        H3_ADALN_ONLINE H3_SEAM_POLICY H3_R5 SGLANG_PERF_LOG_DIR SGLANG_H3_R5 SGLANG_H3_GLOBAL_ANCHORS SGLANG_H3_PACKED_AV_EXCHANGE SGLANG_H3_WINDOW_SCHEDULER SGLANG_H3_WINDOW_FUSION \
        SGLANG_H3_WINDOW_COUNTS SGLANG_H3_OVERLAP_SCHEDULE SGLANG_H3_VIDEO_HALO SGLANG_H3_AUDIO_HALO SGLANG_H3_VIDEO_BLEND SGLANG_H3_AUDIO_BLEND \
        H3_SOURCE_SHA H3_SOURCE_ROOT H3_LAUNCHER SGLANG_H3_WINDOW_WORKSPACE \
        SGLANG_H3_VAE_TILE_SHAPE SGLANG_H3_VAE_TILE_MIN_FREE_BYTES SGLANG_H3_NPU_FRAME_TRANSFER \
        SGLANG_H3_LASER_DIRECT_POSTPROCESS SGLANG_H3_NPU_FUSED_MODULATION \
        SGLANG_DIFFUSION_SYNC_STAGE_PROFILING SGLANG_DIFFUSION_DISABLE_STAGE_NAN_CHECK SGLANG_H3_ATTN_DISPATCH_LOG SGLANG_H3_ADALN_MEMO_STATS SGLANG_H3_SELECTIVE_FFN_LOG \
        H3_QUANT_CASE H3_QUANT_REFERENCE H3_QUANT_ALLOWLIST H3_QUANT_CAPTURE H3_QUANT_REPLAY \
        SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT \
        SGLANG_H3_LATENT_CONTINUATION SGLANG_H3_CONTINUATION_WINDOW_FRAMES SGLANG_H3_CONTINUATION_OVERLAP_FRAMES \
        H3_SERVE_ONLY H3_BIND_HOST H3_LASER_CROP_BEFORE_CAST H3_WINDOW_PARITY H3_GLOBAL_STEPS H3_PROMPT H3_SEED H3_REPEATS H3_PROFILE H3_PIN_CPU_MEMORY H3_NUM_GPUS H3_STARTUP_TIMEOUT H3_REQUEST_TIMEOUT \
        SGLANG_H3_DENOISE_RUNGS SGLANG_H3_WINDOW_OVERLAP SGLANG_H3_WINDOW_COUNT ASCEND_RT_VISIBLE_DEVICES; do
        [[ ! -v "$key" ]] || env_args+=("$key=${!key}")
    done
    env_args+=("SGLANG_H3_NPU_SWIGLU_QUANT=${SGLANG_H3_NPU_SWIGLU_QUANT:-0}")
    # docker exec inherits container defaults even when the host omits a control.
    exec docker exec "$container" bash -c '
        set -euo pipefail
        for key in ${!H3_@} ${!SGLANG_H3_@} ${!SGLANG_CACHE_DIT_@} ${!SGLANG_LORA@}; do
            unset "$key"
        done
        unset SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS SGLANG_DIFFUSION_SYNC_STAGE_PROFILING
        unset SGLANG_DIFFUSION_TORCH_PROFILER_DIR
        unset SGLANG_DIFFUSION_DISABLE_STAGE_NAN_CHECK
        unset SGLANG_PROFILE_RECORD_SHAPES ASCEND_RT_VISIBLE_DEVICES
        unset SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT
        exec env "$@"
    ' phase7-env "${env_args[@]}" bash "$checkout/$script" --inside "$checkout" "$@"
fi
shift
cd "$1"
shift
actual_source=$(git rev-parse HEAD)
git diff --quiet HEAD || { echo "Research cases require a clean tracked source checkout." >&2; exit 2; }
if [[ -n $(git ls-files --others --exclude-standard) ]]; then
    echo "Research cases require a source checkout without untracked files." >&2; exit 2
fi
if [[ -v H3_SOURCE_SHA && "$H3_SOURCE_SHA" != "$actual_source" ]]; then
    echo "Execution checkout SHA differs from H3_SOURCE_SHA." >&2; exit 2
fi

case_id=${1:-B0}
if (( $# > 2 )) || [[ "$case_id" == -* || "${2:-}" == -* ]]; then
    echo "Supply only a research case and optional artifact prefix." >&2
    exit 2
fi
research=test/manual/minimax_h3_realtime/research
: "${H3_CHECKPOINT_MANIFEST:?Set the checkpoint manifest path}"
: "${H3_CHECKPOINT_RECEIPT:?Set the checkpoint verification receipt path}"
launch=$(python3 "$research/checkpoint_contract.py" launch "$H3_CHECKPOINT_MANIFEST" "$H3_CHECKPOINT_RECEIPT")
mapfile -t contract <<< "$launch"
model=${contract[0]} decoder=${contract[1]} family=${contract[2]} steps=${contract[3]}
rungs=${contract[4]} video_shift=${contract[5]} audio_shift=${contract[6]} identity=${contract[7]}
export SGLANG_H3_RESEARCH_FAMILY="$family"
export SGLANG_H3_RESEARCH_STEPS="$steps" SGLANG_H3_RESEARCH_VIDEO_SHIFT="$video_shift"
export SGLANG_H3_RESEARCH_AUDIO_SHIFT="$audio_shift"
if [[ -n "$rungs" ]]; then
    export SGLANG_H3_DENOISE_RUNGS="$rungs"
else
    unset SGLANG_H3_DENOISE_RUNGS
fi
devices=${H3_NUM_GPUS:-8}
sp=4
ring=1
attention=laser_attn
case "$devices" in
    8) ;;
    16) sp=8; ring=2; attention=fa ;;
    1|2|4)
        # Single-node Laser topologies: SP covers the whole allocation.
        sp=$devices
        ;;
    *) echo "H3_NUM_GPUS must be 1, 2, 4, 8 or 16." >&2; exit 2 ;;
esac
duration=15
default_prompt="Currious raccoon"
unset SGLANG_H3_WINDOW_MODE SGLANG_H3_WINDOW_GLOBAL_STEPS SGLANG_H3_WINDOW_POLICY
case "$case_id" in
    B0) ;;
    B1) duration=7.5 ;;
    B2) duration=5 ;;
    HIST-OFF|HIST-ON)
        duration=5
        default_prompt="At night, while their owner sleeps in a bedroom, three cats march in loudly playing tiny brass instruments, then abruptly file out."
        ;;
    B3)
        duration=7.5; devices=4; sp=2; ring=1; attention=laser_attn
        ;;
    L16)
        devices=16; sp=8; ring=1; attention=laser_attn
        export SGLANG_H3_LASER_SP8_PAD_HEADS=1
        ;;
    W0) export SGLANG_H3_WINDOW_MODE=single ;;
    W0R) export SGLANG_H3_WINDOW_MODE=repack ;;
    W1) export SGLANG_H3_WINDOW_MODE=local ;;
    W2) export SGLANG_H3_WINDOW_MODE=global-local SGLANG_H3_WINDOW_GLOBAL_STEPS=1 ;;
    W3) export SGLANG_H3_WINDOW_MODE=global-local SGLANG_H3_WINDOW_GLOBAL_STEPS=2 ;;
    W4)
        export SGLANG_H3_WINDOW_MODE=global-local SGLANG_H3_WINDOW_OVERLAP=0.15
        export SGLANG_H3_WINDOW_GLOBAL_STEPS=${H3_GLOBAL_STEPS:-1}
        ;;
    *) echo "Expected B0–B3, L16, W0–W4, W0R, HIST-OFF or HIST-ON" >&2; exit 2 ;;
esac
# Explicit SP (and ring) overrides make every Laser matrix row reachable,
# e.g. TP1/SP8 = 8 devices + H3_SP_SIZE=8, TP4/SP4 = 16 + H3_SP_SIZE=4,
# TP8/SP2 = 16 + H3_SP_SIZE=2, TP8/SP1 = 8 + H3_SP_SIZE=1.
if [[ -v H3_SP_SIZE ]]; then
    if [[ "$H3_SP_SIZE" =~ ^[0-9]+$ ]] && (( H3_SP_SIZE >= 1 )) \
        && (( devices % H3_SP_SIZE == 0 )); then
        sp=$H3_SP_SIZE
        ring=1
    else
        echo "H3_SP_SIZE=$H3_SP_SIZE must divide H3_NUM_GPUS=$devices." >&2
        exit 2
    fi
fi
if [[ -v H3_RING_SIZE ]]; then
    if [[ "$H3_RING_SIZE" =~ ^[0-9]+$ ]] && (( H3_RING_SIZE >= 1 )) \
        && (( sp % H3_RING_SIZE == 0 )); then
        ring=$H3_RING_SIZE
    else
        echo "H3_RING_SIZE=$H3_RING_SIZE must divide SP=$sp." >&2
        exit 2
    fi
fi
# H3_LASER16 reshapes the 16-device topology to TP2/Ulysses8 before any
# validation or TP/Ulysses derivation; explicit padding is opted in.
if [[ ${H3_LASER16:-0} == 1 && "$devices" == 16 ]]; then
    ring=1; attention=laser_attn
    export SGLANG_H3_LASER_SP8_PAD_HEADS=1
fi
# Ulysses size is SP divided by ring; both must divide their extent exactly.
if (( devices % sp != 0 || sp % ring != 0 )); then
    echo "Invalid topology: devices=$devices SP=$sp ring=$ring " \
         "(need devices%SP==0 and SP%ring==0)." >&2
    exit 2
fi
ulysses=$((sp / ring))
# TP is computed last: every override and case-specific change above may
# still reshape devices and SP.
wp=${SGLANG_H3_WINDOW_PARALLEL:-1}
if [[ ! "$wp" =~ ^(1|2|4)$ ]] || (( devices % (sp * wp) != 0 )); then
    echo "Invalid WP dimension; require TP x SP x WP = devices." >&2; exit 2
fi
if [[ "$wp" != 1 && ( ( "$devices" != 8 && "$devices" != 16 ) || "$ring" != 1 || ! "$case_id" =~ ^W[2-4]$ || "$family" != flashgen4 ) ]]; then
    echo "WP2/4 requires eight or sixteen A3 NPUs and FlashGen4 windows." >&2; exit 2
fi
tp=$((devices / (sp * wp)))
if (( tp < 1 )); then
    echo "Topology yields an invalid TP size: devices=$devices SP=$sp." >&2
    exit 2
fi
# Explicitly configured padding survives: only default it when unset.
if [[ ! -v SGLANG_H3_LASER_SP8_PAD_HEADS ]]; then
    export SGLANG_H3_LASER_SP8_PAD_HEADS=0
fi
visible=${ASCEND_RT_VISIBLE_DEVICES:-$(seq -s, 0 "$((devices - 1))")}
if [[ "$case_id" == B3 ]]; then visible=${H3_B3_DEVICES:-0,1,2,3}; fi
if [[ ! "$visible" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    echo "Visible devices must be a complete comma-separated list of integer IDs." >&2; exit 2
fi
IFS=, read -r -a visible_devices <<< "$visible"
if (( ${#visible_devices[@]} != devices )); then
    echo "The complete visible-device list must match H3_NUM_GPUS." >&2; exit 2
fi
declare -A seen_devices=()
for device in "${visible_devices[@]}"; do
    if [[ ! "$device" =~ ^(0|[1-9][0-9]*)$ || -v seen_devices[$device] ]]; then
        echo "Visible devices must be distinct nonnegative integer IDs." >&2; exit 2
    fi
    seen_devices[$device]=1
done
if [[ -v H3_ATTENTION_BACKEND ]]; then
    if [[ ${H3_R5:-0} == 1 ]]; then
        [[ "$devices" == 16 && "$family" == flashgen4 && "$H3_ATTENTION_BACKEND" =~ ^(laser_attn|fa)$ ]] || { echo "Invalid R5 backend/workload" >&2; exit 2; }
    elif [[ "$case_id" != B0 || "$devices" != 8 ||
        ( "$H3_ATTENTION_BACKEND" != fa && "$H3_ATTENTION_BACKEND" != ascend_sparse_attn ) ]]; then
        echo "The H08 attention override requires eight-device B0 and fa or ascend_sparse_attn." >&2
        exit 2
    fi
    attention=$H3_ATTENTION_BACKEND
fi
if [[ -v H3_ATTENTION_CONFIG && ! -v H3_ATTENTION_BACKEND ]]; then
    echo "H3_ATTENTION_CONFIG requires H3_ATTENTION_BACKEND." >&2
    exit 2
fi
if [[ "$attention" == ascend_sparse_attn && ! -v H3_ATTENTION_CONFIG ]]; then
    echo "Supply the sparse policy explicitly, including the dense step counts." >&2
    exit 2
fi
output="${2:-/home/swx1199799/h3-a3}-$case_id-$(TZ=Europe/Moscow date +%H%M%S-%Y%m%d)"
source_root=$(git rev-parse --show-toplevel)
output=${H3_OUTPUT_EXACT:-$output}
output=$(realpath -m "$output")
if [[ "$output" == "$source_root" || "$output" == "$source_root/"* ]]; then
    echo "Research artifacts must be outside the source checkout." >&2; exit 2
fi

port=${H3_PORT:-30088}
if [[ "$family" == native50 ]]; then
    if [[ ! "$case_id" =~ ^(B0|HIST-OFF|HIST-ON)$ || "$attention" == ascend_sparse_attn || -n "$decoder" ]]; then
        echo "Native50 requires dense B0 or HIST and the native VAE." >&2
        exit 2
    fi
elif [[ "$case_id" == HIST-* ]]; then
    echo "Historical cases require the clean Native50 checkpoint." >&2
    exit 2
fi
if [[ "$case_id" == HIST-* && ( "$devices" != 8 || "$attention" != laser_attn ) ]]; then
    echo "Historical controls require eight devices and Laser." >&2
    exit 2
fi
if [[ -v H3_LASER_CROP_BEFORE_CAST ]]; then
    if [[ "$family" != flashgen4 || "$case_id" != B0 || "$attention" != laser_attn ||
        ! "$H3_LASER_CROP_BEFORE_CAST" =~ ^[01]$ ]]; then
        echo "Crop/cast ablation requires FlashGen4 B0 with Laser and a 0/1 order." >&2
        exit 2
    fi
fi
if [[ ${H3_WINDOW_PARITY:-0} == 1 && ( "$family" != flashgen4 || ! "$case_id" =~ ^(B0|W0R)$ ) ]]; then
    echo "Tensor parity requires FlashGen4 B0 or W0R." >&2
    exit 2
fi
export SGLANG_H3_LASER_CROP_BEFORE_CAST="${H3_LASER_CROP_BEFORE_CAST:-1}"
export SGLANG_H3_WINDOW_PARITY="${H3_WINDOW_PARITY:-0}"
case ${H3_QUALITY:-lossless} in
    exact|lossless) ;;
    *) echo "H3_QUALITY must be exact or lossless." >&2; exit 2 ;;
esac
for key in SGLANG_H3_LASER_DIRECT_POSTPROCESS SGLANG_H3_NPU_FUSED_MODULATION; do
    if [[ ${!key:-0} != 0 && ${!key:-0} != 1 ]]; then
        echo "$key must be 0 or 1." >&2; exit 2
    fi
done
if [[ ${SGLANG_H3_LASER_DIRECT_POSTPROCESS:-0} == 1 && "$SGLANG_H3_LASER_CROP_BEFORE_CAST" != 1 ]]; then
    echo "Direct Laser postprocessing requires crop-before-cast." >&2; exit 2
fi
if [[ ${SGLANG_H3_NPU_FUSED_MODULATION:-0} == 1 && ( "$case_id" == HIST-ON || -v H3_FFN_ACTIVE_FRACTION ) ]]; then
    echo "Fused modulation requires Cache-DiT off and the dense FFN path." >&2; exit 2
fi
if [[ -v H3_WINDOW_POLICY ]]; then
    if [[ ${SGLANG_H3_WINDOW_MODE:-} != global-local || ! "$H3_WINDOW_POLICY" =~ ^[GLPR]+$ ||
        ${#H3_WINDOW_POLICY} != "$steps" || "$H3_WINDOW_POLICY" != *L* ]]; then
        echo "H3_WINDOW_POLICY requires W2–W4 and one G/L per step with at least one L." >&2
        exit 2
    fi
    export SGLANG_H3_WINDOW_POLICY="$H3_WINDOW_POLICY"
fi
if [[ -v H3_SEAM_POLICY && ${SGLANG_H3_WINDOW_MODE:-} != global-local ]]; then
    echo "H3_SEAM_POLICY requires W2–W4." >&2; exit 2
fi
export SGLANG_H3_SEAM_POLICY="${H3_SEAM_POLICY:-fixed}"
export SGLANG_H3_WINDOW_COUNT="${SGLANG_H3_WINDOW_COUNT:-2}"
case "$SGLANG_H3_WINDOW_COUNT" in
    2) ;;
    3|4|5|6|8)
        if [[ ${SGLANG_H3_WINDOW_MODE:-} != global-local ||
              ! "$SGLANG_H3_SEAM_POLICY" =~ ^(fixed|shifted|cosine|half-overlap|half-window)$ ]]; then
            echo "Multiple windows require a supported global-local seam policy." >&2; exit 2
        fi
        ;;
    *) echo "SGLANG_H3_WINDOW_COUNT must be 2, 3, 4, 5, 6 or 8." >&2; exit 2 ;;
esac
case ${SGLANG_H3_WINDOW_WORKSPACE:-0} in
    0) ;;
    1)
        if [[ ${SGLANG_H3_WINDOW_MODE:-} != local && ${SGLANG_H3_WINDOW_MODE:-} != global-local ]]; then
            echo "Window workspace requires local W1–W4 execution." >&2; exit 2
        fi
        ;;
    *) echo "SGLANG_H3_WINDOW_WORKSPACE must be 0 or 1." >&2; exit 2 ;;
esac
case ${H3_ADALN_ONLINE:-false} in
    true) export SGLANG_H3_NPU_ADALN_MEMO=0 ;;
    false) ;;
    *) echo "H3_ADALN_ONLINE must be true or false." >&2; exit 2 ;;
esac
if [[ ${H3_ADALN_ONLINE:-false} == true && -v H3_QUANT_CASE &&
      ! "$H3_QUANT_CASE" =~ ^(Q0|Q2|Q3)$ ]]; then
    echo "Online AdaLN supports only Q0 or protected middle-block W8A8 Q2/Q3." >&2
    exit 2
fi
export SGLANG_H3_NPU_SWIGLU_QUANT="${SGLANG_H3_NPU_SWIGLU_QUANT:-0}"
if [[ ! ${SGLANG_H3_LATENT_CONTINUATION:-0} =~ ^[01]$ ||
      ( ${SGLANG_H3_LATENT_CONTINUATION:-0} == 1 &&
        ( "$case_id" != B0 || "$family" != flashgen4 || "$steps" != 4 ||
          ( -v H3_QUANT_CASE && "$H3_QUANT_CASE" != Q0 ) ) ) ]]; then
    echo "Latent continuation requires FlashGen4 B0 with native BF16 or Q0." >&2; exit 2
fi
if [[ ! "$SGLANG_H3_NPU_SWIGLU_QUANT" =~ ^[01]$ ||
      ( "$SGLANG_H3_NPU_SWIGLU_QUANT" == 1 && ! "${H3_QUANT_CASE:-}" =~ ^Q[23]$ ) ]]; then
    echo "Dense SwiGLU INT8 fusion requires protected W8A8 Q2/Q3." >&2; exit 2
fi
if [[ -v H3_FFN_ACTIVE_FRACTION && -v SGLANG_H3_WINDOW_MODE ]]; then
    echo "Run selective FFN on the native baseline." >&2
    exit 2
fi

export ASCEND_RT_VISIBLE_DEVICES="$visible" PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export SGLANG_DIFFUSION_DISABLE_STAGE_NAN_CHECK="${SGLANG_DIFFUSION_DISABLE_STAGE_NAN_CHECK:-1}"
if [[ ! "$SGLANG_DIFFUSION_DISABLE_STAGE_NAN_CHECK" =~ ^[01]$ ]]; then
    echo "SGLANG_DIFFUSION_DISABLE_STAGE_NAN_CHECK must be 0 or 1." >&2; exit 2
fi
export SGLANG_CACHE_DIT_ENABLED=false
export SGLANG_CACHE_DIT_TAYLORSEER=false HCCL_BUFFSIZE=256 SGLANG_H3_LOG_DENOISE=1
if [[ "$case_id" == HIST-ON ]]; then
    export SGLANG_CACHE_DIT_ENABLED=true SGLANG_CACHE_DIT_TAYLORSEER=true
    export SGLANG_CACHE_DIT_FN=2 SGLANG_CACHE_DIT_BN=1 SGLANG_CACHE_DIT_WARMUP=4
    export SGLANG_CACHE_DIT_RDT=0.4 SGLANG_CACHE_DIT_MC=4 SGLANG_CACHE_DIT_TS_ORDER=2
    export SGLANG_H3_COUNT_BLOCKS=1
else
    export SGLANG_H3_COUNT_BLOCKS=0
    if [[ "$case_id" == HIST-OFF ]]; then export SGLANG_H3_COUNT_BLOCKS=1; fi
fi
command -v ffprobe >/dev/null
master_port=$(python3 - "${H3_MASTER_PORT:-0}" "$port" <<'PY'
from contextlib import ExitStack
import socket
import sys

requested, http_port = map(int, sys.argv[1:])
broker_port = http_port + 1
if not 1 <= http_port < 65535 or not 0 <= requested <= 65535:
    sys.exit("HTTP, broker and rendezvous ports must be in range.")
if requested in (http_port, broker_port):
    sys.exit("The rendezvous, broker and HTTP ports must differ.")
with ExitStack() as stack:
    for role, port in (("HTTP", http_port), ("broker", broker_port), ("rendezvous", requested)):
        listener = stack.enter_context(socket.socket())
        try:
            listener.bind(("0.0.0.0", port))
        except OSError as error:
            sys.exit(f"Cannot bind {role} port {port}: {error}")
    print(listener.getsockname()[1])
PY
)
mkdir -p "$(dirname "$output")"
mkdir "$output"
output=$(realpath "$output")
if [[ ${H3_PROFILE:-0} == 1 ]]; then
    export SGLANG_DIFFUSION_TORCH_PROFILER_DIR="$output/profiles"
fi
if command -v npu-smi >/dev/null; then npu-smi info > "$output/npu-smi.txt"; fi
served_model="h3-research-$identity"
args=(sglang serve --model-path "$model" --served-model-name "$served_model"
    --host "${H3_BIND_HOST:-127.0.0.1}" --model-type diffusion --model-variant fl2va
    --dit-cpu-offload false --num-gpus "$devices" --tp-size "$tp" --sp-degree "$sp"
    --ulysses-degree "$((sp / ring))" --ring-degree "$ring" --port "$port" --master-port "$master_port"
    --component-residency text_encoder=layerwise-offload
    --pin-cpu-memory "${H3_PIN_CPU_MEMORY:-true}"
    --attention-backend "$attention" --warmup-steps "$steps" --warmup-mode server
    --minimax-h3-adaln-online "${H3_ADALN_ONLINE:-false}"
    --enable-breakable-cuda-graph false --enable-torch-compile false --component-attention-backends video-vae=fa
    --output-path "$output/server-media")
if [[ "$wp" != 1 ]]; then
    if [[ ${H3_NIGHT_MEMORY_PROBE:-0} != 1 ]]; then : "${H3_WP_MEMORY_RECEIPT:?Supply measured residency and scratch budgets}"; fi
    if [[ ${H3_NIGHT_MEMORY_PROBE:-0} != 1 ]]; then
        python3 "$research/night_a3_memory.py" "$H3_WP_MEMORY_RECEIPT" "$actual_source" "$identity" "$visible" "$tp" "$sp" "$wp" --check-live
    fi
    args+=(--cfg-parallel-size "$wp" --use-fsdp-inference false --dit-layerwise-offload false --warmup-num-frames 107 --dist-timeout 120)
fi
if [[ ${H3_R5:-0} == 1 && "$wp" == 1 ]]; then args+=(--warmup-num-frames 107); fi
if [[ ${H3_NIGHT_A3:-0} == 1 ]]; then
    case ${H3_TILE_BATCH:-2} in 2|4|8) ;; *) echo "Unsupported tile batch" >&2; exit 2 ;; esac
    args+=(--dit-layerwise-offload false --use-fsdp-inference false --dist-timeout 120)
fi
if [[ "$family" == native50 ]]; then
    args+=(--vae-config.decoder-tile-batch 1)
fi
if [[ -n "$decoder" ]]; then
    args+=(--minimax-h3-lightvae-decoder-path "$decoder" --vae-config.decoder-tile-batch "${H3_TILE_BATCH:-2}")
fi
if [[ -v H3_ATTENTION_CONFIG ]]; then
    args+=(--attention-backend-config "$H3_ATTENTION_CONFIG")
fi
if [[ -v H3_FFN_ACTIVE_FRACTION ]]; then
    args+=(--minimax-h3-ffn-active-fraction "$H3_FFN_ACTIVE_FRACTION")
fi
export H3_LAUNCH_PLACEMENT="$visible:TP$tp:SP$sp:Ulysses$ulysses:Ring$ring:$attention:pin=${H3_PIN_CPU_MEMORY:-true}:pad=${SGLANG_H3_LASER_SP8_PAD_HEADS:-0}"
if [[ "$wp" != 1 ]]; then export H3_LAUNCH_PLACEMENT="$H3_LAUNCH_PLACEMENT:WP$wp"; fi
unset SGLANG_H3_QUANT_AUDIT SGLANG_H3_QUANT_CAPTURE SGLANG_H3_QUANT_REPLAY
if [[ -v H3_QUANT_CASE ]]; then
    if [[ ( "$case_id" != B0 &&
            ( ! "$case_id" =~ ^W[1-4]$ || ! "$H3_QUANT_CASE" =~ ^(Q0|Q2|Q3)$ ) ) ||
        "$family" == native50 || "$attention" == ascend_sparse_attn ||
        -v H3_ATTENTION_CONFIG || -v H3_FFN_ACTIVE_FRACTION || -v H3_LASER_CROP_BEFORE_CAST ||
        ${H3_WINDOW_PARITY:-0} == 1 ]]; then
        echo "Quantization requires merged dense eager B0, or W1–W4 with protected Q0/Q2/Q3." >&2
        exit 2
    fi
    if [[ "$H3_QUANT_CASE" =~ ^Q5(_FFN|_ALLOWLIST)?$ && ( "$devices" != 8 || "$attention" != fa ) ]]; then
        echo "MXFP8 requires eight Ascend 950 devices with dense FA." >&2
        exit 2
    fi
    git diff --quiet HEAD || { echo "R02 cases require a clean tracked source checkout." >&2; exit 2; }
    source_sha=$(git rev-parse HEAD)
    resolved=$(python3 "$research/quantization_cases.py" "$H3_QUANT_CASE" "$identity" \
        "$H3_LAUNCH_PLACEMENT" "$source_sha" "$output/quantization-selection.json")
    mapfile -t quantization <<< "$resolved"
    if [[ "$SGLANG_H3_NPU_SWIGLU_QUANT" == 1 ]]; then
        python3 - "$output/quantization-selection.json" <<'PYSWIGLU'
import json
import sys
selection = json.load(open(sys.argv[1]))
if not any(path.endswith(".mlp.fc2") for path in selection["selected"] or []):
    raise SystemExit("Dense SwiGLU fusion requires an actually selected FC2 projection")
PYSWIGLU
    fi
    export SGLANG_H3_QUANT_AUDIT="$output" SGLANG_H3_QUANT_CHECKPOINT="$identity"
    export SGLANG_H3_QUANT_METHOD="${quantization[0]}" SGLANG_H3_QUANT_PLACEMENT="$H3_LAUNCH_PLACEMENT"
    export SGLANG_H3_QUANT_SOURCE="$source_sha"
    if [[ -v H3_QUANT_CAPTURE ]]; then
        if [[ "$H3_QUANT_CASE" != Q0 || ${H3_PROFILE:-0} != 1 || -v H3_QUANT_REPLAY ]]; then
            echo "Layer inputs can be captured only during a profiled BF16 Q0." >&2
            exit 2
        fi
        export SGLANG_H3_QUANT_CAPTURE="$H3_QUANT_CAPTURE"
    fi
    if [[ -v H3_QUANT_REPLAY ]]; then
        if [[ "$H3_QUANT_CASE" == Q0 || ${H3_PROFILE:-0} != 1 ]]; then
            echo "Layer replay requires a separate profiled quantized trial." >&2
            exit 2
        fi
        export SGLANG_H3_QUANT_REPLAY="$H3_QUANT_REPLAY"
    fi
    if [[ "${quantization[0]}" != bf16 ]]; then
        args+=(--component-quantizations.transformer "${quantization[0]}"
            --component-quantization-ignored-layers.transformer "${quantization[@]:1}")
    fi
fi
printf '%q ' "${args[@]}" > "$output/launch.txt"
printf '\nvisible_devices=%s\nrungs=%s\nquality=%s\n' \
    "$visible" "${SGLANG_H3_DENOISE_RUNGS:-native}" "${H3_QUALITY:-lossless}" >> "$output/launch.txt"
printf 'laser_sp8_pad_heads=%s\n' "${SGLANG_H3_LASER_SP8_PAD_HEADS:-0}" >> "$output/launch.txt"
printf 'npu_adaln_memo=%s\n' "${SGLANG_H3_NPU_ADALN_MEMO:-default}" >> "$output/launch.txt"
printf 'adaln_online=%s\nseam_policy=%s\n' "${H3_ADALN_ONLINE:-false}" "$SGLANG_H3_SEAM_POLICY" >> "$output/launch.txt"
printf 'window_quality_case=%s\n' "${SGLANG_H3_WINDOW_QUALITY:-baseline}" >> "$output/launch.txt"
printf 'window_count=%s\n' "$SGLANG_H3_WINDOW_COUNT" >> "$output/launch.txt"
printf 'window_mode=%s\nwindow_policy=%s\nwindow_global_steps=%s\nwindow_overlap=%s\nfamily=%s\n' \
    "${SGLANG_H3_WINDOW_MODE:-native}" "${SGLANG_H3_WINDOW_POLICY:-}" \
    "${SGLANG_H3_WINDOW_GLOBAL_STEPS:-0}" "${SGLANG_H3_WINDOW_OVERLAP:-0.08}" "$family" >> "$output/launch.txt"
printf 'checkpoint_manifest_sha256=%s\nvideo_shift=%s\naudio_shift=%s\nlaser_crop_before_cast=%s\nwindow_parity=%s\ncache_dit=%s\n' \
    "$identity" "$video_shift" "$audio_shift" "$SGLANG_H3_LASER_CROP_BEFORE_CAST" \
    "$SGLANG_H3_WINDOW_PARITY" "$SGLANG_CACHE_DIT_ENABLED" >> "$output/launch.txt"
cp "$H3_CHECKPOINT_MANIFEST" "$output/checkpoint.json"
printf '%s\n' "$actual_source" > "$output/source.txt"
git diff --binary HEAD > "$output/source.diff"
git rev-parse --show-toplevel > "$output/source_root.txt"
realpath "${BASH_SOURCE[0]}" > "$output/launcher.txt"
echo "Artifacts: $output"
echo "Starting $case_id with $attention, TP$tp, SP$sp (Ulysses $ulysses, Ring $ring)"
echo "Devices $visible (HTTP $port, rendezvous $master_port)"
if [[ ${H3_SERVE_ONLY:-0} == 1 ]]; then
    exec "${args[@]}"
fi
if [[ ${H3_NIGHT_A3:-0} == 1 ]]; then : > "$output/server-starting"; fi
setsid env PYTHONUNBUFFERED=1 "${args[@]}" > "$output/server.log" 2>&1 &
server=$!
tail --pid="$server" -s 0.2 -n +1 -f "$output/server.log" &
log_follower=$!
cleanup() {
    kill -TERM -- "-$server" 2>/dev/null || true
    for _ in {1..20}; do
        kill -0 -- "-$server" 2>/dev/null || break
        if [[ ${H3_NIGHT_A3:-0} == 1 && $(ps -o stat= -p "$server") == Z* ]]; then break; fi
        sleep 1
    done
    kill -KILL -- "-$server" 2>/dev/null || true
    wait "$server" 2>/dev/null || true
    kill -TERM "$log_follower" 2>/dev/null || true
    wait "$log_follower" 2>/dev/null || true
    for _ in {1..5}; do
        kill -0 -- "-$server" 2>/dev/null || return 0
        sleep 1
    done
    echo "Owned server group did not exit; halt the queue." >&2
    exit 97
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
if [[ ${H3_NIGHT_A3:-0} == 1 ]]; then
    python3 - "$server" "$output/owned-server.json" <<'PYOWNER'
import json
from pathlib import Path
import sys
pid=int(sys.argv[1])
stat=Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()
Path(sys.argv[2]).write_text(json.dumps(dict(pid=pid,start_ticks=stat[19])))
PYOWNER
fi
deadline=$((SECONDS + ${H3_STARTUP_TIMEOUT:-1800}))
until curl -fsS --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; do
    kill -0 "$server" 2>/dev/null && (( SECONDS < deadline )) || {
        echo "Server exited or startup timed out. See $output/server.log" >&2
        exit 1
    }
    sleep 2
done

export H3_PROMPT="${H3_PROMPT:-$default_prompt}"
export H3_LAUNCH_PLACEMENT="$visible:TP$tp:SP$sp:Ulysses$ulysses:Ring$ring:$attention:pin=${H3_PIN_CPU_MEMORY:-true}:pad=${SGLANG_H3_LASER_SP8_PAD_HEADS:-0}"
if [[ "$wp" != 1 ]]; then export H3_LAUNCH_PLACEMENT="$H3_LAUNCH_PLACEMENT:WP$wp"; fi
echo "Server ready. Running $case_id requests."
python3 -u - "$output" "$port" "$duration" "$steps" "$case_id" "$served_model" "$video_shift" "$audio_shift" "$tp" "$sp" "$ring" "$attention" <<'PY'
import json
import math
import os
from pathlib import Path
import sys
from threading import Event
import time

sys.path.insert(0, "test/manual/minimax_h3_realtime/research")
from checkpoint_contract import assert_endpoint, digest, validate_request
from h3_chunks import Client
from runner import probe_media

out, port, duration, steps, case, served_model, video_shift, audio_shift, tp, sp, ring, attention = sys.argv[1:]
tp, sp, ring = int(tp), int(sp), int(ring)
out = Path(out)
duration = float(duration)
frames = round(duration * 24)
frames += (5 - frames) % 17
payload = dict(model=served_model, prompt=os.environ["H3_PROMPT"],
               task="t2va", conditions=[], target=dict(short_edge=768, aspect_ratio="16:9",
               duration_seconds=duration), num_outputs_per_prompt=1, num_inference_steps=int(steps),
               flow_shift=float(video_shift), audio_flow_shift=float(audio_shift),
               seed=int(os.getenv("H3_SEED", "1101")),
               quality=os.getenv("H3_QUALITY", "lossless"))
if case.startswith("HIST-"):
    # An explicit quality tier overrides the legacy generic Cache-DiT policy.
    payload.pop("quality")
client = Client(f"http://127.0.0.1:{port}", int(os.getenv("H3_REQUEST_TIMEOUT", "1800")))
validate_request(payload, os.environ["SGLANG_H3_RESEARCH_FAMILY"], served_model)
assert_endpoint(client, served_model)
(out / "request.json").write_text(json.dumps(payload, indent=2))
git_state = dict(
    sha=(out / "source.txt").read_text().strip(),
    diff=(out / "source.diff").read_text(),
)
align_raw = os.getenv("SGLANG_H3_LASER_HEAD_ALIGN", "")
align_value = int(align_raw.split(":")[0]) if align_raw.split(":")[0].isdigit() else 1
align_point = align_raw.split(":")[1] if ":" in align_raw else "packed"
pad_configured = os.getenv("SGLANG_H3_LASER_SP8_PAD_HEADS") == "1"
# Same constraints as the runtime gate in minimax_h3.py: padding executes
# only for the Laser backend on a 56-global-head topology with the joint
# divisibility rule over Ulysses (= SP/ring) and the alignment binding point.
laser_eligible = (
    attention == "laser_attn"
    and ring == 1
    and tp in (1, 2, 4, 8)
    and 56 % tp == 0
)
local_heads = 56 // tp if laser_eligible else None
ulysses = sp // ring
moduli = []
if laser_eligible and pad_configured:
    if ulysses > 1:
        moduli.append(ulysses)
    if align_value > 1:
        if align_point in ("packed", "both"):
            moduli.append(align_value)
        if align_point in ("redistributed", "both"):
            moduli.append(ulysses * align_value)
joint = 1
for modulus in moduli:
    joint = joint * modulus // math.gcd(joint, modulus)
configured_padding = 0
if laser_eligible and pad_configured and joint > 1 and local_heads % joint:
    configured_padding = (-local_heads) % joint
laser_topology = dict(
    tp_size=tp, sp_size=sp, ring_size=ring, ulysses_size=ulysses,
    local_heads=local_heads,
    backend=attention,
    pad_configured=pad_configured,
    head_align=align_value, head_align_point=align_point,
    # Expected from the runtime gate's constraints; until actual runtime
    # execution counters confirm it, this is an expectation, not evidence.
    expected_padding=configured_padding if laser_eligible else 0,
    configured_padding=configured_padding,
)
comparison = dict(
    window_quality_case=os.getenv("SGLANG_H3_WINDOW_QUALITY", "baseline"),
    window_parallel_groups=int(os.getenv("SGLANG_H3_WINDOW_PARALLEL", "1")),
    latent_continuation=dict(
        enabled=os.getenv("SGLANG_H3_LATENT_CONTINUATION", "0") == "1",
        window_frames=int(os.getenv("SGLANG_H3_CONTINUATION_WINDOW_FRAMES", "141")),
        overlap_frames=int(os.getenv("SGLANG_H3_CONTINUATION_OVERLAP_FRAMES", "22")),
    ),
    laser_topology=laser_topology,
    checkpoint_manifest_sha256=served_model.removeprefix("h3-research-"),
    precision="bf16", diagnostic=os.getenv("H3_NIGHT_MEMORY_PROBE") == "1" or any(os.getenv(key) == "1" for key in (
        "SGLANG_H3_WINDOW_PARITY", "SGLANG_H3_COUNT_BLOCKS", "SGLANG_DIFFUSION_SYNC_STAGE_PROFILING",
        "SGLANG_H3_ATTN_DISPATCH_LOG", "SGLANG_H3_ADALN_MEMO_STATS", "SGLANG_H3_SELECTIVE_FFN_LOG",
    )) or os.environ["SGLANG_DIFFUSION_DISABLE_STAGE_NAN_CHECK"] == "0"
       or bool(os.getenv("SGLANG_H3_QUANT_CAPTURE") or os.getenv("SGLANG_H3_QUANT_REPLAY")),
    stage_nan_checks_disabled=os.environ["SGLANG_DIFFUSION_DISABLE_STAGE_NAN_CHECK"] == "1",
    request=payload, source_sha=git_state["sha"], source_diff_sha256=digest(git_state["diff"]),
    placement=os.environ["H3_LAUNCH_PLACEMENT"],
    source_root=(out / "source_root.txt").read_text().strip(),
    launcher=(out / "launcher.txt").read_text().strip(),
    tracked_dirty=bool(git_state["diff"]),
    visible_devices=[int(device) for device in os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")],
    window_workspace=os.getenv("SGLANG_H3_WINDOW_WORKSPACE", "0"),
    r5=os.getenv("SGLANG_H3_R5") == "1",
    window_count=int(os.environ["SGLANG_H3_WINDOW_COUNT"]),
    window_policy=os.getenv("SGLANG_H3_WINDOW_POLICY", "LLLL"),
    window_overlap=float(os.getenv("SGLANG_H3_WINDOW_OVERLAP", "0.08")),
    window_overlap_units="full_latent_time" if os.environ["SGLANG_H3_WINDOW_COUNT"] == "2" else "nominal_window_time",
    vae_tile_shape=os.getenv("SGLANG_H3_VAE_TILE_SHAPE"),
    vae_tile_quality_pending=os.getenv("SGLANG_H3_VAE_TILE_SHAPE") not in (None, "256x256"),
    vae_tile_min_free_bytes=os.getenv("SGLANG_H3_VAE_TILE_MIN_FREE_BYTES"),
    npu_frame_transfer=os.getenv("SGLANG_H3_NPU_FRAME_TRANSFER", "0"),
    swiglu_quant_requested=os.environ["SGLANG_H3_NPU_SWIGLU_QUANT"] == "1",
    laser_direct_postprocess=os.getenv("SGLANG_H3_LASER_DIRECT_POSTPROCESS", "0"),
    npu_fused_modulation=os.getenv("SGLANG_H3_NPU_FUSED_MODULATION", "0"),
    npu_fused_modulation_quality_class="numerical" if os.getenv("SGLANG_H3_NPU_FUSED_MODULATION") == "1" and os.getenv("H3_QUALITY", "lossless") != "exact" else "reference",
    adaln_memo=os.getenv("SGLANG_H3_NPU_ADALN_MEMO", "default"),
    adaln_online=os.getenv("H3_ADALN_ONLINE", "false"),
    seam_policy=os.environ["SGLANG_H3_SEAM_POLICY"],
    attention_config=os.getenv("H3_ATTENTION_CONFIG"),
    crop_before_cast=os.environ["SGLANG_H3_LASER_CROP_BEFORE_CAST"],
    cache_dit=os.environ["SGLANG_CACHE_DIT_ENABLED"],
    profile=os.getenv("H3_PROFILE", "0"),
    quantization=(
        json.loads((out / "quantization-selection.json").read_text())
        if (out / "quantization-selection.json").exists()
        else None
    ),
    ffn_active_fraction=os.getenv("H3_FFN_ACTIVE_FRACTION", "1"),
)
if os.getenv("SGLANG_H3_NIGHT_CONTRACT"):
    comparison["precision"] = json.loads(os.environ["SGLANG_H3_NIGHT_CONTRACT"])["precision"]
(out / "comparison.json").write_text(json.dumps(comparison, indent=2))
profiling = os.getenv("H3_PROFILE") == "1"
repeats = 1 if profiling else int(os.getenv("H3_REPEATS", "3"))
if repeats < 1:
    raise ValueError("H3_REPEATS must be positive")
for index in range(repeats + 1):
    label = "warmup" if index == 0 else f"sample {index}/{repeats}"
    print(f"{case} {label}: submitting request", flush=True)
    media_file = out / f"sample-{index}.mp4"
    start = time.perf_counter()
    request = dict(payload)
    if profiling and index:
        request["perf_dump_path"] = str(out / f"sample-{index}.perf.json")
        request.update(profile=True, profile_all_stages=True, num_profiled_timesteps=int(steps))
    response = client.generate(request, media_file, Event())
    elapsed = time.perf_counter() - start
    http_timings = client.last_timing
    media = probe_media(media_file, require_stream_durations=True)
    if (media["width"], media["height"], media["fps"], media["frames"]) != (1344, 768, 24, frames):
        raise ValueError(f"Unexpected output geometry: {media}")
    if abs(media["duration_s"] - frames / 24) > 1 / 24 or abs(media["audio_duration_s"] - frames / 24) > 0.1:
        raise ValueError(f"Unexpected stream durations: {media}")
    if profiling and index:
        perf = json.loads((out / f"sample-{index}.perf.json").read_text())
        if perf["request_id"] != response["id"] or not perf["steps"]:
            raise ValueError("Missing request-scoped server stage timings")
    record = dict(case=case, source_sha=comparison["source_sha"], source_diff_sha256=comparison["source_diff_sha256"], visible_devices=comparison["visible_devices"], warmup=index == 0, diagnostic=comparison["diagnostic"], profiled=profiling and index > 0, e2e_s=elapsed, media=media, response=response, http_timings=http_timings)
    with (out / "samples.jsonl").open("a") as stream:
        print(json.dumps(record), file=stream)
    print(f"{case} {label}: {elapsed:.2f}s, {frames} frames", flush=True)
PY
if command -v npu-smi >/dev/null; then npu-smi info > "$output/npu-smi-after.txt"; fi
python3 - "$output" "$steps" "$video_shift" "$audio_shift" <<'PYLOG'
import ast
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys

out, steps = Path(sys.argv[1]), int(sys.argv[2])
samples = [json.loads(line) for line in (out / "samples.jsonl").read_text().splitlines()]
mode = os.getenv("SGLANG_H3_WINDOW_MODE", "native")
global_steps = int(os.getenv("SGLANG_H3_WINDOW_GLOBAL_STEPS", "0"))
policy = "-"
if mode in ("local", "repack"):
    policy = "L" * steps
elif mode == "global-local":
    policy = os.getenv("SGLANG_H3_WINDOW_POLICY", "G" * global_steps + "L" * (steps - global_steps))
window_count = int(os.environ["SGLANG_H3_WINDOW_COUNT"])
evaluations = sum({"G":1,"L":window_count,"P":2,"R":3}[kind] for kind in policy) if mode in ("local", "global-local") else steps
wp = int(os.getenv("SGLANG_H3_WINDOW_PARALLEL", "1"))
r5_plans = None
if os.getenv("SGLANG_H3_R5") == "1":
    receipt = next(out.glob("geometry-*-rank-0.json"))
    r5_plans = json.loads(receipt.read_text())["geometry"]["plans"]
    evaluations = sum(len(plan["owners"]) for plan in r5_plans.values())
updates_expected = steps
continuation_chunks = 0
if os.getenv("SGLANG_H3_LATENT_CONTINUATION", "0") == "1":
    window = int(os.getenv("SGLANG_H3_CONTINUATION_WINDOW_FRAMES", "141"))
    overlap = int(os.getenv("SGLANG_H3_CONTINUATION_OVERLAP_FRAMES", "22"))
    frames = samples[0]["media"]["frames"]
    continuation_chunks = 1 + max(0, math.ceil((frames - window) / (window - overlap)))
    mode = "latent-continuation"
    updates_expected = evaluations = steps * continuation_chunks
explicit_rungs = os.getenv("SGLANG_H3_DENOISE_RUNGS")
if explicit_rungs is None:
    grid = [1 - step / steps for step in range(steps + 1)]
else:
    grid = [int(rung) / 1000 for rung in explicit_rungs.split(",")] + [0]
pattern = re.compile(
    r"mode=(\S+) scheduler_updates=(\d+) dit_evaluations=(\d+) "
    r"request=(\S+) phase=request policy=(\S+).* sigma_video=(\[.*?\]) sigma_audio=(\[.*?\])"
)
expected_ids = {sample["response"]["id"] for sample in samples if not sample["warmup"]}
records = {}
rank_counts = {request: {} for request in expected_ids}
continuation_receipts = {request: {} for request in expected_ids}
continuation_pattern = re.compile(r"H3 latent continuation request=(\S+) rank=(\d+) receipt=(\{.*\})")
execution_pattern = re.compile(
    r"H3 denoise execution request=(\S+) rank=(\d+) scheduler_updates=(\d+) dit_evaluations=(\d+)"
)
for line in (out / "server.log").read_text().splitlines():
    continuation = continuation_pattern.search(line) if continuation_chunks else None
    if continuation and continuation[1] in expected_ids:
        request, rank, data = continuation.groups()
        receipt = ast.literal_eval(data)
        chunks = continuation_receipts[request].setdefault(rank, {})
        chunk = str(receipt["chunk"])
        if chunk in chunks or (receipt["scheduler_updates"], receipt["dit_evaluations"]) != (steps, steps):
            raise RuntimeError(f"Invalid/duplicate continuation receipt: {line}")
        chunks[chunk] = receipt
    execution = execution_pattern.search(line)
    if execution and execution[1] in rank_counts:
        request, rank, updates, nfe = execution.groups()
        rank, updates, nfe = int(rank), int(updates), int(nfe)
        owner = rank // (len(os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")) // wp)
        expected_nfe = sum(len(range(owner, {"G":1,"L":window_count,"P":2,"R":3}[kind], wp)) for kind in policy) if wp > 1 else evaluations
        if r5_plans is not None:
            topology = next(json.loads(p.read_text()) for p in out.glob(f"topology-*-rank-{rank}.json") if json.loads(p.read_text())["request_id"] == request)
            expected_nfe = sum(plan["owners"].count(topology["owner"]) for plan in r5_plans.values())
        if str(rank) in rank_counts[request] or (updates, nfe) != (updates_expected, expected_nfe):
            raise RuntimeError(f"Invalid/duplicate per-rank execution counters: {line}")
        rank_counts[request][str(rank)] = dict(scheduler_updates=updates, dit_evaluations=nfe)
    match = pattern.search(line)
    if not match or match[4] not in expected_ids:
        continue
    if match[4] in records or match.group(1, 2, 3, 5) != (
        mode, str(updates_expected), str(evaluations), policy
    ):
        raise RuntimeError(f"Unexpected denoising execution: {line}")
    for field, shift in ((6, float(sys.argv[3])), (7, float(sys.argv[4]))):
        actual = ast.literal_eval(match.group(field))
        expected = [shift * sigma / (1 + (shift - 1) * sigma) for sigma in grid]
        if len(actual) != len(expected) or not all(
            math.isclose(a, b, abs_tol=1e-6) for a, b in zip(actual, expected)
        ):
            raise RuntimeError(f"Unexpected sigma schedule: {line}")
    records[match[4]] = line
if os.getenv("SGLANG_H3_COUNT_BLOCKS") == "1":
    counters = {}
    count_pattern = re.compile(
        r"H3 block executions request=(\S+) cfg_forwards=(\d+) cache_mounted=(True|False) blocks_per_forward=(\[.*?\])"
    )
    for line in (out / "server.log").read_text().splitlines():
        match = count_pattern.search(line)
        if not match or match[1] not in expected_ids:
            continue
        counts = ast.literal_eval(match[4])
        expected_mount = os.environ["SGLANG_CACHE_DIT_ENABLED"] == "true"
        if match[1] in counters or int(match[2]) != evaluations or len(counts) != evaluations or min(counts) <= 0 or (match[3] == "True") != expected_mount:
            raise RuntimeError(f"Missing or invalid physical execution counts: {line}")
        if not expected_mount and len(set(counts)) != 1:
            raise RuntimeError(f"Unexpected block skipping in the cache-off control: {line}")
        counters[match[1]] = dict(blocks_per_forward=counts, cfg_forwards=int(match[2]),
                                  cache_mounted=expected_mount)
    if counters.keys() != expected_ids:
        raise RuntimeError("Missing measured-request physical execution counts")
    (out / "block_counts.json").write_text(json.dumps(counters, indent=2))
if missing := expected_ids - records.keys():
    raise RuntimeError(f"Missing denoising records for request IDs: {sorted(missing)}")
visible_devices = [int(device) for device in os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")]
for request, counts in rank_counts.items():
    if set(counts) != {str(rank) for rank in range(len(visible_devices))}:
        raise RuntimeError(f"Incomplete per-rank execution counters for {request}")
    if continuation_chunks:
        receipts = continuation_receipts[request]
        if receipts.keys() != counts.keys() or any(
            set(chunks) != {str(i) for i in range(continuation_chunks)}
            for chunks in receipts.values()
        ):
            raise RuntimeError(f"Incomplete per-rank continuation receipts for {request}")
if continuation_chunks:
    (out / "continuation.json").write_text(json.dumps(continuation_receipts, indent=2))
(out / "execution_counts.json").write_text(json.dumps(dict(visible_devices=visible_devices, requests=rank_counts), indent=2))
(out / "denoise.txt").write_text("\n".join(records.values()) + "\n")
(out / "denoise_matches.json").write_text(json.dumps(records, indent=2))
times = [sample["e2e_s"] for sample in samples if not sample["warmup"] and not sample["profiled"] and not sample["diagnostic"]]
if times:
    summary = dict(
        case=samples[0]["case"],
        median_e2e_s=statistics.median(times),
        mean_e2e_s=statistics.mean(times),
        max_e2e_s=max(times),
        n=len(times),
        samples_s=times,
        p90_e2e_s=sorted(times)[math.ceil(0.9 * len(times)) - 1],
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))
PYLOG
if [[ "$wp" != 1 ]]; then
    python3 "$research/night_a3_wp_receipts.py" "$output" > "$output/window_parallel.json"
fi
