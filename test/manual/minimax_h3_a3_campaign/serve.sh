#!/usr/bin/env bash
set -euo pipefail

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SGLANG_CACHE_DIT_ENABLED=0
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
gpus=16
ulysses=8
backend=laser_attn
if [[ ! -f python/sglang/multimodal_gen/runtime/models/vaes/minimax_h3_lightvae.py ]]; then
  echo 'The selected checkout cannot load the required H3 LightVAE12 decoder.' >&2
  exit 2
fi
verified=$(python3 "${H3_CHECKPOINT_VERIFIER:?Path to Phase 10 checkpoint_contract.py}" launch \
  "${H3_CHECKPOINT_MANIFEST:?Verified manifest}" "${H3_CHECKPOINT_RECEIPT:?Verification receipt}") || exit 2
mapfile -t checkpoint <<< "$verified"
expected_identity=14881f983aae500c03d3e9ad2ecbf4c3823ee2fbde616905b446f4b55e92be03
[[ ${checkpoint[7]} == "$expected_identity" && ${checkpoint[2]} == flashgen4 \
  && ${checkpoint[3]} == 4 && ${checkpoint[4]} == 1000,700,400,150 \
  && -f ${checkpoint[1]} && ${checkpoint[0]} == "${MODEL_PATH:?Verified local release}" ]] || exit 2
python3 - "$MODEL_PATH" <<'PY' || exit 2
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
index = root / 'FL2VA/model_index.json'
if not index.is_file():
    index = root / 'model_index.json'
release = json.loads(index.read_text()).get('_minimax_h3', {})
if release.get('dmd_denoising_steps') != [1000, 700, 400, 150]:
    raise SystemExit('Selected release does not declare the required FlashGen4 rungs.')
PY
export SGLANG_H3_CAPTURE_CHECKPOINT_SHA256="$expected_identity"
extra=(--light-decoder-arch lightvae --light-decoder-path "${checkpoint[1]}" --default-vae-decoder light)
export SGLANG_H3_LASER_SP8_PAD_HEADS=1
case "${LANE:?Set the worktree lane}" in
  quality) export SGLANG_H3_CAPTURE_DIT_DIR="${CAPTURE_DIR:?Set a fresh capture directory}" ;;
  chunk)
    export SGLANG_H3_CONTINUATION_MEMORY="${MEMORY_VARIANT:-A0}"
    export SGLANG_H3_CONTINUATION_OVERLAP_FRAMES="${OVERLAP:-22}"
    extra+=(--minimax-h3-chunk-count "${COUNT:-3}") ;;
  window)
    export SGLANG_H3_WINDOW_POLICY="${POLICY:-LLLL}"
    export SGLANG_H3_SEAM_POLICY="${SEAM:-fixed}"
    export SGLANG_H3_WINDOW_QUALITY="${FUSION:-linear}"
    export SGLANG_H3_WINDOW_RECEIPTS="${WINDOW_RECEIPTS:-0}"
    extra+=(--minimax-h3-window-count "${COUNT:-3}") ;;
  sparse)
    gpus=8
    ulysses=4
    unset SGLANG_H3_LASER_SP8_PAD_HEADS
    backend=ascend_sparse_attn
    export SGLANG_H3_ASCEND_SPARSE_RECEIPTS="${SPARSE_RECEIPTS:-0}"
    default_sparse_config="{\"sparse_type\":\"rf_v3\",\"precision\":\"bf16\",\"block_size\":128,\"sparsity\":0.6,\"skip_first_steps\":1,\"skip_last_steps\":${SKIP_LAST:-0}}"
    extra+=(--attention-backend-config "${SPARSE_CONFIG:-$default_sparse_config}") ;;
  *) exit 2 ;;
esac
sglang serve --model-path "${MODEL_PATH:?Set the verified local release}" --model-variant fl2va \
  --num-gpus "$gpus" --tp-size 2 --ulysses-degree "$ulysses" --ring-degree 1 \
  --attention-backend "$backend" --minimax-h3-adaln-online false \
  --enable-torch-compile false --enable-breakable-cuda-graph false --port 30104 "${extra[@]}"
