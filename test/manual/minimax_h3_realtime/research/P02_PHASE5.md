# P02 prepared device commands

Not executed. Requires a separate Phase 5 assignment and operator-approved device allocation. Use the pinned P02 branch in an existing CANN/TorchNPU environment, existing verified checkpoint/LightVAE files, and the same P01 geometry and decoder identities. No downloads or shared-weight changes.

```bash
: "${H3_CHECKPOINT_MANIFEST:?verified merged FlashGen4 manifest}"
: "${H3_CHECKPOINT_RECEIPT:?matching checkpoint verification receipt}"
: "${ASCEND_RT_VISIBLE_DEVICES:?operator allocation of 16 A3 devices}"
: "${SGLANG_H3_LATENT_IDENTITY:?verified checkpoint and AV decoder identity JSON}"
: "${SGLANG_H3_LATENT_REPLAY:?existing P01 saved AV latent root with rank-N directories}"
: "${P02_EVIDENCE:?new absolute output directory}"
export H3_NUM_GPUS=16 H3_LASER16=1 H3_REPEATS=2 H3_QUALITY=exact
export SGLANG_H3_LATENT_IDENTITY SGLANG_H3_LATENT_REPLAY
export SGLANG_H3_VAE_AV_OVERLAP=0 SGLANG_H3_VAE_NPU_GRAPH=0
run=test/manual/minimax_h3_realtime/research/run_a3_windowing.sh
SGLANG_H3_VAE_EXECUTION_DIR="$P02_EVIDENCE/V0-execution" SGLANG_H3_VAE_RAW_DIR="$P02_EVIDENCE/V0-raw" bash "$run" --inside "$PWD" B0 "$P02_EVIDENCE/V0"
SGLANG_H3_VAE_NPU_GRAPH=1 SGLANG_H3_VAE_EXECUTION_DIR="$P02_EVIDENCE/V1-execution" SGLANG_H3_VAE_RAW_DIR="$P02_EVIDENCE/V1-raw" bash "$run" --inside "$PWD" B0 "$P02_EVIDENCE/V1-diagnostic"
SGLANG_H3_VAE_AV_OVERLAP=1 SGLANG_H3_VAE_EXECUTION_DIR="$P02_EVIDENCE/V2-execution" SGLANG_H3_VAE_RAW_DIR="$P02_EVIDENCE/V2-raw" bash "$run" --inside "$PWD" B0 "$P02_EVIDENCE/V2-overlap"
SGLANG_H3_VAE_GRAPH_BISECT_DIR="$P02_EVIDENCE/bisect" SGLANG_H3_VAE_GRAPH_BISECT_PATHS=post_quant_conv,decoder.x_embedder,decoder.transformer_blocks.0,decoder.norm_out,decoder.proj_out bash "$run" --inside "$PWD" B0 "$P02_EVIDENCE/bisect-run"
```

Select other existing transformer module paths for a deeper prefix/leaf bisection after inspecting the first receipt. This is real graph execution, never a CPU/fake-graph test. Probe A/B/A and other-stream/bucket outcomes must all be examined. Fatal errors end the request and leave the error receipt; do not continue a poisoned context.

Tile batching controls use quality lossless, with the same saved latents and graph disabled. These are numerical candidates relative to tile1, not an exact-quality promotion:

```bash
H3_QUALITY=lossless SGLANG_H3_VAE_TILE_BATCH=1 SGLANG_H3_VAE_EXECUTION_DIR="$P02_EVIDENCE/tile1-execution" SGLANG_H3_VAE_RAW_DIR="$P02_EVIDENCE/tile1-raw" bash "$run" --inside "$PWD" B0 "$P02_EVIDENCE/tile1"
H3_QUALITY=lossless SGLANG_H3_VAE_TILE_BATCH=2 SGLANG_H3_VAE_EXECUTION_DIR="$P02_EVIDENCE/tile2-execution" SGLANG_H3_VAE_RAW_DIR="$P02_EVIDENCE/tile2-raw" bash "$run" --inside "$PWD" B0 "$P02_EVIDENCE/tile2"
H3_QUALITY=lossless SGLANG_H3_VAE_TILE_BATCH=4 SGLANG_H3_VAE_EXECUTION_DIR="$P02_EVIDENCE/tile4-execution" SGLANG_H3_VAE_RAW_DIR="$P02_EVIDENCE/tile4-raw" bash "$run" --inside "$PWD" B0 "$P02_EVIDENCE/tile4"
python3 test/manual/minimax_h3_realtime/research/p02_validate_receipts.py "$P02_EVIDENCE/V1-execution" --require-graph
```

For raw equality, pass a matched eager/candidate per-request rank JSON pair to the same validator with `--raw-eager` and `--raw-candidate`. Compare every active rank and full raw video/PCM; no MP4-only acceptance. Check actual groups rather than flags. Retain slow samples and all failed/fallback receipts. Native VAE requires its own verified identity/manifest and its own latent export/replay pair; do not reuse a LightVAE-bound manifest. Image VAE runtime validation remains separate; the shared AV replay schema deliberately rejects image-only artifacts. V3 graph+overlap and temporal window batch2 are BLOCKED, with no execution command supplied. Every replay/bisect/raw-hash/graph-exactness run is diagnostic and excluded from normal latency aggregates.
