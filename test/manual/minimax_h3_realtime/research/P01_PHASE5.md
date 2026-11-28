# P01 Phase 5 commands (prepared, not executed)

Only run after the operator assigns Phase 5, a container and device allocation. Inside that container, check out the exact branch SHA in P01_BRANCH_MANIFEST.json, install that checkout using the existing environment, and set these paths to the verified existing artifacts. No downloads, shared-weight changes or runtime LoRA.

```bash
: "${H3_CHECKPOINT_MANIFEST:?operator verified FlashGen4 manifest}"
: "${H3_CHECKPOINT_RECEIPT:?matching checkpoint verification receipt}"
: "${ASCEND_RT_VISIBLE_DEVICES:?operator allocated 16 A3 devices}"
: "${P01_EVIDENCE:?new absolute artifact directory}"
export H3_NUM_GPUS=16 H3_LASER16=1 H3_QUALITY=exact
export H3_REPEATS=3
run=test/manual/minimax_h3_realtime/research/run_a3_windowing.sh
bash "$run" --inside "$PWD" B0 "$P01_EVIDENCE/B0"
H3_REPEATS=2 bash "$run" --inside "$PWD" W1 "$P01_EVIDENCE/W1"
H3_REPEATS=2 bash "$run" --inside "$PWD" W0R "$P01_EVIDENCE/W0R"
```

R01 timing/latents checkout:

```bash
SGLANG_H3_TIMING_DIR="$P01_EVIDENCE/host-timing" SGLANG_H3_TIMING_MODE=host bash "$run" --inside "$PWD" B0 "$P01_EVIDENCE/host"
SGLANG_H3_TIMING_DIR="$P01_EVIDENCE/event-timing" SGLANG_H3_TIMING_MODE=events H3_REPEATS=2 bash "$run" --inside "$PWD" B0 "$P01_EVIDENCE/events-diagnostic"
SGLANG_H3_TIMING_DIR="$P01_EVIDENCE/sync-timing" SGLANG_H3_TIMING_MODE=sync H3_REPEATS=2 bash "$run" --inside "$PWD" B0 "$P01_EVIDENCE/sync-diagnostic"
: "${SGLANG_H3_LATENT_IDENTITY:?operator verified decoder and checkpoint identities JSON}"
export SGLANG_H3_LATENT_IDENTITY
SGLANG_H3_LATENT_EXPORT="$P01_EVIDENCE/B0-latents" bash "$run" --inside "$PWD" B0 "$P01_EVIDENCE/export-B0"
SGLANG_H3_LATENT_EXPORT="$P01_EVIDENCE/W1-latents" bash "$run" --inside "$PWD" W1 "$P01_EVIDENCE/export-W1"
SGLANG_H3_LATENT_REPLAY="$P01_EVIDENCE/B0-latents" bash "$run" --inside "$PWD" B0 "$P01_EVIDENCE/replay-B0"
SGLANG_H3_LATENT_REPLAY="$P01_EVIDENCE/W1-latents" bash "$run" --inside "$PWD" B0 "$P01_EVIDENCE/replay-W1-through-B0"
```

Use unique roots per capture, same seed/geometry/decoder/precision/placement, then compare raw decode tensors and PCM as well as media. Export/replay/forced sync/profiling are diagnostic, never normal performance samples. The launch still initializes the DiT; the direct `replay_decode` API is the isolated-decoder integration seam, not a claim of an already benchmarked decoder-only process.

R04 runtime checkout:

```bash
H3_PROFILE=1 bash "$run" --inside "$PWD" B0 "$P01_EVIDENCE/trace"
H3_PROFILE=1 H3_DISPATCH_SYNC=1 bash "$run" --inside "$PWD" B0 "$P01_EVIDENCE/barrier-diagnostic"
H3_WINDOW_WORKSPACE=1 bash "$run" --inside "$PWD" W1 "$P01_EVIDENCE/fusion-workspace"
SGLANG_H3_SCHEDULER_WORKSPACE=1 bash "$run" --inside "$PWD" W1 "$P01_EVIDENCE/scheduler-workspace"
H3_DIT_RESIDENCY=resident bash "$run" --inside "$PWD" B0 "$P01_EVIDENCE/resident"
H3_DIT_RESIDENCY=component-offload bash "$run" --inside "$PWD" B0 "$P01_EVIDENCE/component-offload"
H3_DIT_RESIDENCY=layerwise-offload H3_PREFETCH=1 bash "$run" --inside "$PWD" B0 "$P01_EVIDENCE/prefetch1"
H3_DIT_RESIDENCY=layerwise-offload H3_PREFETCH=2 bash "$run" --inside "$PWD" B0 "$P01_EVIDENCE/prefetch2"
H3_DIT_RESIDENCY=layerwise-offload H3_PREFETCH=4 bash "$run" --inside "$PWD" B0 "$P01_EVIDENCE/prefetch4"
: "${RAW_ASCEND_EXPORT:?operator recovered genuine profiler JSON or CSV partition}"
python3 test/manual/minimax_h3_realtime/research/inspect_ascend_export.py "$RAW_ASCEND_EXPORT"
```

Before converter implementation, inspect actual exported field names, clock mapping, rank/stream/task and producer IDs. Then normalize to dispatch_trace.py's documented format and retain all correlation provenance. Existing analyzer handles request-wide queues across step boundaries and device interval unions. No TaskQueue setting, allocator option, distributed-offload emulation or new kernel is enabled by these commands. Distributed layerwise and double-buffered transfer controls remain BLOCKED pending a compatible implementation/capability audit. `expandable_segments` appears in the vLLM recipe but installed TorchNPU support here is not verified.
