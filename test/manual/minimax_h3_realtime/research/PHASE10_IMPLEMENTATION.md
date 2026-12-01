# Phase10 03: Request-local preparation reuse

All three worktrees start independently at `f60c9ed4397f3a86c25ac245a89c5b118c8e66ad` (`research/h3-night-a3-r5`, remote verified). See the Phase10 root `BASE_CONTEXT.json` for full source provenance and restored context. The archived Phase9 chat ended with the 17-case R5 manifest and separate WP2/WP4 selection; this work does not alter that campaign.

Contract for later matched device work: 16 A3, TP2/SP8/Ulysses8/Ring1, merged FlashGen4, four native scheduler updates, BF16, 1344x768, 362 frames at 24 FPS, full native audio, existing LightVAE12. Model/VAE weights, attention backend, prompt and seed must match the serving receipts. Exact current checkpoint identity and serving command were not supplied locally; restore them before device admission. No VAE code or settings were changed.

Commit and publication were explicitly authorized after the 95 CPU checks passed. Exact implementation pins and remote verification are recorded in Phase10 `READY.json`; a published delivery snapshot is carried on `research/h3-p10-prepost` under `test/manual/minimax_h3_realtime/research/phase10_delivery/`. The inherited launcher requires a clean deployed checkout. No hardware, model load, inference, profiling or quality acceptance was performed.

Run launch examples from the repository root inside the existing A3 container. Restore the original `H3_CHECKPOINT_MANIFEST`, `H3_CHECKPOINT_RECEIPT`, `H3_PROMPT`, `H3_SEED=1101`, `H3_ATTENTION_BACKEND` and unchanged runtime/VAE settings first. Preserve existing checkpoint verification and memory admission. Set `H3_SOURCE_SHA` to the implementation commit pinned in READY.json, not this base. Keep case outputs in separate artifact directories.

Implemented:

- P0 is the uncached control. P1 reuses immutable spatial FP64 axes/grids in continuation and window packing. No complete temporal positions or RoPE tensor is cached. Native temporal origin application and distinct FP64 summation orders remain unchanged.
- P2 reuses CPU channel-major audio row-index templates during window preparation, including halo cropping; no complete mask/layout is shared. It applies to windowing only.
- Caches are explicit request-owned dictionaries with at most eight shapes and deterministic FIFO eviction, cleared in finally on success/cancellation/exception. There are no global tensor buffers. Spatial key includes canvas, patch dimensions and interpolation constant; index key includes channel/time shape and holds only CPU int64 arange values.
- Existing shared_conditioning already refines the prompt once per request; no extra prompt cache was added.


Preparation timeline from source: request_validation/time_request -> text_encoding/refined prompt -> latent_preparation/packed_sequence (FP64 coordinates, masks and initial noise) -> denoising (_resolve_full_loop_context; shared prompt refinement; continuation/window packing and RoPE) -> DiT updates -> unchanged final decode -> unchanged output packaging/mux. Existing step profiling does not establish the preparation/mux contribution to client E2E. Later authorized diagnostic work must measure these stage boundaries once, then match P0/P1/P2 with profiling disabled.

P1 hypothesis: the identical canvas axes/meshgrid are rebuilt for each local window/reference; reuse removes that repeated host construction. P2 hypothesis: channel-major full audio arange is rebuilt for each window and halo crop; reuse removes those repeated host allocations. The focused tests establish equality, not that either cost is material.

Launch examples (not executed):

```bash
# Isolated W3 P1; select P0 or P2 for its matched controls. W4 uses count=4.
H3_NUM_GPUS=16 H3_SP_SIZE=8 H3_RING_SIZE=1 H3_WINDOW_POLICY=LLLL H3_SEAM_POLICY=fixed \
SGLANG_H3_WINDOW_COUNT=3 SGLANG_H3_WINDOW_OVERLAP=0.15 SGLANG_H3_PREPOST_CASE=P1 \
bash test/manual/minimax_h3_realtime/research/run_a3_windowing.sh --inside "$PWD" W3 p10-W3-P1

# C3 P1: B0, continuation=1, window=141, overlap=22, SGLANG_H3_PREPOST_CASE=P1.
```

Deferred / device gates:

- P3 temporary tensor pool is deferred until allocation timing proves material; no in-place buffer reuse was added.
- P4 CPU overlap is deferred: safe asynchronous request ownership/collective sequencing was not established.
- P5 packaging changes are deferred: no stage-level mux timing was supplied, and output/VAE semantics must remain unchanged.
- No stage-level latency was measured. P1/P2 are opt-in source-confirmed repeated-work hypotheses; no E2E gain is claimed.

Focused validation results are recorded in Phase10 root `READY.json` and `validation/`. The case manifest contains planned counters; only runtime receipts establish actual counters. Quality status remains `quality_pending`.
