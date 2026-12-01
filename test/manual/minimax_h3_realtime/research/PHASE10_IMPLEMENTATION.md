# Phase10 01: Latent continuation memory

All three worktrees start independently at `f60c9ed4397f3a86c25ac245a89c5b118c8e66ad` (`research/h3-night-a3-r5`, remote verified). See the Phase10 root `BASE_CONTEXT.json` for full source provenance and restored context. The archived Phase9 chat ended with the 17-case R5 manifest and separate WP2/WP4 selection; this work does not alter that campaign.

Contract for later matched device work: 16 A3, TP2/SP8/Ulysses8/Ring1, merged FlashGen4, four native scheduler updates, BF16, 1344x768, 362 frames at 24 FPS, full native audio, existing LightVAE12. Model/VAE weights, attention backend, prompt and seed must match the serving receipts. Exact current checkpoint identity and serving command were not supplied locally; restore them before device admission. No VAE code or settings were changed.

Commit and publication were explicitly authorized after the 95 CPU checks passed. Exact implementation pins and remote verification are recorded in Phase10 `READY.json`; a published delivery snapshot is carried on `research/h3-p10-prepost` under `test/manual/minimax_h3_realtime/research/phase10_delivery/`. The inherited launcher requires a clean deployed checkout. No hardware, model load, inference, profiling or quality acceptance was performed.

Run launch examples from the repository root inside the existing A3 container. Restore the original `H3_CHECKPOINT_MANIFEST`, `H3_CHECKPOINT_RECEIPT`, `H3_PROMPT`, `H3_SEED=1101`, `H3_ATTENTION_BACKEND` and unchanged runtime/VAE settings first. Preserve existing checkpoint verification and memory admission. Set `H3_SOURCE_SHA` to the implementation commit pinned in READY.json, not this base. Keep case outputs in separate artifact directories.

Implemented:

- C2/C3/C4/C5 native planner, overlap22 and overlap39; no new geometry planner.
- A0 retains the local AV guide; A1 adds G0, A2 adds G0/G1, A3 adds at most one historical visual bridge from Ci-2.
- Explicit latent_anchor rows use source FP64 absolute positions without advancing the target clock. Guide remains last; anchors carry no audio and have false update masks.
- G0 is local latent index 1 of C0; G1 is max(2, floor((C0 latent_t - next-guide latent_t)/2)). Both exclude the overlap tail. Bridge is the midpoint of the newly committed portion of its source chunk. Duplicate/local-guide rows are excluded.
- At most three full latent frames of memory (3 * target frame_rows visual tokens). Request-local clean storage is read-only for historical committed indices. Receipts include source chunk/RGB/latent index, FP64 coordinate, shape/dtype, stable committed-row identity and actual update/forward counters on every rank.


Launch examples (not executed):

```bash
# C2/C3/C4/C5 A0, overlap22: choose window 192 / 141 / 107 / 90.
H3_NUM_GPUS=16 H3_SP_SIZE=8 H3_RING_SIZE=1 \
SGLANG_H3_LATENT_CONTINUATION=1 SGLANG_H3_CONTINUATION_WINDOW_FRAMES=141 \
SGLANG_H3_CONTINUATION_OVERLAP_FRAMES=22 SGLANG_H3_CONTINUATION_MEMORY=A0 \
bash test/manual/minimax_h3_realtime/research/run_a3_windowing.sh --inside "$PWD" B0 p10-C3-A0-o22

# C3 A1/A2/A3: replace A0 above with A1, A2 or A3 and use a distinct output prefix.
# overlap39: choose window 209 / 158 / 124 / 107 and overlap 39, keeping A0 initially.
```

Deferred / device gates:

- Device checkpoint execution and complete AV blind review are pending. Single-frame video latents have a source-level packed representation; CPU tests do not prove useful trained conditioning or quality.
- No audio bridge, dynamic selection, overlap56 or future references.

Focused validation results are recorded in Phase10 root `READY.json` and `validation/`. The case manifest contains planned counters; only runtime receipts establish actual counters. Quality status remains `quality_pending`.
