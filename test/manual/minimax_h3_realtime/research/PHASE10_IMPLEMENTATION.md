# Phase10 02: Independent W3/W4 seams and confidence fusion

All three worktrees start independently at `f60c9ed4397f3a86c25ac245a89c5b118c8e66ad` (`research/h3-night-a3-r5`, remote verified). See the Phase10 root `BASE_CONTEXT.json` for full source provenance and restored context. The archived Phase9 chat ended with the 17-case R5 manifest and separate WP2/WP4 selection; this work does not alter that campaign.

Contract for later matched device work: 16 A3, TP2/SP8/Ulysses8/Ring1, merged FlashGen4, four native scheduler updates, BF16, 1344x768, 362 frames at 24 FPS, full native audio, existing LightVAE12. Model/VAE weights, attention backend, prompt and seed must match the serving receipts. Exact current checkpoint identity and serving command were not supplied locally; restore them before device admission. No VAE code or settings were changed.

Commit and publication were explicitly authorized after the 95 CPU checks passed. Exact implementation pins and remote verification are recorded in Phase10 `READY.json`; a published delivery snapshot is carried on `research/h3-p10-prepost` under `test/manual/minimax_h3_realtime/research/phase10_delivery/`. The inherited launcher requires a clean deployed checkout. No hardware, model load, inference, profiling or quality acceptance was performed.

Run launch examples from the repository root inside the existing A3 container. Restore the original `H3_CHECKPOINT_MANIFEST`, `H3_CHECKPOINT_RECEIPT`, `H3_PROMPT`, `H3_SEED=1101`, `H3_ATTENTION_BACKEND` and unchanged runtime/VAE settings first. Preserve existing checkpoint verification and memory admission. Set `H3_SOURCE_SHA` to the implementation commit pinned in READY.json, not this base. Keep case outputs in separate artifact directories.

Implemented:

- Existing fixed W3/W4 and GLLL controls preserved; existing H15/H25/PRLL/PLLR/2444 definitions untouched.
- Independent bounded per-seam offsets selected from current global latent temporal energy on replica rank0 and broadcast before all ranks build the same plan. Search radius floor(latent_t/20), minimum 1; ties prefer zero, then smaller absolute displacement, then negative. Nonfinite energy falls back to zero.
- The existing native planner validates disjoint seams, nonempty cores and exact coverage. Offset bounds also bound core lengths around the balanced split. No extra DiT forward or scheduler update.
- Confidence fusion uses positive distance to each native video/audio window edge, with per-token normalization before the existing single global scheduler update. One-window coverage is identity. Profiling diagnostics expose normalized per-window weights and adjacent prediction disagreement.
- Experimental modes are limited to sequential WP1 fixed W3/W4 LLLL with four updates; existing warmup uses baseline geometry. All-rank seam offsets/ranges are logged each step.


Launch examples (not executed):

```bash
# W3 independent seams; use count=4 for W4. Select baseline or confidence-fusion independently.
H3_NUM_GPUS=16 H3_SP_SIZE=8 H3_RING_SIZE=1 H3_WINDOW_POLICY=LLLL H3_SEAM_POLICY=fixed \
SGLANG_H3_WINDOW_COUNT=3 SGLANG_H3_WINDOW_OVERLAP=0.15 \
SGLANG_H3_WINDOW_QUALITY=independent-seams \
bash test/manual/minimax_h3_realtime/research/run_a3_windowing.sh --inside "$PWD" W3 p10-W3-independent

# GLLL control: count=4, H3_WINDOW_POLICY=GLLL, SGLANG_H3_WINDOW_QUALITY=baseline.
```

Deferred / device gates:

- W4 frozen global anchors and sparse historical bridges are deferred: existing context rows are noisy current-state target rows, with current timesteps and optional audio context. They are not read-only clean-reference rows. The required checkpoint semantics for frozen prior-state conditioning are unverified. Chunk memory is not imported into windowing.
- Complete AV human review, hardware collective ordering/memory, performance and quality remain pending. No claim that independent seams or confidence fusion improves quality.

Focused validation results are recorded in Phase10 root `READY.json` and `validation/`. The case manifest contains planned counters; only runtime receipts establish actual counters. Quality status remains `quality_pending`.
