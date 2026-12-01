# Phase10 implementation

All three worktrees start independently at `f60c9ed4397f3a86c25ac245a89c5b118c8e66ad` (`research/h3-night-a3-r5`, remote verified). See the Phase10 root `BASE_CONTEXT.json` for full source provenance and restored context. The archived Phase9 chat ended with the 17-case R5 manifest and separate WP2/WP4 selection; this work does not alter that campaign.

Contract for later matched device work: 16 A3, TP2/SP8/Ulysses8/Ring1, merged FlashGen4, four native scheduler updates, BF16, 1344x768, 362 frames at 24 FPS, full native audio, existing LightVAE12. Model/VAE weights, attention backend, prompt and seed must match the serving receipts. Exact current checkpoint identity and serving command were not supplied locally; restore them before device admission. No VAE code or settings were changed.

Commit and publication were explicitly authorized after the 95 CPU checks passed. Exact implementation pins and remote verification are recorded in Phase10 `READY.json`; a published delivery snapshot is carried on `research/h3-p10-prepost` under `test/manual/minimax_h3_realtime/research/phase10_delivery/`. The inherited launcher requires a clean deployed checkout. No hardware, model load, inference, profiling or quality acceptance was performed.

Run launch examples from the repository root inside the existing A3 container. Restore the original `H3_CHECKPOINT_MANIFEST`, `H3_CHECKPOINT_RECEIPT`, `H3_PROMPT`, `H3_SEED=1101`, `H3_ATTENTION_BACKEND` and unchanged runtime/VAE settings first. Preserve existing checkpoint verification and memory admission. Set `H3_SOURCE_SHA` to the implementation commit pinned in READY.json, not this base. Keep case outputs in separate artifact directories.

- 01: Latent continuation memory: [report](https://github.com/OrangeRedeng/sglang/blob/0adcdedf98009088ccc998f82f553dddba526e6f/test/manual/minimax_h3_realtime/research/PHASE10_IMPLEMENTATION.md), [case manifest](https://github.com/OrangeRedeng/sglang/blob/0adcdedf98009088ccc998f82f553dddba526e6f/test/manual/minimax_h3_realtime/research/phase10_cases.json).
- 02: Independent W3/W4 seams and confidence fusion: [report](https://github.com/OrangeRedeng/sglang/blob/e5fca52126a9fa0adaf8f4749d30134acd35bc6a/test/manual/minimax_h3_realtime/research/PHASE10_IMPLEMENTATION.md), [case manifest](https://github.com/OrangeRedeng/sglang/blob/e5fca52126a9fa0adaf8f4749d30134acd35bc6a/test/manual/minimax_h3_realtime/research/phase10_cases.json).
- 03: Request-local preparation reuse: [report](https://github.com/OrangeRedeng/sglang/blob/21d8b83c776d3bb8e2028b69e2e32233f6be050b/test/manual/minimax_h3_realtime/research/PHASE10_IMPLEMENTATION.md), [case manifest](https://github.com/OrangeRedeng/sglang/blob/21d8b83c776d3bb8e2028b69e2e32233f6be050b/test/manual/minimax_h3_realtime/research/phase10_cases.json).

Read `READY.json` for validation, changed files and unresolved gates. All branches are independent; no package was merged or cherry-picked into another.

Validation: chunking-quality: 22 CPU tests passed, window-quality: 57 CPU tests passed, prepost: 16 CPU tests passed. Scoped Ruff, AST, two embedded launcher Python blocks, shell/example syntax, JSON case uniqueness and whitespace checks passed in each worktree. These checks do not validate target-NPU behavior, quality, HCCL, memory or speed.

Remote implementation SHAs verified after push:

- `research/h3-p10-chunking-quality`: `0adcdedf98009088ccc998f82f553dddba526e6f`
- `research/h3-p10-window-quality`: `e5fca52126a9fa0adaf8f4749d30134acd35bc6a`
- `research/h3-p10-prepost`: `21d8b83c776d3bb8e2028b69e2e32233f6be050b`
