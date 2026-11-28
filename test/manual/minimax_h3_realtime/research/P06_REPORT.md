# P06 corrected continuation and windows

Status: PROTOTYPE / device acceptance pending. Independent R03 reference 3608b0d3442787dfa19efb34295572e952d6a754, remote verified. No runtime cherry-picks from P03/P04/P05. No CPU tests or hardware runs, per user instruction.

Implemented explicit native chunk-count planning for 1/2/3 and diagnostic6, choosing legal windows with the requested count and minimizing sampled work. Ambiguous simultaneous chunks/window_frames settings are rejected. Existing native 4–15 s bins and final suffix cropping are retained. Chunk count is not a scheduler step reduction.

The one-chunk control now preserves the already completed server MP4 instead of decoding/trimming and re-encoding it twice through trim and concatenate. Multi-chunk paths preserve existing trim intervals, overlap discard and ordered AV concatenation. Added preparation, submit/wait/download, trim, stitch, global committed intervals and first-playable receipts. Final complete MP4 timing remains primary, and its boundary is explicitly documented. Six-chunk requests are marked diagnostic. Original config/requests/responses and media remain available.

Research-mode step-major execution now checks exact scheduler update and logical model-forward counts on every rank, logging expected and observed values. For a four-step two-window policy this yields B0/W0R=4, LLLL=8, GLLL/LLGL=7, and GGLL/GLLG/GLGL=6. The actual policy/window count drives the assertion, not a minimum. Existing schedule/checkpoint guards, sigma sign, fusion ordering and denoise-match validation remain intact.

Audit: clients reuse existing verified persistent endpoint servers; model loading is not repeated per chunk by this driver. Existing server conditioning-cache machinery remains responsible for invariant text/reference reuse. We do not cache changing RGB boundary references or modify AdaLN plans. Continuation extracts the previous generated RGB frame; seeds remain base+chunk index. This is approximate RGB-conditioned continuation, not global-coordinate noise, latent-tail continuation or server-managed continuation. Sampled overlap is discarded using the original common AV time interval. No seam repair or exactness promotion is claimed.

Prepared usage: start a verified existing server via run_a3_windowing.sh with H3_SERVE_ONLY=1, the assigned 16-visible-A3 topology and recovered checkpoint manifest/receipt. Copy the documented CHUNKS.md config; replace window_frames with chunks=1/2/3 for matched configurations, retain prompt/seed/topology/schedule/quality/encoding and immutable deployment identity. Use a new output directory for each run:

```bash
python test/manual/minimax_h3_realtime/research/h3_chunks.py /operator/P06-nochunk.json --output /new/artifacts/P06-nochunk
python test/manual/minimax_h3_realtime/research/h3_chunks.py /operator/P06-two.json --output /new/artifacts/P06-two
python test/manual/minimax_h3_realtime/research/h3_chunks.py /operator/P06-three.json --output /new/artifacts/P06-three
```

Warm separately and retain at least three complete matched repeats. Use existing B0/W0R/W1/global-local launcher cases for the separate step-major lane. Chunk client responses still label executed_nfe unverified until correlated all-rank server receipts are collected; never substitute requested_steps_per_chunk or sum of chunk times. No historical client/server boundary speedup is calculated.

Remaining: server-managed continuation where supported, per-token exposure accounting, actual conditioning hit/transfer evidence, deterministic regression execution, multi-prompt seam/audio review and matched A3 E2E. Hardware/checkpoint/software inventory unavailable locally. Existing LLLL remains quality-unaccepted. This prototype is not an accepted latency candidate and does not block P10. A5 validation remains later.

## Corrective increment

Optional stitch_raw trims and concatenates raw server clips in one final encode. Server-managed continuation still needs a server request/session API carrying boundary RGB or latent state and immutable checkpoint identity. Static inspection only. No execution validation.
