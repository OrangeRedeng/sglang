# Phase 8 latent continuation: device-agent configuration

Branch `research/h3-p8-latent-continuation`, independent base `f67ecf766b`.
Implementation only: no tests, inference, warmup, profiling or device validation.

Reference: [vLLM-Omni #7838](https://github.com/vllm-project/vllm-omni/pull/7838),
pinned at `57176cb794c8fd51b57a74251f42c33bbf25110d`:
[continuation.py](https://github.com/vllm-project/vllm-omni/blob/57176cb794c8fd51b57a74251f42c33bbf25110d/vllm_omni/diffusion/models/minimax_h3/continuation.py),
[packed_sequence.py](https://github.com/vllm-project/vllm-omni/blob/57176cb794c8fd51b57a74251f42c33bbf25110d/vllm_omni/diffusion/models/minimax_h3/packed_sequence.py).
Apache-2.0 attribution is retained in the new module. Upstream credits
[ComfyUI-Minimax-H3-Continuation](https://github.com/ttulttul/ComfyUI-Minimax-H3-Continuation).
Upstream executes Ref2VA; this branch adapts its guide/mask contract to native
T2VA with the existing FL2VA checkpoint. That adaptation is not device-validated
or a claim of checkpoint quality equivalence to upstream.

Enable `SGLANG_H3_LATENT_CONTINUATION=1`. Defaults:
`SGLANG_H3_CONTINUATION_WINDOW_FRAMES=141`,
`SGLANG_H3_CONTINUATION_OVERLAP_FRAMES=22`.
Both must satisfy 17n+5; window 107..345, overlap >=5 and smaller than window.
The original path is retained with enable=0. Server-internal warmup stays native.

For a 15-second request, native alignment resolves 362 RGB frames at 24 FPS:

| Chunk | Target frames | Target video T | Target audio interval (40 Hz) | Guide video/audio T | Cumulative clean video/audio T |
|---|---|---:|---|---|---|
| 0 | [0,141) | 42 | [0,235) | 0 / 0 | 42 / 235 |
| 1 | [119,260) | 42 | [198,433) | 7 / 37 | 77 / 433 |
| 2 | [238,362) | 37 | [397,603) | 7 / 36 | 107 / 603 |

Each target receives four native updates. Previous clean tails are separate
condition rows with update masks false; every target row, including generated
overlap, still denoises. Guide and target temporal origins coincide at text_len
+ start*40/24, retaining fractional offsets before the usual FP32 RoPE cast.
Text/spatial positions do not move. Clean guides use timestep 1.0 for both
modalities and are not noise-augmented. This explicitly selects clean guide
conditioning rather than the generic default visual condition timestep .999.
Only the new suffix is copied into request-owned FP32 normalized DiT rows;
no guide is overwritten and no target prefix is frozen. Native prepared noise
is sliced per window, preserving request seed 1101 without per-chunk reseeding.

There is one final unpack to native video/audio VAE layouts and one execution
of the existing final AV decode/mux stage. No RGB/PCM round trip, intermediate
MP4, streaming API or RGB-client change is involved. The complete latent
accumulator and native initial noise remain resident; peak memory is unmeasured.

Use the Phase 7 `run_native_case` helper from `PHASE7_DEVICE_HANDOFF.md`, pointed
at this branch's clean checkout and full source SHA. Retain its source/checkpoint
gates, verified receipt, pinned FlashGen4 + LightVAE12 manifest, offline merged
weights, TP2/SP8/Ulysses8/Ring1 padded Laser and 1344x768 output. Set the ledger
prompt explicitly. These are device-agent handover commands, not executed here:

```bash
# Set PHASE7_REPO and H3_CONTAINER_REPO to this branch's host/container checkouts.
# Load the established helper definitions with that PHASE7_REPO.
export H3_SOURCE_SHA=$(git -C "$PHASE7_REPO" rev-parse HEAD)
export H3_NUM_GPUS=16 H3_SP_SIZE=8 H3_RING_SIZE=1 H3_LASER16=1
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
run_native_case p8-native-q0 H3_QUANT_CASE=Q0 H3_PROMPT="${H3_PROMPT:?Exact ledger prompt}" \
 SGLANG_H3_LATENT_CONTINUATION=0
run_native_case p8-latent3-q0 H3_QUANT_CASE=Q0 H3_PROMPT="$H3_PROMPT" \
 SGLANG_H3_LATENT_CONTINUATION=1 SGLANG_H3_CONTINUATION_WINDOW_FRAMES=141 \
 SGLANG_H3_CONTINUATION_OVERLAP_FRAMES=22
```

Use manifest SHA256
`14881f983aae500c03d3e9ad2ecbf4c3823ee2fbde616905b446f4b55e92be03`,
four trained rungs 1000/700/400/150, video/audio shifts 12/3, seed 1101, and no
runtime LoRA. The existing native helper supplies lossless/eager/cache-off
settings; native BF16 precision islands stay FP32. The new lane rejects
non-T2VA/conditioned requests, quantized linears, sparse/hybrid attention,
stochastic sampling, HyperFlow/PDD, compilation, rollout, spectrum, selective
FFN, step-windowing and quant capture/replay. Q0 inventory remains available.

Inspect per-rank `H3 latent continuation ... receipt` in `server.log`:
guide sizes, target/guide video RoPE bounds, cumulative AV coverage and four
updates/four forwards per chunk. `continuation.json` collects all measured
request/rank/chunk receipts. Existing `execution_counts.json` must report 12
updates and 12 forwards per rank/request; `denoise.txt` preserves sigma receipts.
`comparison.json` records the lane/window/overlap; existing Q0 precision maps,
media samples and complete-file `summary.json` remain available.

Benchmark-agent acceptance remains pending: guide immutability and actual
conditioning on the installed model, per-rank TP/SP behavior, full video/audio
coverage, one final decode/mux, cancellation cleanup, playability, seams, AV sync,
quality, peak memory and matched complete-file client E2E. No performance or
quality claim is established by this static implementation.

Corrective static review against the pinned upstream found no cumulative AV,
RoPE-offset or guide-mask defect in the canonical three-window path: clean
coverage is 107 video steps / 603 audio steps, with separate immutable guide
rows and offsets start*40/24. Upstream's Ref2VA-only checkpoint contract remains
a limitation: this T2VA/FL2VA adaptation has no verified guide-conditioning or
quality evidence, despite compatible packed shapes. It remains opt-in.

The benchmark launcher's first HTTP request (`sample-0.mp4`, excluded from
timing) is a normal generation request, not `batch.is_warmup`, and therefore
exercises all three continuation windows. The earlier server-internal warmup
bypasses continuation. Check the first HTTP request's three per-rank receipts
and 12-update/12-forward total in `server.log`; measured-request aggregation
intentionally excludes that warmup request.
