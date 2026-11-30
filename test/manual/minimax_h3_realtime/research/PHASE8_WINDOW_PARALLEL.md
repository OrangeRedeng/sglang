# Phase 8 WP1 / WP2 handover

Branch `research/h3-p8-wp`, independent base `f67ecf766b`. Implementation only:
no tests, imports of the runtime, inference, profiling or hardware access.

`SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS=2` pipelines **attention head groups
inside one Ulysses group**; it does not create resident window workers. GLM's
`run_grouped_requests` batches external AR conditioning, not H3 AV window
forwards. Same-step tensor batching is skipped: H3 explicitly requires
`x.shape[0] == 1` and a single packed-position/inverse-timestep map.

## Implemented WP2

`SGLANG_H3_WINDOW_PARALLEL=2` reuses the existing CFG communication axis as two
resident execution groups, with `--cfg-parallel-size 2`. This is **not CFG
guidance**: H3 still runs its one distilled positive branch. The existing
scheduler broadcasts the same request across this axis; TP/SP groups remain
separate. H3 admits this axis only behind the explicit WP2 environment flag.

Sixteen A3 NPUs partition into ranks 0–7 and 8–15, each TP2/SP4/Ulysses4/Ring1.
The resident TP weight shards are replicated across these groups. Both groups
read the same current global latent state. Group 0 executes even-numbered
windows and group 1 odd-numbered windows. Each computes its assigned windows
before either exchanges predictions, allowing simultaneous group execution.
Corresponding TP/SP ranks exchange FP32 predictions using existing device
broadcasts, then both apply the existing merge and one scheduler update. There
are four global updates, with no stale state or asynchronous diffusion.

No latent/prediction host round trips are added. One reduced error-status scalar
per step is read on the host so a caught forward exception is reported before
the peer enters prediction broadcasts. Device faults or failures within an
unfinished collective still depend on native distributed timeout/abort handling;
runtime failure/cancellation behavior has not been validated.

Supported: eager deterministic four-step T2VA, dense attention, LLLL,
fixed/shifted seams, two or three windows. WP2 rejects A5, DP replicas, FSDP,
DiT CPU offload, quantized lanes, conditioned tasks and wrong topology. Existing
window gates also reject compile, cache, rollout, spectrum and sparse paths.
No new public API, kernel, dependency, WP4, A5 or adaptive policy is introduced.

## Matched launch configurations (benchmark agent only)

Use the Phase 7 `run_c1_case` helper with this branch's clean host/container
checkouts and full source SHA. Preserve the existing manifest/receipt gates:
offline merged FlashGen4 + LightVAE12, supplied manifest SHA
`14881f983aae500c03d3e9ad2ecbf4c3823ee2fbde616905b446f4b55e92be03`,
1344x768, 362 frames at 24 FPS, complete audio, seed 1101, four rungs
1000/700/400/150, shifts 12/3 and the exact ledger prompt. No runtime LoRA.
Keep the same accepted runtime/residency/decoder flags and head-pipeline setting
in each matched pair. These commands are handover specifications, not executed:

```bash
# Load the established run_c1_case helper using this branch's PHASE7_REPO.
export H3_SOURCE_SHA=$(git -C "$PHASE7_REPO" rev-parse HEAD)
export H3_NUM_GPUS=16 H3_RING_SIZE=1 H3_LASER16=1
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
# W2 geometry, same LLLL/shifted/.08 policy, all 16 devices in both cases.
H3_SP_SIZE=8 run_c1_case p8-w2-wp1 H3_PROMPT="${H3_PROMPT:?Ledger prompt}" \
 SGLANG_H3_WINDOW_PARALLEL=1 SGLANG_H3_WINDOW_COUNT=2 SGLANG_H3_WINDOW_OVERLAP=0.08
H3_SP_SIZE=4 run_c1_case p8-w2-wp2 H3_PROMPT="$H3_PROMPT" \
 SGLANG_H3_WINDOW_PARALLEL=2 SGLANG_H3_WINDOW_COUNT=2 SGLANG_H3_WINDOW_OVERLAP=0.08
# W3 geometry, identical policy and overlap; static 2/1 window ownership.
H3_SP_SIZE=8 run_c1_case p8-w3-wp1 H3_PROMPT="$H3_PROMPT" \
 SGLANG_H3_WINDOW_PARALLEL=1 SGLANG_H3_WINDOW_COUNT=3 SGLANG_H3_WINDOW_OVERLAP=0.08
H3_SP_SIZE=4 run_c1_case p8-w3-wp2 H3_PROMPT="$H3_PROMPT" \
 SGLANG_H3_WINDOW_PARALLEL=2 SGLANG_H3_WINDOW_COUNT=3 SGLANG_H3_WINDOW_OVERLAP=0.08
```

The launcher sets the existing CFG axis to 1 or 2 and derives TP accordingly:
WP1 = TP2/SP8, WP2 = two TP2/SP4 groups. Setting SP4 with WP1 would instead
select TP4, so it is not the matched baseline above. Source/placement receipts
include WP2; there is no automatic fallback to WP1 after OOM or runtime failure.

## Execution receipts and limits

`H3 WP execution` records one unique request/step/window execution ID from each
owning group's leader. `window_parallel.json` requires exactly 8 global forward
IDs for W2 or 12 for W3. `denoise.txt` reports this logical global count.
`execution_counts.json` records actual per-rank forwards: W2 = 4 in either
group; W3 = 8 in group 0, 4 in group 1. Every rank performs four scheduler
updates. Do not sum identical TP/SP-rank counts to claim more global forwards.

Internal server warmup remains the native full-target path on both groups. The
benchmark client's excluded first HTTP request executes the actual WP2 lane.
Preserve existing media, sigma, all-rank execution, memory and E2E receipts.

HBM fit is **unverified**: each group needs a resident TP2 DiT shard plus its
window workspaces and the existing text/VAE components. An OOM is a WP2 blocker,
not permission to silently use WP1. Confirm separate collective ownership,
same-step execution, actual concurrency, parity/quality, final AV coverage,
failure handling, peak HBM and complete-file client E2E on the target. No
correctness, memory-saving or acceleration claim follows from static checks.
