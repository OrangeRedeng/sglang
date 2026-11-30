# Phase9 final pre-benchmark handoff

Implementation/static validation only. No hardware experiments were launched.
Use exactly eight explicitly allocated Ascend A3 IDs in the existing validated
container. BF16 and protected W8A8 linears only; no MXFP, A5 or WP8.

The independent lane SHAs, supported cases and blockers are in `READY.json` on
`research/h3-night-a3-handoff` under `research/night_a3_delivery/`. Check out the
exact lane SHA; keep all context, receipts and output outside the checkout.

## Context and simple commands

Retain the existing context keys: `source_sha`, eight integer `devices`, A3 `soc`,
`manifest`, canonical `manifest_sha256` (`checkpoint_contract.digest`),
`checkpoint_receipt`, original Phase8 `ledger`, `prompt_request_id` and the exact
`prompt_sha256`. No substitute prompt/model is permitted. Manifest validation
and engine execution now use the same isolated research environment.

For a subsequent authorized run, add `allocation` with the exact `devices` and
`exclusive=true`. `case_timeout_s` defaults to 3600 (maximum 14400); startup and
request timeouts default to 1800 each. Ports are allocated afresh for each engine;
HTTP, broker and rendezvous are checked separately. `--describe` never reads NPUs.

```bash
python3 test/manual/minimax_h3_realtime/research/night_a3_case.py B03 --context /absolute/context.json --output /absolute/results/B03 --describe
```

Only after separate hardware authorization, replace `--describe` with `--run`.

## Bounded measured memory preflight — for the later benchmark task

1. Confirm exclusive ownership of the assigned eight IDs and actual free HBM.
   Start with a known feasible BF16 TP2/SP4 window control (B02) before TP1/SP8
   replicas. Inspect checkpoint/residency and startup feasibility; do not invent
   a one-byte/full-model budget or force offload to make admission pass.
2. Describe the exact BF16 case with `--memory-probe --describe`. Record its
   contract digest with `night_a3_contract.digest(result["contract"])`. The later
   benchmark operator must explicitly admit that first controlled diagnostic by
   adding `probe_admission={contract_sha256,devices,approved_by}` to context. This
   records authorization/admission of a bounded probe; it asserts no budget.
3. Only during the separately authorized benchmark task, run the same command
   with `--memory-probe --run`. The supervised engine uses all eight allocated
   IDs, one real HTTP warmup and one full saved-AV request. The wall-clock limit,
   owned-group cleanup and fatal-error stop rules also apply to this first probe.
4. Successful probes produce `memory-admission.json`: real all-rank allocator
   peaks and 50ms device-free samples, checked against actual worker device
   assignments. `observed_required_free_bytes` is an observed lower bound, not
   a guaranteed budget or true device peak. Startup/transient external HBM is
   not fully covered. Failed/incomplete probes generate no usable admission.
5. `budget_review` starts as null. Review the actual measurement and startup/
   external-allocation evidence; provide a named reviewer and eight justified
   `required_free_bytes`, each at least its measured lower bound. Never fill
   guessed values to unblock a queue. Unresolved bounds remain a blocker.
6. Set context `memory_preflight` to that reviewed receipt's absolute filename.
   Normal launches require an exact source/checkpoint/topology/precision/runtime
   contract match and live free memory above every reviewed bound. Repeat the
   probe/admission for changed topology, AdaLN, precision or TileBatch. WP uses
   this same measured receipt, with its additional eight-A3 transport guards.

```bash
# Prepare only now; --run is for the later authorized task.
python3 test/manual/minimax_h3_realtime/research/night_a3_case.py B02 --context /absolute/context.json --output /absolute/results/B02-memory --memory-probe --describe
```

After BF16 controls and all eight certified Q0 maps exist, the same measured
probe is available for protected Q02/Q03 precision; Q03 retains the matched Q2
human-acceptance gate. INT8 memory budgets are never borrowed from BF16.

Memory probes are always diagnostic and never performance candidates or quality
acceptance. Their full-forward allocator peak includes VAE; device samples are
explicitly not a true device peak and do not establish quality/correctness.

## Accepted optimizations and matched cases

The Phase7/8 source implementations remain in place: rotary cache, FP32 residual
rounding, window workspace, compact frame transfer, direct Laser/crop and fused
modulation. The adapter restores Ulysses pipeline groups=2 and explicitly sets
AdaLN memo=0. Cache-DiT, graph and compile stay off; default VAE TileBatch stays 2.
Online AdaLN is varied only by matched BF16 controls: `A3OFF/A3ON` for SP8 W3 and
`A4OFF/A4ON` for SP8 W4. Their remaining runtime settings are identical. Protected
INT8 uses the matched AdaLN-OFF recipe until online INT8 dispatch is established.
Existing SwiGLU producer fusion remains gated/off in these new quant recipes.

`T04/T08` select a matched BF16 SP8 window/native candidate. For the selected
BF16 chunk/hybrid/WP finalist, use its existing supported case ID with
`--tile-batch 4` or `--tile-batch 8`. Both paths require a completed matched BF16
control and a matching `tile_receipt` from its `tile-receipt.json`, including all
rank ownership and enough effective local tiles on every active decode rank.
Nominal global tile counts are insufficient. Insufficient local work blocks the
case. Batch4/8 lifts the old NPU clamp only under the explicit admitted flag;
quality=exact and unflagged baseline behavior are preserved. New memory admission
is mandatory for the changed batch; no batching speedup is claimed.

## Exact selection and quality gates

`best_w` now selects performance candidates even while human quality is pending;
it never labels those candidates accepted. Eligible rows must match exact source,
checkpoint, IDs, prompt/seed, precision, scheduler, backend, overlap/seam, AdaLN,
placement and runtime optimizations. Realized all-rank AV geometry is recorded:
context/blend ranges, shifted plans, duplicated video/audio rows and overlap
units. W2 uses full-latent-time overlap; W3+ uses nominal-window-time overlap.
Chunk receipts retain exact cumulative AV/guide geometry.

Every successful run creates `night-result.json` and atomically appends it to the
ledger with `quality_status=pending`. Real HTTP warmup and measured requests must
have complete rank geometry and exact physical scheduler/forward counts. Saved
AV hashes and native 32kHz audio are checked. Q0 maps are certified only after
completion and carry `night_contract`, `night_geometry` and its digest; old/raw
maps without these fields cannot authorize Q2/Q3. All eight maps must agree.

Q2/Q3 require exact BF16 geometry/runtime Q0 maps and real eight-rank format29
npu_quant_matmul receipts. Q3 additionally requires matched Q2 actual-NZ evidence
and explicit human acceptance. To record a review, append a complete copy of the
run row with the new `quality_status`, plus `quality_review` containing decision,
named human reviewer, contract digest, geometry digest and matching `media_sha256`.
Only a real human review may set acceptance; do not fabricate one overnight.
The latest review per immutable output supersedes earlier pending rows, including
rejections. A partial/mismatched modern review fails closed. Legacy Phase8 prompt
rows remain readable but cannot supply missing modern performance/quant evidence.

Finite-tensor, actual backend dispatch, seams, audio/A-V alignment and multi-seed
human quality gates remain required; file/counter/static checks do not replace them.

## Serial queue, recovery and cleanup

`night_a3_queue.py plan.json` only describes explicit entries. A later `--run`
requires `deadline_seconds` (1..43200), a `cases` list of checkout/case/context/
output entries, and a known-good `recovery` entry (checkout/case/context/output_root).
Entries may set `tile_batch`. One queue and one eight-device server hold exclusive
locks. Each engine gets fresh ports; context/output sidecars cannot be overwritten.

Timeouts terminate the owned adapter gracefully so its launcher trap can stop
its own server process group; bounded KILL follows if needed. PID/start-time
receipts protect fallback cleanup. Missing ownership after a server-start marker,
lost completion, cleanup/device-health failure, OOM, core errors and collective
or request timeouts halt the queue. No system-wide kill or NPU reset occurs.
Other failed requests get at most one known-good recovery engine before proceeding
to independent cases; recovery failure halts. Unresolved admission/dependencies
are skipped before starting hardware. All successful/failing launched cases keep
status/logs and ledger entries. There is no unbounded automatic retry.

## Communication proposal (deferred)

Broadcast remains the WP control. Packed AV FP32 weighted numerator/denominator
All-Reduce needs full-size accumulation buffers, exact disjoint ownership across
corresponding TP/SP ranks, matching shifted/halo geometry, denominator reduction
and fresh memory admission. It changes collective order and may increase bytes
at WP2 despite reducing calls. This is not a small evidence-backed change before
first device validation; no All-Reduce flag/kernel was enabled. Revisit on an
independent gated branch after broadcast parity, actual HCCL and HBM measurements.

## This branch

Lane: R4. Supported adapter IDs: `B00`, `B01`, `B02`, `B03`, `G02`, `G04`, `G05`, `G06`, `G08`, `C02`, `C03`, `C04`, `O05`, `O15`, `P21`, `P22`, `P41`, `P42`, `P48`, `P26`, `P28`, `P2PRLL`, `P2PLRL`, `A3OFF`, `A3ON`, `A4OFF`, `A4ON`, `T04`, `T08`, `P12`, `P46`.

`P12` adds W2/WP2/TP1/SP4. `P46` adds conditional W6/WP4/TP1/SP2; ownership is 2/2/1/1 windows per step, not balanced. Its physical forward counts differ by group and are verified accordingly. WP8 and WP INT8 remain blocked.
