# R5 final implementation and campaign

Run inside the existing A3 container with the pinned checkout available. No new
packages are required. No hardware execution was performed during implementation.
`READY.json` pins the executable implementation commit. The later metadata commit
only carries handoff receipts. Deploy `READY.json`'s `source_sha`, rather than an
unpinned branch tip, and use its adjacent campaign entrypoint.

The campaign uses exactly sixteen distinct Ascend910_93 devices, resident model
groups, native FlashGen4 rungs 1000/700/400/150, four scheduler updates, full
1344x768 AV (362 frames at 24 FPS, 32kHz audio) and LightVAE12. Eight-device legacy
cases remain available through the existing adapter. No MXFP/A5 kernels, dynamic
weight redistribution, aggressive caching or new attention kernels are enabled.

The archive supplied the six actual campaign adapter files. Their individual
SHA256 values and the archive hash are in `R5_SOURCE_PROVENANCE.json`. The reported
campaign tip is `224262fff56d6ebdf5194dd58e85e46b2c127501`; its Git ancestry was
unavailable. The user explicitly authorized porting archived adapters instead.
Published R4 base is `60675bec4422f740c1aebc3927cc2c1a12de03ba`; the halo/cosine
implementation is adapted narrowly from R2 `5dc014372179496eed7b385cdea83179555e6225`.

## Prepare once

Set the following shell variables to real server paths. Keep `R5_ROOT` outside
the checkout and outside the existing campaign directory. Preserve the old
campaign's contexts, queue, ledgers, receipts and running processes.

```bash
RESEARCH="$PWD/test/manual/minimax_h3_realtime/research"
R5_ROOT=/home/aibot/h3-r5-final
OLD_CONTEXT=/home/aibot/h3-phase9-20261201/night-r4-context.json
python3 "$RESEARCH/r5_campaign.py" --prepare-context "$OLD_CONTEXT" \
  --context "$R5_ROOT/context.json" --state "$R5_ROOT/state.json"
```

The preparer copies the old ledger to a new file and points the new context at
this exact checkout SHA. Confirm checkpoint manifest/receipt, original prompt,
16-device exclusive allocation and all paths. Fill `campaign_admission` with an
operator identity, a list of authorized probe topologies (for example the names
in `r5_campaign.json`), and a reviewed memory policy: reviewer, explicit positive
`headroom_bytes`, justification and `startup_bounds_reviewed=true`. No budget or
headroom is supplied by this implementation. Missing admission blocks execution
before probing. Device leases also prevent overlapping an active Phase9 engine.

Every new contract first obtains a bounded full-request memory probe. Admission
uses its observed per-rank lower bounds plus the operator-approved headroom,
checks source/checkpoint/topology/precision and current free memory. Startup and
external allocations need operator review; allocator peaks plus 50ms device-free
samples are not true device HBM peaks. AdaLN's reported TP2 saving is never used
as a TP1 budget. Fresh source commits invalidate old receipts.

## Launch and resume

One command launches all stages in a detached session with durable server-side
state and logs. It survives SSH disconnection. Do not launch a second campaign.

```bash
python3 "$RESEARCH/r5_campaign.py" --context "$R5_ROOT/context.json" \
  --state "$R5_ROOT/state.json" --run
```

Resume after checking an exceptional failure:

```bash
python3 "$RESEARCH/r5_campaign.py" --context "$R5_ROOT/context.json" \
  --state "$R5_ROOT/state.json" --run --resume
```

The manifest/context identity, resolved candidates, individual attempts and
absolute 12-hour deadline persist across resumes. A matching completed attempt
is consumed once; a lost completion receipt halts rather than launching a
duplicate engine. A healthy non-device failure gets at most one retry on a fresh engine and a new
output path, retaining the failed attempt. Timeout, OOM, collective/device error or uncertain cleanup
halts for operator inspection. Cleanup addresses only owned PID/start-tick
receipts and uses bounded TERM/KILL. No device reset or global process kill.
The same queue/server/device locks as Phase9 enforce isolation. Ports are fresh.
Engines are deliberately fresh between different contracts; same-contract final
repeats share a single engine and HTTP warmup. Receipt reuse always requires the
full experimental contract; source mismatches never become matched controls.

The default stages are bounded: eight topology screens; eight quality/context
screens on the fastest feasible topology; up to four acceleration cases; one
compatible combination and three distinct finalists with three measured samples
each. Selection is for performance only. Explicit quality rejections are
excluded. W8 LLLL is rejected unconditionally. An accepted label requires the
existing named human review tied to contract, geometry and saved AV hashes.

Stage1 separately exercises TP8/SP1/WP2, TP4/SP1/WP4, TP1/SP8/WP2,
TP1/SP4/WP4 and the requested TP/SP hybrids, plus TP2/SP8/WP1. Pure TP uses
Ulysses1; it never silently becomes SP. Actual TP/SP/WP memberships, Ulysses and
Ring sizes, sharding admission, execution counts and ownership are checked.
Laser is an explicit case setting. FA is selectable only with divisible local
heads; unsupported combinations fail preflight rather than substituting Laser.

Stage2 defaults include all three matched halo/blend pairs, matched early/late
context schedules, PRLL, 2444 and shared same-sigma AV anchors. The manifest also
lists prepared alternatives: LLLL/PLLL/PRLL/PLRL/PLLR/PPLL/GPLL and
2444/2244/2448/4442/1444. Choose alternatives before launching by editing a copy
of the manifest and passing `--manifest`; do not change a running manifest.

Every step reads the immutable current global AV state. Windows and context
retain absolute multimodal RoPE. Context-only predictions are cropped before
normalized FP32 cosine fusion and exactly one global update. Fixed groups may
be idle even on G/P/R steps; idle groups still join the fixed-order control and
broadcast protocol. Optional cost scheduling uses actual padded packed AV/text
rows and a deterministic quadratic attention estimate; round-robin remains the
reference (`scheduler: "round_robin"`). No dynamic model residency changes occur.

Video/audio halo and blend each accept one fraction or four comma-separated
fractions. Fractions refer to nominal **video temporal window length per internal
side**; both AV boundaries are mapped through native absolute temporal RoPE.
Audio can use its own fractions on that same timeline. `.25` halo / `.05` blend
means context extends .25 nominal windows per side but predictions contribute
only .05 per side. Realized integer context/blend ranges, anchor row indices,
packed row counts and duplicated rows are recorded. `counts` is independent of
these schedules. `overlap` schedules apply to ordinary windows; explicit halo
and blend replace their ordinary overlap geometry. R5 uses fixed seam centers.

Stage3 enables TileBatch4/8 only when the exact BF16 parent's runtime local tile
counts permit them. Packed AV broadcast is independently gated and retains the
separate broadcasts as control. Protected INT8 is explicitly skipped in this
initial R5 campaign: the new WP/AdaLN/halo path lacks its required matched Q0,
all-rank NZ and human acceptance chain. Existing Phase9 protected INT8 gates are
preserved; this runner never bypasses them to fill an optional slot.

## Consolidated results and quality review

```bash
python3 "$RESEARCH/r5_campaign.py" --context "$R5_ROOT/context.json" \
  --state "$R5_ROOT/state.json" --report
```

`FINAL_REPORT.md` and `FINAL_REPORT.json` consolidate E2E samples, request-scoped
DiT/VAE stage metrics when emitted, geometry, all-rank execution counters,
measured memory-admission receipts and communication receipts. Communication
reports actual call counts, logical prediction bytes, explicit allocation bytes,
allocation/broadcast enqueue time and synchronized failure-control wait. These
host timings include queue/arrival effects; isolated idle/device bandwidth are
not inferred. Optional synchronized WP diagnostic timing remains separate from
performance samples.

FFmpeg automatically makes contact sheets and short AV seam previews under each
result's `review/`; original full-resolution outputs are unchanged. Review local
seams/AV timing separately from global identity, scene and motion consistency.
Seam blending cannot substitute for global context. Missing stage metrics or
preview tools are reported explicitly, never synthesized. Missing optional tile
admission skips that case while independent cases continue.

Fixed bridge forwards, adaptive bridges and nested SP transitions are deferred.
A future TP1 SP4/SP8 transition can use pre-created nested communicators with
replicated weights, but needs globally ordered transitions, group-specific
packing/RoPE caches and backend validation. The fixed-group planner and ownership
metadata do not assume all groups are active, so later group merging remains
possible. Dynamic TP, SP16 and weight redistribution are not implemented.
