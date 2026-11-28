# P05 corrected package

Status: PROTOTYPE, device acceptance pending. Independent base R05 3eb13eac909662f3ff9182e9340e5002c2b20b5b (remote verified). No P03/P04/P09 runtime optimizations imported. No CPU tests or hardware runs, per user instruction.

Implemented opt-in NPU TP>1 reuse in the existing _adaln_memo_params path. Each rank caches its own project_local outputs, then performs the same stacked all-gather on every forward, including hits. Local hit/eviction divergence therefore does not skip a collective. Split_output still receives full projection rows. Existing TP1 behavior retains its default enable policy; TP>1 requires the existing SGLANG_H3_NPU_ADALN_MEMO=1. The memo retains the same native projection arithmetic and does not cache activation-dependent normalization or alter DiT NFE.

Keys retain exact timestep bits, shape/dtype/device and conditioning epoch/weight pointer/version; added strides, TP size and projection TP ranks. Existing exclusions retain sidecar, compile/capture, offload and approximate-cache guards. NPU quantized AdaLN projections are explicitly excluded. Entries are bounded to 32 and 256 MiB; oversize results execute without admission. Completion events order cross-stream consumers without a host/global barrier. Counters expose hits, misses, actual projections, evictions, gathers and resident cached bytes. Worker-level concurrent request execution is not supported by this prototype; do not share it across independently scheduled forwards.

Inventory: MiniMaxH3AdalnProj.project_local/split_output in runtime/models/dits/minimax_h3.py; deterministic time embedding feeds per-block projections. Existing prepare_adaln_plans and minimax_h3_adaln_cache.py already implement offline/online cache pathways. Cache constructor rejects generic quantization except its explicit online FP8/MXFP8 case; W8A8 sidecar compatibility is unsupported. Paging/streams include CUDA-only assumptions and need a separate target-backed port, not a claim that TP1 memo enables sidecar support. Resident projection weights are retained. No A3 HBM savings or speedup is asserted.

Existing R05 producer fusions, quality toggle, QKV packing, Laser eligibility and contiguous-run modulation are preserved. No new producer-to-W8A8 fusion is claimed. Selective W8A8 remains on independent R02; importing it here would violate controlled P10 integration. A3 primitive kernel/precision evidence and protected-layer checks are still required. A5 MXFP8 is deferred.

Live upstream research: open SGLang #53338 batches AdaLN requests on AMD and explicitly excludes TP>1; its <=16-row bitwise claim is specific to hipBLASLt and is not ported to NPU. Issue #35495 describes tiered GPU/pinned-host cache lifecycle and measured H200 costs, not A3 validation. Local origin/main reference was 27db3ecd2b9d631d77d6d83afa836e3d3205a7a3; the fork remote main was f70068d2b34b5d6057bd6ff2588a0394e7a61513. Neither was merged. Hardware/software/checkpoint inventory and matched A3 measurements are unavailable locally.

Prepared operator commands inside the approved A3 container, with existing verified checkpoint manifest/receipt, allocated devices, H3_NUM_GPUS=16 H3_LASER16=1, fixed seed/quality/encoding:

```bash
run=test/manual/minimax_h3_realtime/research/run_a3_windowing.sh
H3_REPEATS=3 SGLANG_H3_NPU_ADALN_MEMO=0 bash "$run" --inside "$PWD" B0 /new/artifacts/P05-resident
H3_REPEATS=3 SGLANG_H3_NPU_ADALN_MEMO=1 bash "$run" --inside "$PWD" B0 /new/artifacts/P05-memo
```

These commands were not executed. Compare every rank's projection outputs at every actual timestep, latents and decoded AV; record cold miss and warm hits separately and exact DiT counts. Repeat changed schedules/conditioning epoch and TP/SP topologies. No quality/latency promotion is authorized by host implementation alone.

Remaining: offline sidecar metadata/loader NPU audit and port, tiered online lifecycle, inference-weight update guarantees, concurrent-forward ownership, fused W8A8 producer implementation, full all-rank counter receipts and matched device matrix. P05 is not a completed A3 exit; P10 must not treat this prototype as accepted.

## Corrective increment

Fully gathered memo uses TP key/hit agreement and consumer stream ownership. Remaining producer fusion needs a compatible quantized-input ABI through existing H3 linear consumers; immutable sidecar and concurrent weight-update paths still need complete static audit. Static inspection only. No execution validation.
