# P04 corrected distributed execution and residency

Status: PROTOTYPE / device acceptance pending. Independent R07 base 36d129a1879576bde321789e87a92ea92b6ebcdd, remote verified. No P03/P05/P09 changes imported and no new distributed scheduler. No CPU tests or hardware runs, per user instruction.

Implemented profile-only per-rank stage residency receipts at actual H3 stage execution. Receipt includes process PSS, allocated/reserved/peak memory, configured prefetch/resident layers, actual GPU layer/event inventory, copy stream and mapped-courier host-wait counter before/after. A terminal event is awaited on the stage's current stream for diagnostic completion; host enqueue/return and device elapsed clocks remain distinct. This is not a cross-stream occupancy union or proof of HCCL/compute overlap. Failure receipts avoid further device queries after a fatal stage error. Ordinary unprofiled execution does not add these events or waits.

Launcher exposes existing component residency and layerwise prefetch1/2/4/resident-layer controls, with validation and comparison metadata. Resident DiT remains default. Supports existing 8-visible-die TP1/SP8 or TP2/SP4, and 16-visible-die TP2/SP8. Physical card count must come from operator topology inventory; visible dies are not renamed physical cards. No new group construction or stage repartitioning is introduced.

Source audit: layerwise_offload.LayerwiseOffloadManager already creates a device-module copy stream, records per-layer completion events, and orders consumers using wait_event. _collect_mapped_layer binds courier results and record_stream protects consumed storage. MappedLayerCourier already implements bounded pinned slots and background staging; adding a second courier/scheduler would duplicate that mechanism. Existing release operations and HCCL collectives remain untouched. AdaLN residency is left to P05/P10; invariant conditioning is not deliberately rebuilt by a new placement policy here.

Dependency DAG: text/material encoding -> initial noise/schedule -> sequential DiT scheduler updates -> AV decode -> output conversion/encoding/mux -> client receipt. Consecutive DiT steps depend on updated latents and cannot be distributed as independent workers. R07's remote-window stub is not used for stage placement. GLM-style worker transport cannot be assumed to reduce single-request latency; measured transfer/serialization costs and native component group support are required first.

The inherited audio-side-stream gate on this branch is CUDA-only; the historical NPU overlap flag does not establish activation. No NPU overlap activation is claimed. P03 owns output scheduling, so this branch does not independently import its implementation. Real HCCL overlap, device idle time, weight transfer bytes, side-stream terminal completion and actual component groups require correlated A3 profiler evidence.

Prepared commands inside the operator-approved container with this exact checkout, verified existing H3_CHECKPOINT_MANIFEST/H3_CHECKPOINT_RECEIPT and assigned ASCEND_RT_VISIBLE_DEVICES:

```bash
run=test/manual/minimax_h3_realtime/research/run_a3_windowing.sh
H3_NUM_GPUS=16 H3_LASER16=1 H3_REPEATS=3 bash "$run" --inside "$PWD" B0 /new/artifacts/P04-resident
H3_NUM_GPUS=16 H3_LASER16=1 H3_DIT_RESIDENCY=component-offload H3_REPEATS=3 bash "$run" --inside "$PWD" B0 /new/artifacts/P04-component
H3_NUM_GPUS=16 H3_LASER16=1 H3_DIT_RESIDENCY=layerwise-offload H3_PREFETCH=1 H3_REPEATS=3 bash "$run" --inside "$PWD" B0 /new/artifacts/P04-prefetch1
H3_NUM_GPUS=16 H3_LASER16=1 H3_DIT_RESIDENCY=layerwise-offload H3_PREFETCH=2 H3_PROFILE=1 bash "$run" --inside "$PWD" B0 /new/artifacts/P04-prefetch2-diagnostic
H3_NUM_GPUS=8 H3_TP_SIZE=1 H3_REPEATS=3 bash "$run" --inside "$PWD" B0 /new/artifacts/P04-TP1-SP8
H3_NUM_GPUS=8 H3_TP_SIZE=2 H3_REPEATS=3 bash "$run" --inside "$PWD" B0 /new/artifacts/P04-TP2-SP4
```

Do not combine diagnostic samples with latency aggregates. Compare cold load/build, first request and warmed repeats separately; preserve slow samples. Require all-rank source/precision/NFE and AV quality, nonzero execution counters and a correlated trace for any concurrency claim. The 8-die configurations are a separate matched topology lane, not compared directly against 16 dies as a speedup.

Remaining: real stage-group placement/transport integration where justified, HCCL contention and duplicate gather audit, request-scoped transfer-byte receipts, all-stream completion proof, supported NPU overlap implementation and matched A3 acceptance matrix. Hardware SKU/stack/checkpoint inventory unavailable locally. No E2E benefit or completed P04/A3 exit is claimed. A5 tuning remains deferred.

## Corrective increment

Opt-in NPU component prefetch uses existing memory manager streams and events. Separate stage placement still needs H3 encoder/DiT/VAE handoff ownership and subgroup rank mapping through existing worker interfaces. Static inspection only. No execution validation.
