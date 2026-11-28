# P03 corrected handoff implementation

Status: PROTOTYPE / device validation pending. Branch starts at P02 95b99919e8eb61ad3aacf315a9abde392aa22561, retaining the Phase 2.2 baseline and reviewed replay interface. Independent topic feat/minimax-h3-p03-output-overlap. No CPU tests or hardware runs, per user instruction.

Actual existing paths: MiniMaxH3VideoVAE._run_tile_tasks delegates to batching.forward_many; complete equal-shaped adjacent tiles already preserve order and partial final groups. Extended the explicit NPU tile controls to batch8. Exact quality still selects one tile. P02 ownership/group receipts remain authoritative; configured batch is not actual batch. Automatic activation-memory selection remains unresolved: input byte size alone cannot predict ViT activation peaks, so no unverified auto-memory heuristic is enabled.

Existing _sample_to_uint8_frames already converts on the device before D2H with the baseline multiply/clamp/truncate order. Added opt-in bounded NPU pinned staging via iter_npu_frames: at most two 32 MiB host slots, explicit producer event and transfer-stream dependency, terminal completion before reading host bytes, device staging retained through copy, independent CPU output ownership. The consumer iterator permits transfer of the next chunk while processing a completed one. Existing list-based materialization consumes the iterator before encoding; full transfer/encoder overlap is therefore NOT claimed. The existing encoder/mux still owns output finalization and audio timebase. No HCCL ordering or global barrier was removed.

Audio/video overlap already exists in the R06-derived stage, gated by resident audio and decode parallelism, with owner side streams. Its performance and resource budget require A3 allocation; no new placement policy was added. Temporal-window batching remains blocked on halo/causal parity. Graph stays off; graph+AV combination remains blocked. No spatial_shard, quantized VAE kernel or MindIE-specific change.

Remaining P03 work: activation-aware auto batching with real peak evidence; output-rank-only gather audit; stream-to-encoder integration with cancellation/error propagation; actual first/last tile timelines; matched 16-visible-A3 benchmarks and complete MP4/PCM quality acceptance. This is not a complete validated P03 exit. Hardware/checkpoint/software inventory is unavailable in this local workspace. No speedup, device support or A3 exit is asserted.

Prepared commands inside the operator-approved A3 container, using this exact checkout and existing verified H3_CHECKPOINT_MANIFEST/H3_CHECKPOINT_RECEIPT, allocated ASCEND_RT_VISIBLE_DEVICES, H3_NUM_GPUS=16 and H3_LASER16=1:

```bash
run=test/manual/minimax_h3_realtime/research/run_a3_windowing.sh
H3_REPEATS=3 SGLANG_H3_VAE_NPU_GRAPH=0 SGLANG_H3_VAE_AV_OVERLAP=0 bash "$run" --inside "$PWD" B0 /new/artifacts/P03-reference
H3_REPEATS=3 SGLANG_H3_NPU_FRAME_TRANSFER=1 SGLANG_H3_VAE_NPU_GRAPH=0 SGLANG_H3_VAE_AV_OVERLAP=0 bash "$run" --inside "$PWD" B0 /new/artifacts/P03-transfer
H3_QUALITY=lossless SGLANG_H3_VAE_TILE_BATCH=8 SGLANG_H3_VAE_EXECUTION_DIR=/new/artifacts/P03-tile8-receipts bash "$run" --inside "$PWD" B0 /new/artifacts/P03-tile8
```

Use separate unique artifact roots and matched baseline, seed, encoding and checkpoint. Tile1/2/4/8 sweeps use the same lossless lane; do not compare their timing against unmatched exact quality. Every command is prepared only, not executed.

## Corrective increment

Independent TileParallel subgroups implemented. Remaining auto batching needs a per-shape activation-budget contract; owner-only gather needs decoder return/output ownership redesign. Static inspection only. No execution validation.
