# P09 MindIE-SD-only implementation

Status: IMPLEMENTED_DEVICE_PENDING for optional sparse-provider boundary and execution receipts; kernel/quality matrix BLOCKED on operator environment. Independent R08 base 44a9c167de370f66bf6a1efb527abe6b8d12304e, remote verified. No P03/P04/P05 runtime imports. No CPU tests, hardware runs or dependency installation performed.

Implemented lazy sparse-provider loading within existing Ascend sparse backend abstraction. Importing backend definitions or executing native dense steps no longer imports mindiesd.sparse_attention unconditionally. Only a selected sparse invocation requires the dependency. Installed callable signature binding gives a precise version/mode/precision incompatibility error before invocation where Python signature introspection is supported. Opaque callable signatures remain subject to the actual provider's runtime validation. No unknown argument is silently dropped and no precision/mode is retried.

Existing dispatch-attempt records are retained. A separate sparse_completed record is emitted only after every per-sample provider call returns successfully, recording actual provider version, rank, step, BSND shape, dtype and head dimension. This proves successful host invocation, not asynchronous device completion or kernel identity; profiler/terminal completion evidence remains necessary. Uses the existing SGLANG_H3_ATTN_DISPATCH_LOG flag, with the existing bounded dispatch log. Added execution-time schedule-index validation against actual num_steps; historical 50-step dense-prefix settings must not be transplanted to four-step workloads.

Inventory: ascend_sparse_attn supports rf_v2/rf_v3/ada_bsa metadata with bf16/mix/fp8/mxfp4 precision strings. This is parser support, not A3 kernel support. RainFusion causal requests are rejected. Dense dispatch reuses AscendFA and its existing A2/A3 Laser-BF16 and newer-SoC quantized-attention checks. ascend_fa.load_mindiesd_quant_attention was already optional/lazy. No new sparse algorithm, cache, freezing, VAE quantization or 950-only force-enable was added. DiT weight precision, attention arithmetic and sparsity remain independent controls.

Live upstream search found #50330 proposing MindIE-SD installation and rf_v3 BF16 NPU CI; its description explicitly leaves A3 consistency/performance pending. #40580/#46029 remain integration leads, not new device evidence in this workspace. Exact installed CANN/TorchNPU/MindIE-SD versions, SKU and historical 62.55/28.45 s conditions are unavailable. Those measurements are not reproduced or used for a speedup.

Feature matrix:

| Lane | Source status | Current evidence |
|---|---|---|
| Native FA/Laser BF16 | existing | A3 runtime untested here |
| MindIE sparse BF16 rf_v2/rf_v3 | existing plus provider diagnostics | installed API/kernel/quality untested |
| MindIE MIX | accepted metadata | exact installed A3 kernel compatibility untested |
| Quantized dense/sparse | existing guarded routes | A3 unsupported combinations stay rejected; other cells untested |
| Selective/full W8A8 DiT crossed with attention | separate P05/P10 integration | not implemented by changing attention precision |
| A5 MXFP8 combinations | later lane | static/pending hardware |
| MindIE VAE/residency/output overlap | no usable implementation verified | blocked; no speculative port |

Prepared operator sequence: in the exact checkout and approved A3 container, inventory installed packages/SKU, use verified merged checkpoint manifest/receipt, record 16 visible dies separately from physical cards. Run matched native B0 first with H3_REPEATS=3 and graph/cache disabled. Use existing r08_dispatch_probe.py --help to select one explicit operator case at a time; API import is not a kernel result. Supply the actual four-step sparse configuration explicitly through H3_ATTENTION_BACKEND=ascend_sparse_attn and H3_ATTENTION_CONFIG. Example experimental BF16 policy (not quality-approved):

```bash
H3_NUM_GPUS=16 H3_LASER16=1 H3_REPEATS=3 H3_ATTENTION_BACKEND=ascend_sparse_attn H3_ATTENTION_CONFIG='{"sparse_type":"rf_v2","precision":"bf16","sparsity":0.6,"skip_first_steps":1,"skip_last_steps":1}' SGLANG_H3_ATTN_DISPATCH_LOG=1 bash test/manual/minimax_h3_realtime/research/run_a3_windowing.sh --inside "$PWD" B0 /new/artifacts/P09-sparse-screen
```

Command is prepared, not executed. Confirm the actual policy reaches metadata and inspect successful records, dense/skipped phases and all-rank counts; save a separate correlated device profile. Compare raw latents/AV and preregister sparse quality acceptance; no single-sample SSIM promotion. MIX/quantized screens need installed-provider/SKU evidence first. No weight download, version upgrade, CPU fallback or projected speedup. P10 must treat this as infrastructure readiness, not an accepted attention candidate.

## Corrective increment

MXFP4-only options are excluded from BF16/MIX dispatch. Remaining mode integration needs installed MindIE exported API and per-SKU kernel contracts, including supported RF layouts and mask semantics. Static inspection only. No execution validation.
