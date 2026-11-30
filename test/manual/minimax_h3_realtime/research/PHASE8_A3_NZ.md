# Phase 8 A3 W8A8 NZ cases (device agent only)

Branch: `research/h3-p8-a3-nz`, base `f67ecf766b`.
No inference, tests, profiling or hardware validation was performed here.

In this base, the shared online kernel already replaces the TP-local weight
before transposing `[N, K]` to `[K, N]` and casting. The diffusion adapter now
enables internal formats before that final cast on pre-950 devices. The existing
INT8 K%16/N%32 guard retains ND for unaligned shards; requested NZ that resolves
to another format logs a fallback. Parameter registration, scales and orientation
stay with the shared kernel. No forward-time casts were added. BF16 remains the
default; the setting applies only when online W8A8 is selected.

TorchNPU/CANN is absent locally. The device-only commits `29ec1b6827` and
`363329d3a9` are absent from the local object database and were not imported.
Reconcile their contents before applying this branch on the device checkout.
The enablement is process-wide inside a W8A8 worker; verify fused producer ND
admission and unrelated BF16 operator layouts on the installed build.

Contract references: [TorchNPU internal-format option](https://github.com/Ascend/pytorch/blob/master/torch_npu/npu/npu_config.py),
[TorchNPU format allocation](https://github.com/Ascend/pytorch/blob/master/torch_npu/csrc/aten/common/TensorFactories.cpp).
Installed-version behavior, actual NZ consumption, fused dispatch, numerics,
quality and E2E remain unverified. Source counters establish successful operator
calls; device traces must establish the underlying kernels.

Use the existing Phase 7 `env.sh`/`run_native_case`/`run_c1_case` setup and pinned
FlashGen4 + LightVAE12 manifest, seed 1101, ledger prompt, 1344x768/362 frames,
four rungs 1000/700/400/150 and shifts 12/3. Set this branch's exact source SHA
and checkout through the existing source gates. Retain TP2/SP8, Ulysses8/Ring1,
Laser padding and all accepted native/W3 runtime settings. No runtime LoRA.

The launcher now forwards `SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT` through Docker
and clears inherited container values. Always specify it explicitly for these
comparisons: `0` requests NZ; `1` skips explicit casts (require actual ND receipts).
It affects all weight-format
casts, so obtain a matching Q0 for each setting and each native/window lane.

| Lane | Quantization | Disable format | Fused producer |
|---|---|---:|---:|
| Native Q0 NZ / ND controls | Q0 | 0 / 1 | 0 |
| Native FC2 NZ / ND | Q3 FC2 allowlist | 0 / 1 | 0 |
| Native fused FC2 NZ / ND | Q3 FC2 allowlist | 0 / 1 | 1 |
| W3 shifted .08 Q0 NZ / ND | Q0 | 0 / 1 | 0 |
| W3 shifted .08 FC2 NZ / ND | Q3 FC2 allowlist | 0 / 1 | 0 |

For example, these are handover commands, not executed commands:

```bash
run_native_case p8-native-q0-nz H3_QUANT_CASE=Q0 SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=0
# Set H3_QUANT_REFERENCE to this case's precision-rank-0.json, then regenerate
# fc2.json using the Phase 7 Q3 --projections mlp.fc2 --allowlist-only recipe.
run_native_case p8-native-fc2-nz H3_QUANT_CASE=Q3 \
 H3_QUANT_REFERENCE="$H3_QUANT_REFERENCE" H3_QUANT_ALLOWLIST="$H3_ARTIFACT_PREFIX/fc2.json" \
 SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=0 SGLANG_H3_NPU_SWIGLU_QUANT=0
run_native_case p8-native-fused-nz H3_QUANT_CASE=Q3 \
 H3_QUANT_REFERENCE="$H3_QUANT_REFERENCE" H3_QUANT_ALLOWLIST="$H3_ARTIFACT_PREFIX/fc2.json" \
 SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=0 SGLANG_H3_NPU_SWIGLU_QUANT=1
# Repeat the three cases with disable-format=1, a fresh ND Q0 and regenerated list.
run_c1_case p8-three08-q0-nz H3_QUANT_CASE=Q0 SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT=0 \
 SGLANG_H3_WINDOW_COUNT=3 H3_WINDOW_POLICY=LLLL H3_SEAM_POLICY=shifted SGLANG_H3_WINDOW_OVERLAP=0.08
# Regenerate from this windowed Q0, then repeat with Q3 and that FC2 allowlist.
# Repeat windowed Q0/Q3 with disable-format=1; fused windows only after admission.
```

Check every rank: `precision-rank-*.json` retains actual load-time format/shape
and per-channel scales. `H3 W8A8 consumer ... receipts` adds per-request successful
`npu_quant_matmul` counts and the format sampled at first consumption (`29` NZ,
`2` ND, `null` if never consumed). Existing `H3 W8A8 producer ... dispatches`
must be nonzero for a claimed fused case. Format sampling occurs once per layer
per logged request, without synchronization. Reject an NZ claim on ND receipts;
compare same-source Q0/Q3 complete AV, TP behavior, quality/seams and client E2E.
Receipts cover eager execution; compiled paths bypass these Python counters.

P1: window plans, RoPE slices, ramps and indices are already request-owned and
prepared outside denoising steps in this base. No additional copy/sync removal
was justified by the supplied evidence. No optional sparse prototype was added.
