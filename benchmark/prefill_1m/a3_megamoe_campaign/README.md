# GLM-5.2 A3 MegaMoE ablations

Use the existing `tbay-sglang-stable-a3` container with torch_npu 2.13 and CANN 9.2.0. The launcher overlays this checkout through `PYTHONPATH`. Use the same Eco-Tech GLM-5.2 W4A8 checkpoint for all arms. The benchmark client uses its original AISBench installation, dataset and tokenizer. Match the `PORT` environment variable and AISBench `config.py`.

```bash
bash benchmark/prefill_1m/a3_megamoe_campaign/launch.sh server base "$MODEL_PATH" 2>&1 | tee base-server.log
# In the AISBench shell, after the server is ready.
bash benchmark/prefill_1m/a3_megamoe_campaign/launch.sh bench "$AIS_DIR" 2>&1 | tee base-bench.log
```

The measured run uses 16 clients, nominal 1M input, 99% shared prefix, seed 4, and one output token. Keep the warmup prefix, cache flush, client environment and server limits identical. Use a fresh server per arm. Profile separately. The historical E125 figure was 20.223 s mean TTFT, including scheduler queueing.

| Arm | Change from `base` | Activation evidence |
|---|---|---|
| `residual` | Keeps the residual and FFN result on their source rank between eligible sparse layers. Exchanges projected QKV and indexer keys in place of the wider hidden activation. | `carrying local residuals`, collective shapes, rank ownership |
| `prefetch-o` | Enqueues O-weight gather before same-layer QKV on a dedicated stream. | `prefetching the O weight`, events and stream overlap |
| `resident-o` | Replicates the first four eligible O weights before KV-pool sizing. Other eligible layers stream their O weights. | Startup memory and absence of O-weight gather for selected layers |
| `reduce-scatter-o` | Uses the native BF16 O matmul plus reduce-scatter on restored TP heads. The streaming O comparison keeps the output local while avoiding head restoration. | `using fused O matmul and reduce-scatter` |
| `chunks-4` | Uses four packed DCP gather chunks in place of eight. | HCCL launch count and packed remap parity |
| `interleave-kv` | Interleaves latent and RoPE collectives by chunk and puts the current KV-tail write after the next prefix issue. | HCCL order, stream dependencies and slot lifetimes |
| `default-pg` | Uses default HCCL group priority in place of the existing DCP-specific boost. | HCCL process-group options and overlap |
| `metadata` | Reuses eager query/KV lengths, padded prefix read IDs and routing padding masks. | One build per forward and fewer arange/cast/padding kernels |
| `paired-kv-write` | Compacts owned KV slots once, then uses the paired PA scatter for split BF16 MLA caches. | One index compaction per forward and paired scatter per layer |
| `reuse-int8-q` | Reuses the dynamic INT8 Q-LoRA operand for attention Q_B and indexer Q_B when both consumers have the same ModelSlim INT8 contract. | `sharing the INT8 Q-LoRA operand` and quant launch count |
| `overlap-shared` | Launches the replicated shared expert before routing on a dedicated stream. | `overlapping the replicated shared expert`, event wait and scaling parity |
| `shared-swiglu` | Emits the shared down-projection INT8 operand with fused SwiGLU. | `fusing shared SwiGLU and INT8 quantization`, operand and output parity |
| `dense-norm` | Completes the attention sum and fuses add/RMSNorm/INT8 quant for a dense INT8 gate-up consumer. | `fusing dense residual norm and INT8 quantization`, residual and output parity |

The launcher prints the source SHA and feature flags. The new options default off in the runtime. Arm comparisons use `base` on this branch, with the previous narrow DSA and local-projection candidates enabled. Choose a combined arm after paired validation. Prefetched, resident and fused reduce-scatter O are alternative modes for a given layer.

## Correctness and capability checks

- Start with eager short and long prefill. Check prefix reuse, single and multi-request inputs, 26 real tokens over 32 padded rows, empty source ranks, subsequent decode, and two consecutive batches with the same shape and different lengths.
- Check per-rank token order, local versus global KV slots, exact top-k IDs, dispatch weights, residual updates, and output logits before timing. The native INT8 fusions change arithmetic scheduling, so compare quantized values and scales as well as logits. Qualify with the existing 64-question replay and repeat matched TTFT.
- The local residual variant requires eligible consecutive GLM DSA sparse layers, matching attention-TP and EP rank order, plain eager extend, PP1, and no auxiliary capture or speculative batch. It preserves the projection and KV collects needed by the selected path. The final FFN uses the normal exit.
- The compact scatter intentionally performs one dynamic index selection per forward. Compare its host wait and per-layer KV costs against the two original scatter operations. The resident arm trades KV capacity for weight memory and requires restarting to update weights. Async prefetch falls back under HCCL blocking wait.
- Keep the mode-3 router input in BF16 and preserve its existing FP32 gate arithmetic. Mode 3 owns routed quantization, dispatch and combine. DeepEP group-list and expert-ID remapping, plus TP-specific fused GMM and dequant SwiGLU, use different interfaces.
- Existing MLA prolog and KV RMSNorm/RoPE wrappers remain available on their original paths. The gathered prefill needs transformed K/RoPE for the full current chunk and writes owner-local paged slots. The v2 KV RMSNorm/RoPE wrapper in the pinned op-plugin names 950 support. No full-chunk fusion is enabled for the DCP path.
- Verify the actual symbols and traces on the installed runtime. A collective that fails after dispatch must surface the error on that arm so all ranks retain identical collective order.

## Source references

- Packed DCP scheduling and TP residual layout. [SGLang #52616](https://github.com/sgl-project/sglang/pull/52616) · [SGLang #51854](https://github.com/sgl-project/sglang/pull/51854) · [PR6](https://github.com/TamirBaydasov/sglang/pull/6) · [PR12](https://github.com/TamirBaydasov/sglang/pull/12)
- Per-forward lengths and typed metadata. [SGLang #49117](https://github.com/sgl-project/sglang/pull/49117) · [Gemma4 performance](https://github.com/OrangeRedeng/sglang/tree/gemma_fix_and_perf_impr) · [Gemma4 MTP](https://github.com/OrangeRedeng/sglang/tree/gemma4-mtp-pr)
- TP/DeepEP and kernel contract comparisons. [#44525](https://github.com/sgl-project/sglang/pull/44525) · [#26408](https://github.com/sgl-project/sglang/pull/26408) · [#44483](https://github.com/sgl-project/sglang/pull/44483) · [#53727](https://github.com/sgl-project/sglang/pull/53727) · [#55776](https://github.com/sgl-project/sglang/pull/55776) · [Kernel #882](https://github.com/sgl-project/sgl-kernel-npu/pull/882) · [Kernel #513](https://github.com/sgl-project/sgl-kernel-npu/pull/513) · [PR11](https://github.com/TamirBaydasov/sglang/pull/11)
- Vendor ABI and A3 constraints. [torch_npu 2.13 source](https://github.com/Ascend/pytorch/tree/v2.13.0-26.2.0) · [Pinned op-plugin operator schemas](https://github.com/Ascend/op-plugin/blob/99398cfb12724baaf18731d0c6a5833daecb59e7/op_plugin/config/op_plugin_functions.yaml)
