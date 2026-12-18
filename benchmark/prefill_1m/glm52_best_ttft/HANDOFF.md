# GLM-5.2 1M Ascend TTFT — Research Handoff v2

**Audit date:** 2026-12-18
**Target:** GLM-5.2 1M shared-prefix prefill; A3 first, A5 follow-up
**Research branch:** `research/glm52-1m-best-ttft`
**Recommended base:** `OrangeRedeng/sglang:integration/ascend-rank-local`
**Upstream `main` reference:** `25f3a2c048b130985f2c90342fcb4c61f66a224f`
**Status:** analysis/handoff; the only source change on this branch is the DCP
reserve port described in "Status on this branch".

**Implementation constraint:** no new custom kernels in v1 and no AscendC.
Prefer existing PyTorch/torch_npu operators and runtime primitives. If a custom
kernel later proves necessary, Triton or TileLang are the only acceptable
directions for investigation.

## Status on this branch (2026-12-18)

Recorded so a reader can tell the handoff's plan from what has been done.
Reconcile with §0 item 7: the `dcp_memory.py` exception named there is now
closed on this branch.

| Item | State |
| --- | --- |
| Branch created from `integration/ascend-rank-local` @ `caaf874da3` | done |
| #52616 page-aware DCP gather reserve, its caller, and its test expectations ported | done |
| Separate 1 GiB EP allowance in the caller removed (the ported reserve already includes it) | done |
| Registered-test entry point for `test_ascend_deepgemm.py` (inherited from the #59015 provider) | done |
| 1M AISBench baseline on A3 | not run — needs the device and the original runbook |
| OProjectionPager | **not started** — new kernels are on hold by owner instruction |
| Any A5 work | not started |

No native A3/A5 result exists for this branch. Everything below the rule is
the plan and the source audit, carried unchanged from the handoff.

---

## 0. Decisions and corrections

The main experiment remains a bounded asynchronous **OProjectionPager** for
duplicated full-head `o_proj` weights. Current source inspection adds important
corrections:

1. **The resident-O helper is already wired.** `prepare_a3_resident_o()` is
   called from `DeepseekWeightLoader.post_load_weights()` in
   `python/sglang/srt/models/deepseek_common/deepseek_weight_loader.py`, after
   `prepare_dsa_token_shard_weights()`. Do not add a second call in
   `ModelRunner`.
2. **Resident O is opt-in and normally off.** `SGLANG_NPU_A3_MEGAMOE_RESIDENT_O_LAYERS`
   defaults to `0`. With zero resident layers, `_project_local_dsa_rows()`
   performs a full O-weight `attn_tp_group.all_gather_into_tensor()` in every
   eligible forward. With N>0, only the first N eligible layers avoid that
   per-forward gather.
3. **The current resident-O path requires native `ascend_ops`.**
   `prepare_a3_resident_o()` returns unless `get_moe_a2a_backend().is_ascend_ops()`.
   The historical A3 launch using `--moe-a2a-backend ascend_fuseep --fuseep-mode 3`
   is therefore not a valid O-pager qualification command without an explicit
   compatibility change. Start with native `ascend_ops`; test FuseEP separately.
4. **The DSA token-shard path is eager-prefill only.** `get_dsa_token_shard_plan()`
   refuses prefill graph scope. Disable prefill CUDA graphs for the first
   rank-local O/pager experiments and confirm the "DSA token-shard is ON" log.
5. **Do not assume DCP next-layer prefetch is active with MegaMoE.**
   `_DcpGatherPrefetcher._can_prefetch()` disables it for persistent kernels,
   FuseEP, and `ascend_ops` when the selected config uses the fused operator.
   Packed DCP read/chunking may still be active while next-layer gather prefetch
   is not.
6. **The integration branch is not merge-ready.** Against upstream `main` at
   `25f3a2c...`, `integration/ascend-rank-local` is 32 commits ahead and 33
   behind, with 49 changed files. Use it as a frozen research integration
   snapshot; extract focused PRs later.
7. **Several PR implementations are already present in the integration branch.**
   Do not cherry-pick MXFP4 indexer, packed DCP gather, or the DeepGEMM provider
   into it again. One exception: the branch's `dcp_memory.py` is older than the
   latest #52616 head and misses page-size-aware reserve accounting and 1 GiB
   native-EP headroom.
8. **Do not restart broad HCCL timeout debugging.** Remaining HCCL work is
   narrow: support the exact MXFP4 weight/scale/layout contract in the relevant
   ReduceScatter path. Keep it separate from the BF16 O pager.

**Target claim:** zero *per-forward O-weight HCCL AllGather* in the pager path.
This does not remove DSA query A2A, DCP KV gathers, or EP dispatch/combine.

## Implementation boundary — must follow

This work is **not** a request to develop Ascend kernels.

- **Do not implement AscendC kernels.** This is an explicit constraint.
- **Do not make custom kernel development part of the O pager.** First use
  existing PyTorch/torch_npu operators, HCCL collectives, tensor copies,
  streams, events, and allocator/runtime facilities.
- If profiling later demonstrates that a custom kernel is genuinely necessary,
  investigate **Triton or TileLang only**, and only after checking current Ascend
  backend support, correctness, maintainability, and measurable benefit.
- Any Triton/TileLang kernel must be a separate optional follow-up with its own
  benchmark and parity evidence. It must not block the runtime-only O pager.
- If runtime APIs cannot provide safe asynchronous transfer or slot-lifetime
  semantics, report the blocker and alternatives. Do not silently fall back to
  writing AscendC.

The immediate optimization target is **communication elimination and transfer
scheduling**, not faster matrix-multiplication kernels.

## 1. Current source path

### 1.1 Load-time preparation

The actual call path is in
`python/sglang/srt/models/deepseek_common/deepseek_weight_loader.py`, inside
`post_load_weights()`:

1. Split `kv_b_proj` into `w_kc` and `w_vc`.
2. If narrow DSA is enabled, call `prepare_dsa_token_shard_weights(self_attn)`.
3. After processing eligible layers, when the local-row and
   stream-local-projection flags are enabled, call
   `agree_a3_rank_local_eligibility(self.model)`.
4. If all ranks agree, call
   `prepare_a3_resident_o(model, SGLANG_NPU_A3_MEGAMOE_RESIDENT_O_LAYERS)`.

This is the correct lifecycle point: model weights are loaded, full K/V
projections exist, and resident O allocations happen before normal KV-pool
sizing. Extend this hook; do not add another ModelRunner hook.

### 1.2 O-weight behavior

In `python/sglang/srt/hardware_backend/npu/modules/deepseek_v2_attention_mla_npu.py`:

- `a3_local_output_weight()` admits only NPU BF16 ND `o_proj`, unquantized, no
  bias, expected local-head shape, and BF16 `w_vc`.
- `prepare_a3_resident_o()` gathers the first N eligible O weights and stores
  them as `attention._a3_resident_o`.
- `_project_local_dsa_rows()` uses `_a3_resident_o` if present. Otherwise it
  allocates a full O tensor and executes `attn_tp_group.all_gather_into_tensor()`
  during the forward.

This is **partial residency, not paging**. There is no O host store, eviction,
O H2D transfer, or O next-layer prefetch yet.

### 1.3 Feature gates

The rank-local path requires:

- `SGLANG_NPU_ENABLE_DSA_TOKEN_SHARD_NARROW_A2A=1`
- `SGLANG_NPU_A3_MEGAMOE_LOCAL_ROWS=1`
- `SGLANG_NPU_A3_MEGAMOE_STREAM_LOCAL_PROJECTION=1`
- `SGLANG_NPU_A3_MEGAMOE_RESIDENT_O_LAYERS > 0` to avoid O AllGather for the
  first N eligible layers
- native `ascend_ops` for `prepare_a3_resident_o()`
- supported TP/EP/DCP topology and rank agreement
- eager prefill; prefill graph scope is rejected

The first three flags and resident count default off/zero. Every benchmark must
log effective values and prove that the path engaged.

### 1.4 K/V replicas

`prepare_dsa_token_shard_weights()` in
`python/sglang/srt/layers/attention/dsa/dsa_token_shard.py` already AllGathers
full-head `w_kc_full` and `w_vc_full` once at load for every eligible layer.
These are not per-forward collectives.

Separately, `ModelRunner._prepare_replicated_q_proj()` may create `w_kc_qrep` /
`w_vc_qrep` under `--dcp-replicate-q-proj`. Measure whether both mechanisms can
be active together and allocate duplicate full K/V tensors. Only alias/reuse
after proving identical rank order, shape, dtype, layout, lifetime, and
ownership. Do not page K/V before measuring.

## 2. Communication inventory

| Operation | Frequency | O-pager effect |
| --- | --- | --- |
| Rank-local eligibility digest AllGather | Once at load | No change |
| Full-head K/V weight AllGather | Once at load, per eligible layer | No change |
| Full O AllGather for resident layers | Once at load, first N layers | Replace/extend with one-time host materialization |
| Full O AllGather for nonresident layers | Every forward, every nonresident eligible layer | **Remove from steady-state forward** |
| Narrow DSA query A2A | Per eligible extend | Remains |
| DCP prefix-KV gather | Per eligible layer/extend | Remains |
| EP dispatch/combine | Per forward | Remains |

Do not describe the result as "no communication at all." The target is zero
per-forward O-weight HCCL AllGather.

## 3. Paged Experts — what to reuse

- **#51878:** Ascend eager Paged Experts baseline, BF16 ND, single-NPU. Useful
  for host store and bounded NPU residency; not proof of TP16/DCP16 correctness.
- **#58738:** next-layer prefetch implementation. Open, currently not mergeable.
  Head `71236956df2cc51e60d2e8b31dac4c8e931f4f8a`, branch `ascend/paged-moe-1427`.
  Adds pinned host weights, bounded HBM slots, staging slots, async H2D,
  per-slot events, safe slot rotation/promotion, and prefetch metrics.
- Reported single-A3 TP=1 eager results: throughput +6.6–6.8%; exposed wait
  −13.5 to −13.9%; prefetch accuracy 89.97%; H2D +2.16%; D2D 0.
- These are design references, not evidence of TP16/DCP16 O-pager performance.
- **#57951:** earlier prefetch design regressed decode ITL by 5.1–7.9% and total
  time by 4.8–6.8%. Do not copy it or assume more prefetch is better.
- **#55346 / #55217:** graph and quantized Paged Experts directions; later
  references only.

Reuse the transfer/lifetime patterns from `paged_method.py`, `paged_plan.py`,
and `paged_transfer.py`. Do not copy the MoE-specific gate predictor: O layer
order is deterministic.

## 4. OProjectionPager design

### 4.1 v1 scope

- A3 native `ascend_ops`, existing rank-local DSA path.
- BF16 ND, unquantized, bias-free O only.
- Eager prefill only; no graph claim.
- Keep the current AllGather fallback.
- MXFP4 O and ReduceScatter support are separate follow-ups.

### 4.2 One-time host materialization

Build the eligible O-layer list from the same rank-agreement and eligibility
checks as the existing resident path. For every eligible layer, in identical
order on all `attn_tp_group` ranks:

1. Reuse one temporary full O NPU buffer.
2. AllGather that layer's O shard once.
3. Copy the full tensor into a host backing store.
4. Reuse the temporary NPU buffer for the next layer.

This adds one-time startup collectives but removes per-forward O collectives.
Report startup gather time separately from serving TTFT.

Host-store policy:

- Compute total bytes from actual loaded tensor shapes/dtypes.
- Support pinned host storage when it fits a configured pinned-memory budget.
- If pinning the full store is too expensive, use pageable backing storage plus
  a small pinned staging tier and measure the host-copy cost.
- Do not pin an unbounded amount of memory on every TP rank.
- Record host RSS, pinned bytes, memlock limit, and load-time peak.

### 4.3 Bounded NPU residency

- K demand slots plus 1–2 staging slots.
- Budget by bytes, not a fixed layer count.
- Keep `layer_id -> slot`, slot owner/generation, `ready_event`, and
  `last_use_event`.
- Never overwrite a slot before its last compute-stream use completes.
- Prefer slot-role rotation/promotion over D2D copies.
- Support all-resident mode if the full O set fits.
- Add a byte cap such as `SGLANG_NPU_A3_MEGAMOE_O_CACHE_MB`; derive K from
  actual tensor bytes.

### 4.4 Deterministic prefetch

- Build `next_eligible_o_layer[layer_id]`; do not assume the next eligible layer
  is `layer_id + 1`.
- After the current layer's `self_attn` returns, enqueue the next O H2D
  transfer before residual/RMSNorm/FFN. The current FFN/MoE is the main compute
  window.
- Use a dedicated transfer stream and per-slot events.
- The next layer waits on its specific slot-ready event.
- Demand loads take priority; cancel/replace stale speculative prefetch.
- Do not poll `event.query()` on the host hot path.
- Track useful/useless prefetch and exposed wait.

### 4.5 Integration points

1. Extend `prepare_a3_resident_o()` from the existing
   `deepseek_weight_loader.py` call site.
2. Keep eligibility in `a3_local_output_weight()`.
3. Replace/extend `_a3_resident_o` with a pager handle.
4. Replace the nonresident AllGather branch in `_project_local_dsa_rows()` with
   a pager demand lookup.
5. Add prefetch in `DeepseekV2DecoderLayer.forward()` after attention returns
   and before residual/FFN.
6. Preserve the all-rank eligibility check and deterministic layer order.
7. Preserve online-weight-update safety: initially reject updates while the
   pager is active, or implement explicit cache invalidation/rebuild.

### 4.6 Memory accounting

Allocate resident/staging slots during the existing post-load preparation,
before KV-pool sizing. The allocator should then observe the real HBM use. If
allocation is deferred, reserve the exact bytes in the KV-pool sizing path. Do
not double-count already allocated O slots as synthetic reserve.

### 4.7 MXFP4 is not v1

Current `a3_local_output_weight()` rejects quantized O. Do not silently
dequantize MXFP4 to BF16. A future implementation must preserve packed bytes,
scale layout/granularity, padding/alignment, ACL format, and exact kernel
semantics. The remaining ReduceScatter task must support the actual MXFP4
weight/scale contract, not infer support from BF16/MXFP8 or a separate W4A4 MoE
PR.

## 5. Other optimization opportunities

### P1 — duplicated K/V replicas

Measure `w_kc_full`/`w_vc_full` against `w_kc_qrep`/`w_vc_qrep`. Reuse only if
rank order, layout, dtype, and lifetime are identical.

### P1 — DCP gather prefetch under MegaMoE

`_DcpGatherPrefetcher._can_prefetch()` disables overlap for persistent kernels,
FuseEP, and fused `ascend_ops`. Add a metric for the effective gate. Relax it
only after native HCCL overlap stress and correctness tests.

### P2 — generic projection residency

After O paging is proven, consider shared projection-weight residency
primitives. Keep v1 O-only; do not build a broad abstraction before there are
two validated consumers.

### P2 — K/V paging

Only if profiling shows their already-resident full replicas are a material HBM
constraint and H2D can be hidden.

### P3 — A5 / quantized O

Port only after A3 parity and TTFT gains. A5 DeepGEMM and MXFP4 need separate
provider/format support.

## 6. DCP prerequisite from current #52616

The `integration/ascend-rank-local` `dcp_memory.py` was older than the latest
#52616 head. The current `runtime_gather_reserve_bytes()` implementation adds:

- `page_size=128`-aware padding and page-cycle-aligned local row accounting;
- 1 GiB native EP non-Torch headroom when `moe_ep_size > 1`.

The latest #52616 NPU CI has one attributable unit-test failure:
`test_dcp_gather_is_cleared_after_use` uses a `SimpleNamespace` without
`extend_gather_plan`, while the new code reads that field. Fix the fixture to set
`extend_gather_plan=None`, or use `getattr` if missing is a supported
compatibility case. The A3 Extra-B jobs passed; the failing Extra-A NPU unit job
is the immediate blocker.

## 7. Branch audit

Audit reference: upstream `main` at `25f3a2c048b130985f2c90342fcb4c61f66a224f`.

| Branch | Ahead / behind current main | Action |
| --- | --- | --- |
| `integration/ascend-all` | 30 / 33 | Broad integration |
| `integration/ascend-common` | 17 / 33 | Common subset |
| `integration/ascend-native` | 26 / 33 | Separate Arch22/native path |
| `integration/ascend-rank-local` | 32 / 33 | **Preferred research base**; two commits beyond `ascend-all` |
| `integration/ascend-deepgemm` | 24 / 33 | Diverged: 4 unique commits, 12 behind rank-local; do not merge wholesale |
| `feature/ascend-indexer-independent-kv` | 4 / 33 | `dsa_npu_indexer.py` is already identical to rank-local |
| `feature/ascend-packed-dcp` | 2 / 33 | `dcp_extend_gather.py` identical; `dcp_memory.py` is stale |
| `feature/ascend-deepgemm-megamoe` | 2 / 23 | DeepGEMM provider files already identical to rank-local and #59015 |
| `glm52-a3-megamoe-optimizations` | 1 / 23 | `dsa_token_shard.py` is present in rank-local; rank-local adds local O/residual/FFN |
| `research/a3-megamoe-campaign` | 45 / 821 | Historical `prefetch-o`, `resident-o`, `reduce-scatter-o`; reference only |
| `megamoe-a5-full-deepgemm` | 2 / 108 | Stale; reference only |

Do not duplicate these dependencies:

- #42599 MXFP4 Indexer + independent KV;
- #52616 packed DCP read/gather prefetch;
- #56741 narrow DSA query + local V;
- #48909 A3 mixed-phase MegaMoE correctness;
- #48923 A5 native W4A4;
- #59015 A5 DeepGEMM MegaMoE.

The integration branch already contains portions of these implementations.
Compare file blobs/commits before copying.

## 8. Open PR / CI snapshot

Snapshot as of 2026-12-18:

| PR | State / head | Current finding |
| --- | --- | --- |
| #48909 | Open, non-draft, mergeable; `afa8d071...` | Listed CI, including NPU, passed. Native A3 parity, graph capture/replay, and loader validation still pending. Base `a970386c...` is 22 commits behind current main. |
| #48923 | Open draft, mergeable; `4372e059...` | Listed CI passed. Native A5 W4A4 load/compensation/activation parity, graph, workspace, and performance still pending. Base is 22 commits behind current main. |
| #56741 | Open draft, mergeable; `667dc801...` | Lint/AMD passed; no NPU workflow for this head. Native local O/residual/FFN/routing-padding validation pending. Base is 22 commits behind current main. |
| #52616 | Open, non-draft, mergeable; `19389c1c...` | NPU Extra-A unit fails on missing `extend_gather_plan` in test fixture; A3 Extra-B jobs passed. Port current DCP memory reserve. Base is 2 commits behind current main. |
| #42599 | Open, non-draft, mergeable; `4ce21334...` | Keep independent KV/indexer separate. Review comments addressed by `8151a667...` and `890bf79d...`. Lint fails (isort/ruff/import-re-export). NPU/AMD fail before test collection with `NameError: register_kernel` from `sglang/kernels/ops/layernorm/__init__.py`; CI health check reports no root-cause failure. Latest comment asks for lint fix. |
| #59015 | Open draft, mergeable; `364875ab...` | NPU and other listed suites passed. Lint fails because `test/registered/unit/layers/moe/test_ascend_deepgemm.py` defines test cases but does not call `unittest.main()`/`pytest.main()` in `__main__`. Provider files already match rank-local integration. |
| #44525 | Open draft, not mergeable | 4,251 additions / 204 deletions; do not merge wholesale. Split focused changes. |
| #44483 | Open draft, not mergeable | HCCL startup sizing; separate infrastructure task, not current O TTFT blocker. |

PR handling order:

1. Fix #52616 fixture and port DCP memory reserve.
2. Fix #59015 registered-test entry point.
3. Fix #42599 lint; separately reproduce `register_kernel` import failure outside CI.
4. Rebase #48909, #48923, #56741 onto current main when preparing merge-ready PRs.
5. Keep #44525 out of the research branch.

## 9. 1M workload and launch constraints

Preserve the established AISBench workload:

```bash
python3 aisbench_test.py \
  --input_len 1000000 \
  --output_len 1 \
  --data_num 16 \
  --concurrency 16 \
  --request_rate 0 \
  --dataset_type prefix_cache \
  --repeat_rate 0.99 \
  --prefix_test
```

Known A3 anchors from the previous runbook:

- 16 A3 NPUs, CANN 9.2;
- model path `/home/weights/Eco-Tech/GLM-5.2-w4a8`;
- TP=16, EP=16, DCP=16;
- context 1,048,576; page size 128;
- chunked prefill 32,768; max prefill 16,384; max total tokens 63,488;
- port 30115.

**Launch correction:** the old runbook used `ascend_fuseep` / FuseEP mode 3.
The current resident-O helper requires `ascend_ops`. Build the research launch
from the current native `ascend_ops` path and disable prefill CUDA graphs for the
first rank-local O-pager run. Do not copy the old FuseEP command and assume O
residency engaged. Revalidate the full server command against the current
branch; do not invent missing flags.

## 10. Experiment matrix and acceptance

Run independently before combining:

1. Baseline, rank-local DSA disabled.
2. Narrow-query/local-V/local-rows with resident O=0 (per-forward O AllGather
   baseline).
3. Existing resident O N=1/2/4/8.
4. OProjectionPager with byte budgets equivalent to 2/4/8 full O weights and
   1/2 staging slots.
5. All-resident O if HBM permits.
6. Existing `reduce-scatter-o` as a separate communication alternative.
7. DCP packed read/chunking and actual prefetch gate on/off.
8. A5 DeepGEMM separately after A3.

For every paired run, hold checkpoint/hash, quantization, CANN/driver/torch_npu,
SGLang/provider revisions, TP/EP/DCP, prompt bytes, output length, concurrency,
prefix-cache state, and warmup constant.

Record TTFT p50/p90/p99, TPOT/ITL, throughput, O AllGather startup vs serving
bytes, DCP/EP collectives separately, H2D bytes, prefetch hits/misses/useless
prefetch, exposed wait, cache occupancy/evictions, HBM/KV capacity, host
RSS/pinned bytes, and token/logprob parity. Use at least three paired/interleaved
rounds. Report A3 and A5 separately.

Acceptance:

- exact token/logprob parity;
- zero per-forward O-weight HCCL AllGather in pager mode;
- identical eligible layer/slot schedule across ranks;
- no slot reuse before last-use event;
- no memory overcommit or KV-capacity regression;
- prefetch reduces exposed wait without increasing total transfer/queueing cost;
- TTFT p50/p90 improve without material p99/TPOT regression;
- eager-only limitation is explicit until graph safety is proven.

## 11. Execution order

### Phase 0 — reproducible baseline

1. Read `.agents/skills` for architecture, style, Ascend/NPU tests, DCP/DSA,
   MoE, benchmark, and CI reporting.
2. Create research branch from current `integration/ascend-rank-local` tip;
   record `git rev-parse HEAD`.
3. Port #52616 current DCP memory reserve and fix its fixture.
4. Run 1M AISBench with native `ascend_ops`, eager prefill, and all rank-local
   flags.
5. Confirm logs show rank agreement, DSA token-shard engagement, and resident O
   count.
6. Instrument per-forward O AllGather count/bytes.

### Phase 1 — BF16 O pager

1. Add eligible-layer metadata and byte accounting.
2. Build bounded host store and one reusable NPU materialization buffer.
3. Allocate resident/staging slots before KV-pool sizing.
4. Implement async transfer, events, safe eviction, deterministic lookahead.
5. Wire prefetch after attention and before FFN.
6. Keep AllGather fallback; add telemetry and startup logs.

### Phase 2 — correctness

Unit tests for accounting, mapping, eviction, event lifetime, cancellation, and
rank agreement; NPU tests for async H2D and stream/event ordering; parity tests;
unsupported-format fallback; online-update invalidation/rejection.

### Phase 3 — performance

Sweep cache bytes and lookahead depth 1 then 2; compare pinned-all-store vs
pageable+staging; audit K/V duplicate replicas; re-evaluate DCP overlap; port to
A5/MXFP4 only after A3 results.

## 12. Branch creation

The GitHub integration cannot create refs: `create_branch` returned HTTP 403
(`Resource not accessible by integration`). The branch is therefore created
locally and pushed from the fork clone:

```bash
git remote -v
git fetch origin
git switch -c research/glm52-1m-best-ttft origin/integration/ascend-rank-local
git rev-parse HEAD
mkdir -p benchmark/prefill_1m/glm52_best_ttft
cp /path/to/GLM52_1M_Ascend_TTFT_Handoff_v2.md \
  benchmark/prefill_1m/glm52_best_ttft/HANDOFF.md
git add benchmark/prefill_1m/glm52_best_ttft/HANDOFF.md
git commit -m "research: add GLM-5.2 1M TTFT handoff"
```

Do not rebase the research branch onto upstream main before the first
reproducible experiment. Keep the integration snapshot stable; extract focused
changes for upstream PRs after A3 results are known.
