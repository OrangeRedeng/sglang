# MiniMax-H3 on Ascend NPU: Experimental Results and Research Outlook

**Period:** 26–30 November 2026 · **Status:** Phase 7 complete; Phase 8 prepared for hardware validation (benchmark launcher corrected).

**Objective:** generate a complete 15-second video with audio in ≤15 seconds on 8×Ascend A5. The primary metric is client end-to-end (E2E) latency, rather than cumulative server compute time or time to first chunk. A3 is the main development platform.

## 1. Executive summary: measured improvements

| Result | Baseline | Optimized | Effect |
|---|---:|---:|---:|
| A3, 16 NPUs: final W3, overlap 0.15 | 43.79 s | **27.36 s** | **1.60×; −37.5% latency** |
| A3, 16 NPUs: fastest W3, overlap 0.05 | 43.79 s | **25.84 s** | 1.69×; −41.0% |
| Phase 6 → Phase 7: improved windowing stack | 32.29 s | 27.36 s | −15.3% |
| A3, 8 NPUs: initial 3 RGB chunks | 78.79 s | 68.25 s | 1.15×; −13.4% |
| A3, 16 NPUs: online AdaLN (Phase 5.1) | 43.81 s | 42.30 s | −3.4%; lower HBM usage |
| A5: historical quantized sparse attention | 38.00 s | 28.33 s | 1.34×; insufficient quality |

The main result is **step-major temporal windowing**, rather than sequential RGB chunk generation. The stable Phase 7 candidate achieved a median of 27.36 s, a mean of 27.39 s and a maximum of 27.55 s over ten requests. The fastest configuration, 25.84 s, is the median of three requests; its quality and stability have not been established to the same extent. Quality evaluation is still required for overlap 0.15 as well.

Phase 7 workload: FlashGen4 + LightVAE12, offline-merged checkpoint, 1344×768, 362 frames at 24 FPS (15.083 s), complete audio, four steps, rungs 1000/700/400/150, video/audio shifts 12/3, seed 1101, 16×A3 with TP2/SP8, Ulysses8/Ring1 and padded Laser attention heads. Speedups from historical campaigns must not be added together: checkpoints, topology, pipelines and metric definitions may differ.

**Pinned revisions:** [Phase 6 / 04e3fbec96](https://github.com/OrangeRedeng/sglang/commit/04e3fbec96f51a838f150e02e938ed2000635580), [Phase 7 runtime / 1900c266e](https://github.com/OrangeRedeng/sglang/commit/1900c266e1cc44318d7548498ef9413f9d339d6d), [Phase 7 final / f67ecf766](https://github.com/OrangeRedeng/sglang/commit/f67ecf766b7a6daf79e5a88e9ad2fe67cd99bb1c). [Phase 6 integration](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-final-integration) · [Phase 7 runtime](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-phase7-runtime) · [Phase 7 final fixes](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-phase7-final-fixes).

The branch links below were checked against the GitHub branch listing. They point to relevant implementations, not independent verification of server-side measurements. Historical results are associated with thematic branches where an exact execution commit is unavailable.

## 2. Optimizations with measured benefits

### 2.1. Initial chunked-generation runs

**Code and research branches:** [Original real-time research](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-ascend-realtime-research), [R01 merged baseline](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-r01-merged-baseline), [P06 continuation](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-p06-continuation), [H05 native windowing](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-h05-native-windowing).

The initial hypothesis was to split long videos into segments to reduce quadratic attention cost. The first experiments used native continuation: T2VA for the first chunk and FL2VA for subsequent chunks, conditioned on RGB boundary frames. Each chunk completes all denoising steps and is decoded separately.

| Early configuration | Client E2E, s | Server, s | Peak HBM, MB | RTF |
|---|---:|---:|---:|---:|
| 8×A3 B0, native | 77.88 / **78.79** / 82.23 | — | — | — |
| 8×A3, 3 chunks | 68.25 | 50.87 | 44,772 | 4.52 |
| 16×A3, L16 Turbo, 8 steps | 85.30 / 89.28 / 83.53 | 83.48 | 55,140 | — |
| Turbo FA B0, 8 steps (historical control) | 123.89 | — | — | — |
| 16×A3, merged FlashGen4, native | ≈43.90* | 43.77 | 52,228 | — |
| 16×A3, FlashGen4, 3 chunks | 45.60 | 29.62 | 43,366 | 3.02 |
| 16×A3, FlashGen4, 6 chunks | 65.53 | 41.54 | 42,040 | 4.34 |

*43.90 s is the reconstructed R01/early-campaign client baseline; it is not guaranteed to correspond to the same request as the 43.77 s server result. RTF = client E2E / output duration. Chunked server times are sums across chunks. HBM values retain the original MB units, not GiB. The exact Turbo FA topology could not be recovered. Turbo8 versus FlashGen4 is not a clean step-count ablation because checkpoints and configurations also differ.

On eight NPUs, three chunks reduced client E2E by 10.54 s. On 16 NPUs, three chunks reduced cumulative server time by 14.15 s (−32.3%) and peak HBM by 17.0%, but client E2E was 45.60 s, failing to beat the early native client baseline of approximately 43.90 s. The difference between E2E and server time was 15.98 s for three chunks and 23.99 s for six chunks. This is aggregate time outside the recorded server interval, not a measurement of any single operator.

**Conclusion:** chunking is useful for limiting attention length and memory consumption, but repeated decoding, boundary-frame handling, requests and file assembly constrain its E2E benefit. Six chunks were too expensive. These observations motivated step-major windowing and latent continuation without intermediate AV decoding and encoding.

### 2.2. Windowing: from initial prototypes to Phase 7

**Code and research branches:** [Global-local windowing](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-global-local-windowing), [R03 seam windowing](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-r03-seam-windowing), [H05 native windowing](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-h05-native-windowing), [Phase 7 final fixes](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-phase7-final-fixes).

In step-major windowing, all windows are extracted from one global AV latent state at the same noise level. Their predictions are blended in overlap regions, followed by one global scheduler update. W3/LLLL performs 12 DiT forwards but only four global updates and one final AV decode. Absolute RoPE positions are preserved. Shifted seams move window boundaries between denoising steps to mitigate boundary artifacts.

| Campaign / policy | Client E2E, s | Comment |
|---|---:|---|
| Phase 3 B0 | 43.71 | Control |
| Phase 3 LLLL fixed | 34.44 | First substantial improvement, −21.2% |
| Phase 3 LLLL shifted | 36.06 | Slower than fixed in this series |
| Phase 3 GLLL shifted | 36.73 | One global step |
| Phase 3 context / adaptive / fixed (separate series) | 37.37 / 37.67 / 38.08 | Did not outperform LLLL fixed |
| Phase 5.1 B0 | 43.81 | New-series control |
| Phase 5.1 GLLL / LLLL shifted | 37.12 / 34.59 | −15.3% / −21.0% |
| Phase 6 C1-FINAL | 32.29 | 5 runs; mean 32.30; max 32.46 |

**Phase 7 final series (16×A3):**

| Policy | Overlap | Median E2E, s | N |
|---|---:|---:|---:|
| Native B0 | — | 43.79 | 3 |
| W2 shifted | 0.08 | 32.42 | 3 |
| W2 shifted | 0.05 | 30.90 | 3 |
| W3 GLLL shifted | 0.08 | 30.18 | 3 |
| W3 LLLL fixed | 0.08 | 26.45 | 3 |
| W3 LLLL shifted | 0.05 | **25.84** | 3 |
| W3 LLLL shifted | 0.08 | 26.55 | 5 |
| W3 LLLL shifted | 0.15 | **27.36** | 10 |
| W3 LLLL shifted | 0.20 | 28.32 | 3 |
| W3 LLLL shifted | 0.25 | 29.39 | 3 |

G denotes a full global forward; L denotes local window forwards. W2/W3 denotes the number of windows. For W3, overlap is defined relative to the nominal window length. In Phase 7, W3 is preferable to W2 in terms of latency. Increasing overlap from 0.08 to 0.15 costs approximately 0.81 s. The 0.15 candidate was selected for quality evaluation, not because its quality had already been established. Seam artifacts were reported for W2 at overlap 0.05; this cannot be generalized to all W3 configurations. The first global step increases latency but may improve global consistency.

### 2.3. AdaLN and DiT/output pipeline improvements

**Code and research branches:** [P05 AdaLN](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-p05-adaln), [R04 dispatch/memory](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-r04-dispatch-memory), [P01 runtime](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-p01-r04-runtime), [R05 operator/overlap port](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-r05-53105-port-overlap), [P03 output overlap](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-p03-output-overlap), [P04 residency](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-p04-residency), [P10 integration](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-p10-integration).

| Experiment | Baseline → result | Effect / limitation |
|---|---|---|
| Online AdaLN, Phase 5.1 | 43.81 → 42.30 s; HBM 52,014 MB | −3.4%; byte-exact parity against the branch reference was reported; −17.1% HBM |
| Online AdaLN, separate Phase 6 series | HBM 52.5 → 42.4 GB | −10.1 GB; standalone online latency 44.30 s (3 runs) |
| A1, Phase 6 (no windowing approximation) | 44.06 → 42.21 s | −4.2%; mean 42.48; max 43.21 |
| C1-FINAL, Phase 6 | 44.06 → 32.29 s | −26.7%; LLLL shifted + engineering improvements |

A1 combined online AdaLN and a streamlined output pipeline. The recovered discussions estimated output savings at 1.5–2 s, but no complete standalone matched ablation is available. Online AdaLN latency effects vary across series; the more robust result is reduced memory usage.

The integrated stack includes RoPE and RMSNorm/AddRMSNorm optimization, QKV packing, fused modulation, direct Laser postprocessing, Ulysses head pipeline groups=2, window workspace reuse, optimized NPU frame transfer, removal of redundant synchronization during constant creation and between DiT/decode, and removal of unnecessary normalization in the fallback path. Individual speedups have not been isolated and must not be added to the measured C1 benefit.

FlashGen4 and LightVAE12 are already included in the current baseline. Lighter checkpoints/decoders and offline merging are useful, but clean matched figures for each individual change are unavailable in the recovered materials. Their benefits must not be counted again in the Phase 7 speedup.

### 2.4. Topology and scaling

**Code and research branches:** [H06 topology screen](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-h06-topology-screen), [H03 HCCL diagnostics](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-h03-hccl-diagnostics), [R07 distributed AV workers](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-r07-dist-av-workers).

In a separate Phase 5 series, BASE-8 achieved 70.76 s E2E / 65.40 s server / 63,220 MB HBM; BASE-16 achieved 49.60 s E2E / 44.26 s server / 62,753 MB. Doubling the device count provided a 1.43× E2E speedup. These results must not be confused with the later FINAL-16 result of 43.81 s.

| Laser topology | E2E, s | Peak HBM, MB | Outcome |
|---|---:|---:|---|
| 16 NPUs TP2/SP8 | 44.00 | 62,655 | Fastest measured topology |
| 16 NPUs TP4/SP4 | 49.07 | 46,347 | Lower memory, slower |
| 16 NPUs TP8/SP2 | 47.16 | 38,783 | −38.1% HBM, +7.2% latency versus TP2/SP8 |
| 8 NPUs TP8/SP1 | 81.12 | 46,034 | Slower |
| TP1/SP8 | — | — | ERR99999 |

Head padding enabled Laser/SP8 when the TP-local head count was incompatible with the SP degree. TP2/SP8 was selected for A3; TP2/SP4 (eight NPUs) is used for Phase 8 on A5. Reduced HBM is not equivalent to reduced latency; alternative topologies may be valuable when memory is constrained.

### 2.5. Quantization and sparse attention

**Code and research branches:** [R02 selective quantization](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-r02-selective-quant), [H08 quality/attention](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-h08-quality-attention), [P09 MindIE](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-p09-mindie), [R08 attention/cache](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-r08-attention-cache-recovery).

| Experiment | Baseline | Result | Conclusion |
|---|---:|---:|---|
| Historical A5 quantized sparse attention | 38.00 s | 28.33 s | −25.4% latency; low quality |
| MindIE-SD reference, SP8, CANN 9.1, 4-step LoRA + MXFP8 weights / sparse MIX | 62.55 s (dense BF16) | 28.45 s | 2.20× for external configuration; quality unverified |
| Historical selective W8A8 series (#44738, as discussed) | 55.19 s BF16 | 51.01 s full / 49.91 s selective | Selective is better, but not matched to Phase 7 |
| Phase 3 Q2B | 115.33 s | 113.75 s | −1.4% latency; −6.94% HBM |
| Phase 5.1 Q2 Laser | 43.81 s | 42.95 s | −2.0%; HBM 58,184 MB; quality pending |

MindIE-SD MIX (INT8 Q/K + FP8 V) is not MXFP4 sparse attention. A5 RFv3 MXFP4 Q/K/V and MXFP8 DiT weights are independent mechanisms. The four-step MXFP4 provider and policy still require hardware validation. The later INT8 series showed no meaningful improvement (see Section 5).

## 3. Implemented but unmeasured changes (Phase 8)

| Branch / commit | Implementation | Remaining validation |
|---|---|---|
| [A3 INT8 NZ](https://github.com/OrangeRedeng/sglang/tree/research/h3-p8-a3-nz) · [6d19984e45](https://github.com/OrangeRedeng/sglang/commit/6d19984e45d140b99e10a90296b0bd0ca7556389) | Load-time FRACTAL_NZ, ND/NZ receipts, matched FC2/fused cases | Actual weight format, kernel dispatch and speedup |
| [RGB chunking](https://github.com/OrangeRedeng/sglang/tree/research/h3-p8-rgb-chunking) · [168430eff6](https://github.com/OrangeRedeng/sglang/commit/168430eff6a5ea621119f99e276cc6d0385aca71) | Cumulative PCM rounding, direct stitching without intermediate FFV1/MKV | AV coverage, seams, E2E; original Phase 7 failure not localized |
| [Latent continuation](https://github.com/OrangeRedeng/sglang/tree/research/h3-p8-latent-continuation) · [e5805f90f6](https://github.com/OrangeRedeng/sglang/commit/e5805f90f60bdc8acb6bd1a996f9de47fb0a7709) | AV latent guides, absolute timeline, overlap discard, one final decode; three chunks × four steps | Ref2VA-like guides with a T2VA/FL2VA checkpoint, quality, HBM |
| [A5](https://github.com/OrangeRedeng/sglang/tree/research/h3-p8-a5) · [a74b82ca45](https://github.com/OrangeRedeng/sglang/commit/a74b82ca45cdea7bdc16053b4be0f45562436785) | RFv3 MXFP4 sparse inside W3, RGB chunking, MXFP8 weight options, dispatch receipts | Installed provider, four-step policy and actual MXFP4 operands |
| [GLM-style WP2](https://github.com/OrangeRedeng/sglang/tree/research/h3-p8-wp) · [696b7287fa](https://github.com/OrangeRedeng/sglang/commit/696b7287fa2dd1cd00e946219d694debded1d2c0) | Two resident TP2/SP4 groups using the CFG axis, same-step prediction exchange, one global update | HBM, HCCL, actual concurrency and correctness |
| [Benchmark preparation](https://github.com/OrangeRedeng/sglang/tree/research/h3-p8-benchmark-prep) · [9e7a889a60](https://github.com/OrangeRedeng/sglang/commit/9e7a889a604166373f3300d6577abbc90ca5b5f5) → [2fcbc36a83](https://github.com/OrangeRedeng/sglang/commit/2fcbc36a834da9df4c8b32c7d2c97ede87a8f351) | 24 main + 3 conditional W3 INT8 configurations, source pins, isolated environments, SLLL/LLLS | Recover Phase 7 device-only patches; validate the A5 provider and policy |

WP2: with W2, both groups can execute one window concurrently (four parallel rounds per request). W3 requires two rounds per step, eight in total, with static 2/1 window ownership. Weights are replicated, so neither a speedup nor HBM fit is guaranteed. The branch currently supports A3 dense BF16, not A5/sparse attention; true tensor batching, WP4 and four-window execution are not implemented.

Before execution, recover device-only commits `29ec1b6827` and `363329d3a9` from the device-side checkout. Do not merge the independent research branches. The benchmark-preparation fixes were confirmed in [2fcbc36a83](https://github.com/OrangeRedeng/sglang/commit/2fcbc36a834da9df4c8b32c7d2c97ede87a8f351): `num_steps` is validated and removed before passing the policy to the runtime, workspace reuse is enabled for windowed runs, A3/A5 runtime settings are separated, and three conditional W3 INT8 cases were added (only after native NZ benefit is confirmed). Hardware measurements remain unavailable.

## 4. Research outlook and next directions

**Code and research branches:** [R07 distributed AV workers](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-r07-dist-av-workers), [R08 attention/cache recovery](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-r08-attention-cache-recovery), [P07 temporal audit](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-p07-temporal-audit), [P06 continuation](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-p06-continuation).

| Priority | Direction | Research scope |
|---|---|---|
| P0 | A5 native sparse, RGB chunking and W3 sparse | Compare on the same MXFP8 weight profile, checkpoint and eight NPUs; assess quality |
| P0 | WP2 on A3 | Compare W2/W3 versus WP1 on the same 16 NPUs; measure communication and critical path |
| P1 | Hybrid SLLL / LLLS schedules | Global sparse step at the beginning/end + local dense steps; 10 DiT forwards for W3; supported by G/L and skip counts |
| P1 | Latent continuation | Eliminate intermediate VAE and MP4 overhead, then port to A5 if successful |
| P1 | Native AV SWA / static BSA | Four global DiT forwards, static temporal block mask, global text/audio; potentially cheaper than dynamic routing |
| P2 | Static local + dynamic global sparse | Guaranteed local connections + selected long-range blocks, reuse routing indices |
| P2 | Adaptive DiT cache / AV disagreement | Use AV prediction disagreement to guide next-step compute; protect overlap and cross-modal connections |
| P2 | Temporal compression + RIFE (P07) | Fewer video latent tokens while retaining the full audio timeline; assess motion and lip sync |
| P3 | Layer-wise hybrid, FFN/token freezing, FastH3 | Layer-wise sparse/local/global selection; investigate few-step sensitivity, FastH3 Dense/V2/Turbo and VDN-H3 |

**Why SWA differs from the current W3 approach.** W3 restricts the entire DiT forward, duplicating some FFN/QKV/AdaLN computations and requiring prediction merging. Native SWA/STA restricts only attention within the layers, retaining the global hidden state and four DiT forwards. At equal sparsity, static blocks may be cheaper than RainFusion because they eliminate the dynamic indexer, but may omit important long-range connections. H3 requires a modality-aware mask rather than a simple diagonal mask over the entire packed sequence. On A5, check whether BSA accepts custom block indices before developing a new kernel.

**Candidate research contributions:** AV-aware disagreement for adaptive overlap/attention; critical-path-aware compute allocation among WP groups; static local + dynamic global BSA with protected AV conditioning; boundary-aware caching. These are hypotheses, not established novel methods. Relevant comparisons include [STA](https://arxiv.org/abs/2502.04507), [DualParal](https://arxiv.org/abs/2505.21070), [FlowLong](https://arxiv.org/abs/2605.20910), [Video DeltaNet](https://arxiv.org/abs/2609.20744), [Sol³](https://arxiv.org/abs/2611.32562), [Spark-H3](https://arxiv.org/abs/2611.24256), [DecoupAttn](https://arxiv.org/abs/2611.05917), FreezePlan and Cache-DiT. These references were recovered from the research discussions; the bibliography was not independently reverified for this report.

**Budget constraints:** start with one measured request after the necessary warmup; additional repetitions and multi-seed quality evaluation are reserved for the strongest candidates. Code development and benchmarking are assigned to separate agents. Do not claim real-time generation based on server time alone. The historical analytical estimate of approximately 14.7 s for an integrated A5 configuration is not a measured result.

## 5. Experiments without speedup, regressions and unresolved validation

### 5.1. Runtime and INT8: Phase 7

**Code and research branches:** [Phase 7 runtime](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-phase7-runtime), [Phase 7 final fixes](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-phase7-final-fixes), [R02 selective quantization](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-r02-selective-quant).

| Change | Control, s | Result, s | Outcome |
|---|---:|---:|---|
| Native FC2 W8A8 | 43.72 | 43.74 | Neutral |
| Fused npu_dequant_swiglu_quant + FC2 W8A8 | 43.72 | 43.73 | Dispatch confirmed; no E2E benefit |
| BF16 allow_internal_format | 26.55 | 26.63 | Neutral |
| TASK_QUEUE_ENABLE=1 / 2 | 26.55 | 26.59 / 26.53 | Neutral |
| OMP_NUM_THREADS=1 / 4 | 26.55 | 26.55 / 26.57 | Neutral |
| Allocator expandable segments | 26.55 | 26.53 | Neutral |
| NUMA auto binding | 26.55 | 26.58 | Neutral |

The INT8 FC2 weights used ND instead of FRACTAL_NZ, despite aligned K=5376 and N=7168. The neutral result therefore does not rule out NZ benefits; a correction was prepared in Phase 8. HCCL AIV was not tested; no numerical result for TASK_QUEUE_ENABLE=0 was recovered. Host: 640 CPUs, eight NUMA nodes, performance governor, balancing off. Additional runtime sweeps are low priority.

### 5.2. VAE, graph, overlap and AdaLN memo

**Code and research branches:** [R06 VAE/graph/pipeline](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-r06-vae-graph-pipeline), [P02 VAE correctness](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-p02-vae-correctness), [H04 VAE diagnostics](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-h04-vae-diagnostics), [P03 output overlap](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-p03-output-overlap), [P05 AdaLN](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-p05-adaln).

| Experiment | Results, s | Conclusion |
|---|---|---|
| Phase 3 graph | 43.71 → 48.95 | Regression; parity failed |
| Phase 3 AV pipeline overlap | 43.71 → 43.22 | Actual overlap not activated; benefit unproven |
| Phase 3 workspace in isolation | 34.44 → 34.43 | No meaningful standalone benefit |
| AdaLN memo OFF → ON | 47.44 → 50.61 | Regression; distinct from successful online AdaLN |
| TileParallel B1, early TP1/2/4/8 series | 44.33 / 44.15 / 44.19 / 44.03 | Essentially unchanged; TP8-B8 initialization OOM |
| TileParallel B1, corrected Phase 5.1 TP1/2/4/8 series | 58.95 / 51.64 / 47.08 / 45.11 | 1.31× within the branch, but slower than the 43.81 s baseline |
| TileParallel TP8B8, Phase 5.1 | 46.35 | Slower than TP8B1; separate series from the earlier OOM |
| Rectangular VAE tiles | Figures unavailable | Regression |
| Tile batch tuning | B2 identified as optimal in Phase 5 | Exact matched figures unavailable |

Owner gather/HCCL, AV pipeline overlap/prefetch, offline AdaLN sidecar and several graph improvements were blocked or did not demonstrate actual acceleration. Do not repeat these experiments without a new hypothesis or profile evidence.

### 5.3. Algorithmic limitations and invalid comparisons

**Code and research branches:** [H02 port](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-h02-port-53105), [H07 cache diagnostics](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-h07-cache-diagnostics), [P07 temporal audit](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-p07-temporal-audit).

- Six RGB chunks: 65.53 s E2E; lower HBM but worse latency. Three chunks on 16 A3 also failed to beat native E2E before the repair. Anchor-parallel generation requires supplied anchors; a comparable measured result could not be recovered.
- Global dense step: GLLL W3 achieved 30.18 s versus LLLL at 26.55 s, overlap 0.08. A possible quality benefit remains a hypothesis. Adaptive/context seams did not outperform the simple fixed/shifted baseline in Phase 3.
- Full W8A8: early reports indicated quality degradation; selective quantization is preferable. The exact quality metrics could not be recovered.
- H02 combined: result invalidated by applying LoRA twice. Runtime LoRA was prohibited in subsequent controls; checkpoint lineage and offline merging are mandatory.
- Temporal/spatial compression, FFN active fractions 1.0/0.75/0.50, FastH3 Dense/V2, Cache-DiT/region freezing, GLM-style batching and extended AV continuation: no confirmed comparable results in the available excerpts; do not classify them as either failures or speedups. P08 spatial compression was deferred; P09 was limited to MindIE-SD.

### 5.4. Slow mode and measurement discipline

**Code and research branches:** [R09 campaign supervision](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-r09-campaign-supervision), [P01 R01 contracts](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-p01-r01-contracts), [H09 experiment controller](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-h09-experiment-controller), [H03 HCCL diagnostics](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-h03-hccl-diagnostics).

Earlier requests occasionally slowed down by 6–10 s. F-D1 showed steps of approximately 8.7 s versus 5.4 s for fast requests. Diagnostics suggested increased host enqueue time (approximately +6.4 s versus +0.3 s for HCCL in one analysis), but the root cause has not been established. In Phase 7, five final and ten stability requests completed without slow mode (maximum 27.55 s). This does not establish that the underlying issue was eliminated.

In Phase 2.2, measurement-contract fixes were propagated from R01 (`1982bffa`) to R02–R09: offline-merge provenance, prohibition of runtime LoRA, actual execution counters, precision evidence, and exclusion of profiled/diagnostic samples from latency aggregation. Exact decoded-video/PCM parity was reported for early R01. Approximate windowing/sparse algorithms require separate quality validation; execution counts and an `exact` flag do not establish quality by themselves.

## 6. Conclusion and data completeness

On 16×A3, the stable configuration achieves a 1.60× speedup (43.79 → 27.36 s). Temporal windowing provides the largest benefit; AdaLN and runtime changes also improve latency and HBM usage. The next hardware stage should determine the effectiveness of MXFP4 sparse attention, latent continuation and WP2 before integrating the best implementations. The ≤15 s target on 8×A5 remains open.

**Sources:** the supplied Phase 7 report, the current conversation, recovered excerpts from the project conversations “Архив снова” (Archive Again) and “Исследуй ускорение генерации” (Investigate Generation Acceleration), and static review of published Phase 8 commits. Additional source entry points: [NPU support](https://github.com/OrangeRedeng/sglang/tree/minimax-h3-on-npu-support) and [Real-time research](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-ascend-realtime-research). Compared with the first version, the report recovers the early 8/16-NPU chunking and Turbo series, BASE-8/16, the available Laser topology sweep, Phase 3 seam policies, Q2B, two separate TileParallel series, AdaLN memo/online results and slow-mode details. Complete server ledgers, MP4s, profiles and original messages for all campaigns remain unavailable. The exhaustive R01–R09 and P01–P10 numbering could not be verified, and some historical identifiers in the summaries conflict. Missing numerical values have not been replaced with estimates. No new hardware measurements were conducted while preparing this report.
