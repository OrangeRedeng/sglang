# Phase 8 device matrix

`phase8_matrix.json` is the consolidated A3/A5 case list and source-pin map.
Keep these independent checkouts; do not merge research branches. This preparation
branch contains only the matrix and an environment-isolated launcher wrapper.

## One case at a time

Save a context JSON outside every source checkout with these fields:

| Field | Required contents |
| --- | --- |
| `deployments.A3`, `deployments.A5` | Each: `container`, container paths `manifest` / `receipt`, verified `manifest_sha256`, comma-separated `visible_devices` (16 A3 / 8 A5) |
| `worktrees` | Keys from the matrix source map; each has container path `checkout` and exact `source_sha` (pinned commit or descendant with reconciled common device fixes) |
| `prompt` | The same fixed campaign prompt for every case |
| `output_root` | Fresh artifact directory inside the container, outside source checkouts |
| `runtime_env` | Shared string settings: `H3_PIN_CPU_MEMORY` and `H3_QUALITY` only |
| `platform_runtime_env.A3`, `.A5` | Optional platform-specific string settings from the wrapper's allowlist; A5 rejects Laser-specific settings and online AdaLN with Q5 weights |
| `a5_weights` | Existing accepted `H3_QUANT_CASE` (`Q0`, `Q5`, `Q5_FFN`, `Q5_ALLOWLIST`), plus `H3_QUANT_ALLOWLIST` if required; identical for all A5 cases |
| `a5_sparse_policy` | Existing accepted RFv3 MXFP4 attention config, explicitly `num_steps: 4`, `skip_first_steps: 0`, `skip_last_steps: 0`; `num_steps` is validated then removed before runtime; retain accepted scales, keep ratio and dense fallback |
| `case_env` | Optional per-case string paths `H3_QUANT_REFERENCE` / A3 `H3_QUANT_ALLOWLIST`, and `H3_PORT` / `H3_MASTER_PORT` |

```bash
python3 test/manual/minimax_h3_realtime/research/phase8_case.py A3-W3-WP2 /path/context.json
# Device agent only, after resolving the blockers below:
python3 test/manual/minimax_h3_realtime/research/phase8_case.py A3-W3-WP2 /path/context.json --run
```

Default prints the plan without launching. `--run` clears container H3, SGLANG
and MINDIE_SD experiment variables, then installs only explicit case settings;
host experiment variables are never forwarded. CANN/library environment remains.
The source launcher checks the exact clean HEAD and checkpoint receipt. One measured
request, seed 1101, four steps, 15 seconds, 768p; profiling is disabled.

WP1 uses TP2/SP8 on 16 A3 devices; WP2 uses two TP2/SP4 groups. Both use
`LLLL`, shifted seams and matched .08 overlap, with two or three windows as named.
`A3-W3-15` is the WP1 .15 control. INT8 ND/NZ pairs use the same FC2-only Q3
allowlist and matching Q0 reference; fused pairs change only SwiGLU fusion.
Do not reuse a Q0 reference with a different source/placement identity.
Optional `A3-W3-Q0-NZ`, `A3-W3-FC2-NZ` and `A3-W3-FUSED-NZ` require
`native_nz_benefit_confirmed: true` in the context, set only after native NZ
demonstrates a benefit. Supply a matching W3 Q0 reference and FC2-only allowlist.
Windowed rows enable `SGLANG_H3_WINDOW_WORKSPACE=1`; all other rows disable it.

A5 rows retain TP2/SP4 and one weight profile. SLLL is `GLLL` with sparse
skip counts `(0, 3)`; LLLS is `LLLG` with `(3, 0)`. The other steps use existing
dense local attention. A5-2/3/4 use `LLLL`; D0 and D15 are dense controls.
No new sparse policy, precision, topology or keep-ratio sweep is introduced.

RGB rows start the existing server only. Save the printed `rgb_config` inside
the container, then use that source checkout's `h3_chunks.py CONFIG --output DIR`
with a fresh output directory. Measure the client's complete three-chunk E2E;
server startup is not the RGB result. Stop that server before the next case.

## Static findings and device blockers

WP2's CPU noise generators use the same request seed without a CFG-rank offset;
H3's custom denoise loop performs no CFG combination. Window ownership and peer
broadcasts precede one global merge/update. VAE decode groups include the CFG axis;
audio/output have one owner. No confirmed blocker was found in these paths.

Phase 7 device-only commits `29ec1b6827` (internal format) and `363329d3a9`
(launcher) are absent from local objects; the fork commit API returned 422
"No commit found" for both. Recover their actual patches/bundle on the device
host, reconcile only necessary common fixes separately onto each relevant branch,
and record each resulting SHA in the context. This source-parity step is blocked;
the matrix does not reconstruct or claim to include those patches.

WP2 HBM/HCCL, latent continuation conditioning/quality, actual NZ/fused dispatch,
and A5 native MXFP4 QKV/scales/provider remain device validation requirements.
An accepted four-step A5 sparse policy/provider must be supplied before sparse
rows run. No tests, inference, profiling or hardware checks were performed here.
