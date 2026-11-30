# Eight-A3 implementation handoff

Implementation only. No device run has been performed. BF16 or protected W8A8
linear quantization only; Laser attention remains BF16. No MXFP/A5 activation.

Run in the existing validated A3 container with the exact branch SHA checked out.
Keep context and output outside the checkout. Use the Phase8 checkpoint verifier;
never substitute a model or prompt when its original receipt/ledger is missing.
The adapter uses the existing launcher (real HTTP warmup + one measured saved AV
request), tile batch 2, 362 frames, 1344x768, 24 FPS, seed 1101, FlashGen4's four
rungs and shifts 12/3. Startup is separate. All new runtime controls are opt-in.

Context JSON fields (operator supplies existing paths and exact identities):

```json
{
  "source_sha": "<exact branch HEAD from READY.json>",
  "devices": [0,1,2,3,4,5,6,7],
  "soc": "Ascend910_9391",
  "manifest": "/absolute/checkpoint/flashgen4-lightvae.json",
  "manifest_sha256": "<checkpoint_contract.digest(manifest), not raw file hash>",
  "checkpoint_receipt": "/absolute/checkpoint/verified.json",
  "ledger": "/absolute/LEDGER.jsonl",
  "prompt_request_id": "<original Phase8 request_id>",
  "prompt_sha256": "<sha256 of exact UTF-8 prompt>",
  "port": 30088,
  "master_port": 30188
}
```

Device IDs above illustrate the schema; use the eight IDs assigned by the user.
If the original ledger uses another schema, export its identified row with
`request_id` and the verbatim `prompt`; retain original evidence with the export.
`--describe` validates source/checkpoint/prompt and prints resolved argv/env without
accessing hardware. `--run` is for the later separately authorized device task.

```bash
python3 test/manual/minimax_h3_realtime/research/night_a3_case.py B01 --context /absolute/context.json --output /absolute/results/B01 --describe
```

Replace B01 with a supported case in `night_a3_features.json`. B00/B01 native
SP4/SP8; B02/B03 W3 SP4/SP8; G02/G04/G05/G06/G08 SP8 W2/4/5/6/8;
C02/C03/C04 pure BF16 latent continuation. W2 overlap is full latent-time,
W3+ is nominal-window-time; realized AV ranges are logged. Triple overlaps and
empty exclusive regions are rejected. W2/W3 retain their original lerp ordering;
W4+ use FP32 normalized prediction accumulation from immutable same-step state.
C06 remains blocked by the reviewed 107-frame minimum guard.

O05/O15 and quantized winner cases require eligible ledger rows with exact
`source_sha`, `manifest_sha256`, `devices`, `prompt_sha256`, `seed=1101`,
`backend=laser_attn`, `tp`, `sp`, `wp`, `chunks=1`, `policy=LLLL`, `precision=BF16`,
`windows`, positive finite `median_e2e_s`, `eligible=true`, `quality_reviewed=true`.
No hardware quality/performance evidence is supplied by these static checks.

For Q0 add `--q0` to a BF16 case. For Q2/Q3 provide `q0_maps` in context: eight
precision-map JSON paths, one for each rank from the exact source/checkpoint/
placement. Q3 selects all four middle-block projections from this inventory.
Require all selected ranks' actual npu_quant_matmul format29 dispatch receipts
and matched quality before promotion; no silent quantization fallback is accepted.
INT8 uses online AdaLN disabled, with matched BF16 controls.

Remaining device gates: A3 identity and eight-ID mask; free HBM before admitting
native/replicated models; actual Laser/SP8 dispatch; full real HTTP warmup;
all-rank counters/quant receipts; finite outputs; ffprobe AV geometry/audio at
32kHz; seams and audio/A-V alignment; multi-seed human quality review; actual peak
HBM (post-request npu-smi is a snapshot only). No <=15s or quality claim is made.

## R2 seam lane

S01 is shifted W4 cosine with exactly G04's geometry/offset schedule. S02 uses
.15 context/.05 blend per internal side in nominal-core units, with shifted
boundaries. S02C is the same processed context with conventional full-halo linear
fusion (.30 total nominal overlap); use this matched control for S02. Logs give
both context and blend ranges. S03/S04/S05 run PLLL/PRLL/PLRL (14/13/13 logical
forwards, four updates), grouping the full DiT. S06 boundary bridge is deferred.
No INT8, continuation hybrids or WP are enabled in R2.

```bash
python3 test/manual/minimax_h3_realtime/research/night_a3_case.py S01 --context /absolute/r2-context.json --output /absolute/results/S01 --describe
python3 test/manual/minimax_h3_realtime/research/night_a3_case.py S02C --context /absolute/r2-context.json --output /absolute/results/S02C --describe
python3 test/manual/minimax_h3_realtime/research/night_a3_case.py S02 --context /absolute/r2-context.json --output /absolute/results/S02 --describe
python3 test/manual/minimax_h3_realtime/research/night_a3_case.py S04 --context /absolute/r2-context.json --output /absolute/results/S04 --describe
```

Before any later `--run`, context also needs `memory_preflight`: exact
`source_sha`, `manifest_sha256`, `case`, `devices` and `required_free_bytes`
(eight positive integer budgets in mask order, including resident weights,
components and scratch). The adapter compares every budget to live free HBM.
Obtain validated budgets in the separately authorized device preflight; missing
or mismatched budgets refuse launch. R4 additionally needs its detailed measured
replica `memory_receipt`. `--describe` never probes hardware.
