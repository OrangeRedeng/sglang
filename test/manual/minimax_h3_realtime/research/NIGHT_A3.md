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

## R4 window-parallel lane

BF16 cases P21/P22 (WP2 W4, TP1/SP4 or TP2/SP2), P41/P42 (WP4 W4,
TP1/SP2 or TP2/SP1), P26/P28 (WP2 TP1/SP4 W6/W8), P48 (WP4 TP1/SP2 W8).
P2PRLL/P2PLRL use two fixed groups of four devices, TP1/SP4, with 13 logical
forwards and per-rank physical totals 7 or 6 depending on the resident group.
No model/HCCL group changes occur between steps. P88 and all WP INT8 are blocked.

The Phase8 corresponding-rank CFG transport protocol is retained: FP32 global
prediction broadcasts in window order, one scheduler update on every rank.
A scalar all-reduce and host scalar check propagate caught preparation/forward
errors before prediction exchange; predictions never move to host. Dist timeout
is 120s for collective failures. This scalar synchronization must be measured;
no communication reduction or speedup is claimed yet. The model-default warmup
fix keeps real CFG off for this transport axis. Synthetic warmup uses the same
window/group path at 107 frames; HTTP warmup uses the full case shape. All HTTP
warmup and measured requests require all-rank window ownership receipts.

Add `memory_receipt` to context, pointing to a JSON with exact source, model and
topology, `precision=BF16`, `basis=measured_allocations`, and eight `ranks` rows:
`device`, `dit_resident_bytes`, `other_resident_bytes`, `scratch_budget_bytes`,
`free_bytes` (positive integer bytes). The three budgets must fit below free HBM
on every device; the launcher rechecks live free bytes before starting the
server. Obtain this evidence in the later authorized device preflight; estimates
from a one-byte full model are rejected. These cases are conditional until then.

Separate profiling requests log synchronized per-rank/group compute time,
idle/control time, communication/control time, prediction payload sent/received
bytes and denoising allocator peak. The adapter leaves profiling off; use the
existing launcher only in a separately tagged diagnostic campaign. Payload
bytes exclude HCCL protocol overhead; allocator peak excludes final VAE and
external allocations. Actual full-request device peak, true HCCL volume and
separate idle/communication attribution remain target-device gates.

```bash
python3 test/manual/minimax_h3_realtime/research/night_a3_case.py P21 --context /absolute/r4-context.json --output /absolute/results/P21 --describe
python3 test/manual/minimax_h3_realtime/research/night_a3_case.py P2PRLL --context /absolute/r4-context.json --output /absolute/results/P2PRLL --describe
python3 test/manual/minimax_h3_realtime/research/night_a3_case.py P41 --context /absolute/r4-context.json --output /absolute/results/P41 --describe
```

Before any later `--run`, context also needs `memory_preflight`: exact
`source_sha`, `manifest_sha256`, `case`, `devices` and `required_free_bytes`
(eight positive integer budgets in mask order, including resident weights,
components and scratch). The adapter compares every budget to live free HBM.
Obtain validated budgets in the separately authorized device preflight; missing
or mismatched budgets refuse launch. R4 additionally needs its detailed measured
replica `memory_receipt`. `--describe` never probes hardware.
