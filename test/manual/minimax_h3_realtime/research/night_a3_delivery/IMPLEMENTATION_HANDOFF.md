# MiniMax-H3 Phase9 implementation handoff — 2026-11-30

No hardware experiments, model loading, servers or benchmark queues were started.
The four implementation lanes target exactly eight assigned Ascend A3 devices.
Only BF16 and protected W8A8 linear quantization are enabled; no MXFP or A5 stack.

`READY.json` is the machine-readable source of exact published SHAs, commit lists,
case commands, supported cases, required gates and blockers. Status `ready` means
implementation/static contracts are available, not that a device case passed.
Every case has `launch_ready=false` until deployment and device gates are met.

The shared runtime foundation is `4a7f65ab24` (full SHA in READY.json), built from
A3 NZ `6d19984e45`. Only the reviewed BF16 continuation commit was ported from
Phase8, with its launcher conflict resolved by retaining both NZ and continuation
controls. W4 geometry was reviewed and generalized without importing the A5
stack. R2/R3/R4 each branch from the frozen core, independently of the other lanes.
The WP warmup fix was reproduced locally; the unverified server bundle was not
needed. Existing Phase7/8 worktrees and original archive were preserved.

| Lane | Implemented | Conditional / deferred |
|---|---|---|
| R1 | Native/W3 SP4/SP8, W2/4/5/6/8 SP8, pure C2/3/4, Q0/Q2/Q3 adapter and NZ consumer gate | Winners need eligible ledger evidence; Q2 needs exact all-rank Q0 maps; Q3 additionally needs accepted matched Q2; C6 minimum guard retained |
| R2 | Shifted cosine control, independent context/blend with same-context S02C control, PLLL/PRLL/PLRL | Optional bridge deferred; all seam/quality evidence pending |
| R3 | C2W2/C2W3/C3W2, optional C2W4/C4W2, full clean AV guides, target-only fusion, native scheduler, one final decode | Synthetic W1 parity only; actual guide/model quality pending; no INT8/guide sweep/long-video stretch |
| R4 | Balanced WP2/WP4 W4/W6/W8 recipes, two fixed four-device PRLL/PLRL groups, warmup fix, all-rank ownership and memory admission | BF16 only; measured memory receipts mandatory; WP8/WP INT8 blocked; actual HCCL/full-device-peak/quality pending |

Each lane contains `test/manual/minimax_h3_realtime/research/NIGHT_A3.md` with its
context schema and copy-paste commands. Set the exact pinned checkout first and
keep context/output outside it. For example, in the R3 checkout:

```bash
python3 test/manual/minimax_h3_realtime/research/night_a3_case.py H22 --context /absolute/r3-context.json --output /absolute/results/H22 --describe
```

The adapter refuses dirty/wrong-source checkouts, non-eight-device masks,
non-A3 declarations, missing/mismatched checkpoint receipts, missing original
prompt ledger evidence, unsupported cases and unresolved best_w dependencies.
Before any later `--run`, it also requires exact per-case memory budgets and
checks live SoC, visible count and free HBM. R4 adds measured per-replica budgets.
`--describe` does not access hardware. Actual deployment paths/device IDs/prompt
were not guessed: original server checkpoint/receipt/ledger artifacts are absent
locally, so a real deployment describe remains a benchmark-agent prerequisite.

Focused CPU checks cover legacy W2/W3 behavior, shifted/odd-length generalized
AV coverage, FP32 fusion, synthetic guided W1 parity, cumulative 107/603 coverage,
actual grouped scheduler counts, WP ownership/collective order, failure propagation,
memory receipts and the model-default CFG warmup regression. Per-lane static
reports are in `validation/`; Python and four embedded launcher Python blocks,
bash syntax, matrix accounting, Ruff and `git diff --check` passed.

One inherited R1 W8A8 CPU test failed because its old tuple-consumer mock does not
provide `torch_npu` for the pinned NZ consumer receipt; 18 other tests in that
file passed. No quantization runtime change or dependency installation was made
for that unrelated host fixture. A broad warmup test-file import was interrupted;
the isolated warmup regression passed in the focused R4 suite.

For the next benchmark task, start with R1 native SP4/SP8 and W3 controls, then
generalized windows and pure latent chunks; use only actual eligible evidence to
select INT8/overlap winners. Follow with R2, R3 and R4 in order. Repeat controls on
the selected lane source when receipts are not exactly reusable. Real HTTP warmup,
all-rank execution/precision receipts, finite outputs, full saved playable AV,
32kHz PCM and seam/audio/multi-seed review remain mandatory. Post-request npu-smi
is a snapshot, not peak HBM. R4 diagnostic payload counts exclude HCCL overhead;
its allocator peak covers denoising, not the final VAE or external allocations.
No numerical quality, performance, memory-saving or <=15s result is claimed.

Stop here. Hardware launch remains a separate user-authorized task.
