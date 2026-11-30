# Phase9 final pre-benchmark review — implementation handoff

No hardware experiment, model load, server or queue was launched. Independent
R1–R4 branches are retained. Exact published SHAs, supported cases, commands and
remaining gates are in `READY.json`; `launch_ready` remains false for every case.

The common `a1c80c9ae4` preflight/manifest changes were compared against all lanes:
none were missing. Shared preflight fixes were ported narrowly without merging
another lane's research. The final review additionally isolates manifest checks
from stale research environment, supervises owned engines and records full runtime
identities. See each lane's `research/NIGHT_A3.md` for the complete procedure.

| Area | Final behavior |
|---|---|
| Memory | Separately admitted, bounded diagnostic produces real eight-rank measurements; raw lower bounds never become invented safe budgets; explicit review and live exact-contract admission are required |
| Phase7/8 | Source fast paths preserved; Ulysses groups=2 restored; matched A3OFF/A3ON and A4OFF/A4ON vary only online AdaLN |
| Matching | best_w and Q0/Q2/Q3 bind overlap/actual geometry, seam, scheduler, backend, AdaLN, precision and runtime flags; stale/incomplete maps rejected |
| Quality | Performance candidates may be pending review; acceptance needs named human review tied to contract/geometry/saved AV hashes; latest rejection supersedes pending rows |
| Queue | Exclusive eight-device leases, fresh ports, bounded owned-process cleanup, durable results, one known-good recovery; timeout/core/OOM/cleanup uncertainty halts |
| P1 | W2/WP2/TP1/SP4; conditional W6/WP4/TP1/SP2; TileBatch4/8 only with matched BF16 control, effective local tile ownership and fresh memory admission |
| Communication | Existing broadcast retained; packed weighted All-Reduce documented for a later independent campaign because it changes buffers, memory and collective order |

Start the later authorized benchmark task by restoring the original checkpoint,
receipt, prompt ledger and exclusive device allocation. Describe a known feasible
BF16 control, explicitly admit its first memory diagnostic, collect real receipts,
and review startup/external-memory bounds. No guessed values unblock admission.
Then screen normal controls and independent lanes in R1/R2/R3/R4 priority order.
A memory probe is not a performance or quality pass. Human-pending Q3 stays blocked.

The inherited INT8 CPU fixture now supplies a mocked format provider and asserts
the consumer format lookup, format29 receipt and dispatch count. Production NZ
validation is unchanged. Tests remain host-only. Local socket binds are blocked
by the normal sandbox, so that check was also run separately with local-bind
permission and passed; this was not an NPU/network-service experiment.

Static validation compiles changed Python and five embedded launcher Python
blocks, checks bash syntax and all matrix accounting, and runs Ruff/diff checks.
The worker has 33 pre-existing E402/F841 lint diagnostics; comparison verifies no
new ones instead of performing unrelated cleanup. Per-lane CPU/static reports
are in `validation/`. No host test establishes target-NPU parity, quality, HCCL,
peak HBM or speed. Actual backend/finite-tensor/full AV and human multi-seed gates
remain mandatory. C06, bridge, WP8 and WP INT8 are still blocked/deferred.

Stop after this handoff. Hardware execution requires the subsequent authorized task.
