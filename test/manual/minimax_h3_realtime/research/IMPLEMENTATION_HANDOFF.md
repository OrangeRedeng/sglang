# R5 final implementation handoff

Executable source: `30a729945ac5ad891ce84122319a6b6d306f2e14`, pushed and remote-verified on
`research/h3-night-a3-r5` in `OrangeRedeng/sglang`. The final metadata commit adds
only this handoff, READY.json and host-validation artifacts. Deploy the executable
SHA, then use FINAL_CAMPAIGN.md for context preparation and launch/resume commands.

Archived adapter port: `e8b1a08828e321b49678690cdfd2594d64757814`. Published R4 base:
`60675bec4422f740c1aebc3927cc2c1a12de03ba`. R2 source:
`5dc014372179496eed7b385cdea83179555e6225`. Reported campaign commit:
`224262fff56d6ebdf5194dd58e85e46b2c127501`; its ancestry was inaccessible.
The user authorized the archived source port. Exact input hashes are in
R5_SOURCE_PROVENANCE.json. Existing R1-R4 worktrees and campaign artifacts remain.

## Final reduced campaign

At most 17 new configuration slots: six W4 BF16 topologies; C4 and C5 native
continuation; seven R5 quality/context cases; TileBatch4 and one compatible combination. The manifest enumerates every slot. Screening uses one
warmup and one measured request. Only the three best distinct promising contracts
are repeated, each with three measured requests after one warmup. Complete AV is
preserved. W8 LLLL, C6/C8, larger guide overlaps, new hierarchical combinations,
TP1/SP16, TP16/SP1 and dynamic group switching are excluded.

C4 is 107 frames/chunk with overlap22; C5 is 90 with overlap22. The existing
planner was extended narrowly to admit 90-frame chunks. CPU coverage checks
verify exactly four/five chunks and global 107-video/603-audio latent coverage.
Both use the accepted TP2/SP8/WP1 topology. Comparable C4 reuse needs a full
contract match or explicit reviewed source equivalence with all other fields and
saved media hashes verified. Original observations keep their source identity.
No memory admission transfers across source changes.

R5 uses fixed model groups, actual TP/SP/WP membership and physical execution
receipts, deterministic packed-token cost scheduling, optional same-sigma AV
anchors, independent AV context/blend ranges and normalized FP32 cosine fusion.
Grouped/global steps permit idle groups without redundant DiT work; collectives
remain ordered. All temporal windows use the same current noisy AV state and
retain absolute RoPE. Exactly four global updates apply to R5 window policies;
continuation uses four native updates per chunk and one final AV decode.

## Launch, recovery and admission

Inside the pinned checkout/container, define RESEARCH and R5_ROOT as in
FINAL_CAMPAIGN.md. The single entrypoint is:

```bash
python3 "$RESEARCH/r5_campaign.py" --context "$R5_ROOT/context.json" --state "$R5_ROOT/state.json" --run
```

Resume with the same command plus `--resume`. Regenerate the consolidated report
with `--report` in place of `--run`. The process detaches from SSH, persists the
manifest/context identity, resolved dependencies, attempts and absolute deadline,
and uses Phase9 queue/server/device leases and fresh ports. Matching completed
attempts are not repeated. Healthy non-device failures get at most one retry on
a fresh engine/output; timeouts, device errors or unknown cleanup halt. Only owned
process groups are cleaned up. There is no reset or unrelated process kill.

Before execution, verify the actual checkpoint receipt, original prompt,
exclusive sixteen-A3 allocation and operator diagnostic authorization, including
TP2/SP8/WP1 for C4/C5. Supply a reviewer-approved startup/headroom policy. Each
new exact contract generates a real bounded memory probe. Observed lower bounds
plus approved headroom are checked against live free memory; no budgets are
invented. The user-reported TP2 AdaLN savings do not admit TP1 replicas.

Protected INT8 is removed from the final manifest. Its slot becomes the second
PRLL topology experiment. WP2/WP4 winners are retained separately; PLLR and 2444
use the better completed PRLL topology. A missing family may substitute 1444
within its slot after memory admission; it never qualifies as PRLL. Dependent
cases skip safely without a PRLL winner. No benchmark-agent code changes are
required. TileBatch4 needs real
matched local tile ownership. Packed exchange, TileBatch8, bridges and nested
SP switching do not enter this reduced campaign.

FINAL_REPORT.md/JSON consolidate E2E, request-scoped stage timings when emitted,
geometry, execution counters, memory observations and communication receipts.
FFmpeg generates AV seam previews and contact sheets. Human quality acceptance
remains separate and binds the exact contract, geometry and saved media hashes.
Review local seams/AV timing separately from global identity, scene and motion.
No result is fabricated and no quality gate is auto-accepted.

## Validation boundary

61 focused R5 tests passed after the final selection adjustment. The earlier
210-test baseline suite passed; one socket test skipped in the sandbox passed
separately with local-bind permission. Ruff, edited Python AST, bash syntax, five
embedded Python blocks, exact launcher topology checks, 48-row static matrix
accounting and diff checks passed. The full campaign state machine, dependency
selection, skip/recovery and resume behavior were exercised using CPU fixtures.
No hardware experiment, model load, server or benchmark queue was launched.
Host checks do not prove NPU parity, HCCL, actual peak HBM, quality or performance.
Stop after this handoff.
