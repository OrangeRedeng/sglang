# MiniMax-H3 Ascend A3 campaign

| Lane | OrangeRedeng fork branch | Topology |
|---|---|---|
| Quality diagnostics and sparse | `research/h3-a3-campaign-quality-sparse` | Dense quality TP2/Ulysses8; sparse smoke TP2/Ulysses4 |
| Continuation | `research/h3-a3-campaign-chunking` | TP2/Ulysses8 |
| Temporal windowing | `research/h3-a3-campaign-windowing` | TP2/Ulysses8 |

Generate or inspect the 600-minute plan without starting a server.

```bash
python3 test/manual/minimax_h3_a3_campaign/campaign.py plan
```

S0 uses `ascend_sparse_attn` with all four steps forced dense. S1 and S2 use the same backend with three and two sparse steps, respectively. Packed dense steps preserve the BF16 input range. Use the case plan's `SPARSE_CONFIG` and `SPARSE_RECEIPTS=1` for the diagnostic pass. Receipts cover wrapper calls and packed spans. Capture a separate device profiler trace for native kernel identity and timing.

## Device preflight

Run `serve.sh` from the selected SGLang checkout after device approval. It requires `LANE`, `MODEL_PATH`, `H3_CHECKPOINT_VERIFIER`, `H3_CHECKPOINT_MANIFEST` and `H3_CHECKPOINT_RECEIPT`. Quality capture also requires `CAPTURE_DIR`. The checkpoint verifier is Phase 10's `checkpoint_contract.py`. The script requires the pinned FlashGen4 identity, the trained four-step grid and the H3 LightVAE12 decoder. These branch heads lack the decoder integration, so the script exits until a compatible checkout carrying the verified decoder is available. The runtime changes do not modify decoder code or weights.

With the verified server running, use Phase 10's `h3_chunks.py` client. Apply the case plan's environment values before launching. Run diagnostics separately from measured requests. Put the server log and captures outside the source checkout. Supply a JSON run contract with `source_sha` and `checkpoint_manifest_sha256` plus the device placement, software versions and launch configuration.

```bash
campaign=test/manual/minimax_h3_a3_campaign/campaign.py
python3 "$campaign" run-client "$CASE_ID" "$ARTIFACT_ROOT" "$CASE_CONTRACT_JSON" \
  --client-dir "$PHASE10_CLIENT_DIR" --phase measured
python3 "$campaign" check-receipts "$CASE_ID" "$SERVER_LOG" "$REQUEST_ID"
python3 "$campaign" check-media "$OUTPUT_MP4"
python3 "$campaign" summarize "$ARTIFACT_ROOT"
```

`run-client` persists the media and measured client wall time through complete download in `cases/<ID>/timing.json`. Use `--phase warmup` and `--phase diagnostic` for samples that should be excluded from latency statistics. `check-media` requires FFprobe and checks decoded frame count and audio stream metadata. Native dispatch, AV quality and matched performance remain device-validation work.
