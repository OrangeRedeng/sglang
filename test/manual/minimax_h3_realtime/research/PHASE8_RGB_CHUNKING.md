# Phase 8 RGB repair: device-agent handover

Branch `research/h3-p8-rgb-chunking`, independent base `f67ecf766b`.
No tests, inference, media processing or hardware validation were run here.

The static defect is independent per-window audio rounding. A legal 107-frame,
one-frame-overlap plan commits four chunks with locally rounded sample counts
142667/141334/141334/57334: 482669 instead of the global target 482667. Trims now
subtract cumulatively rounded absolute boundaries (142667/141333/141333/57334).
The canonical three-chunk plan below already aligns exactly. Target frame
rounding also matches the native resolver (round, then align up to 17n+5).
No native conditioning, normalization or RoPE code changed.

| Chunk | Sampled RGB | Source RGB | Committed RGB | Global PCM interval |
|---|---:|---|---|---|
| 0 | 124 | [0,124) | [0,124) | [0,165333) |
| 1 | 124 | [123,247) | [124,247) | [165333,329333) |
| 2 | 124 | [246,362), padded to 370 | [247,362) | [329333,482667) |

Intervals are half-open, FPS is 24, PCM is native 32000 Hz stereo. Local audio
trims are [0,165333), [1333,165333), [1333,154667). No overlap blending,
resampling or silence insertion is requested. Unexpected audio format or a
short audio stream fails explicitly. AAC/container padding still needs runtime
inspection; `target_audio_samples` is a target, not a decoded-sample measurement.

`stitch_raw=true` skips intermediate committed MKV encode/decode and trims once
inside the final mux. RGB and PCM concatenate independently to avoid segment
duration padding; see [FFmpeg atrim](https://ffmpeg.org/ffmpeg-filters.html#atrim)
and [concat](https://ffmpeg.org/ffmpeg-filters.html#concat). Default stitching is
retained when the option is omitted. Completed HTTP MP4s and boundary PNGs remain
required by the existing client API. The same resident endpoint/client is reused;
task-specific text conditioning still runs normally.

Run only after the benchmark agent has authorized execution and started the
existing Phase 7 native B0 server from this exact branch using its source and
checkpoint gates: FlashGen4 + LightVAE12, TP2/SP8, Ulysses8/Ring1, padded Laser,
16 NPUs, rungs 1000/700/400/150, shifts 12/3, no windows/INT8/runtime LoRA.
`H3_SERVE_ONLY=1` keeps that launcher resident; use a separate client terminal.
Keep the configured source SHA and checkpoint verification receipt in server
artifacts. The manifest SHA below is the Phase 8 pinned manifest.

Run the client inside the container so boundary PNG paths are shared with the
server. Set `H3_PROMPT` to the exact ledger prompt, and `H3_RGB_CONFIG` and
`H3_RGB_OUTPUT` to fresh absolute paths outside the clean source checkout:

```bash
export H3_PROMPT H3_RGB_CONFIG H3_RGB_OUTPUT
python3 - <<'PY'
import json, os
from pathlib import Path
identity = '14881f983aae500c03d3e9ad2ecbf4c3823ee2fbde616905b446f4b55e92be03'
deployment = dict(family='flashgen4', manifest_sha256=identity)
config = dict(
    mode='continuation', duration_s=15, window_frames=124, overlap_frames=1,
    stitch_raw=True, expected_canvas=[1344, 768], timeout_s=600,
    deployment=deployment,
    endpoints=[dict(url='http://127.0.0.1:30088', devices=list(range(16)),
                    deployment=deployment)],
    request=dict(model='h3-research-' + identity, prompt=os.environ['H3_PROMPT'],
                 num_inference_steps=4, flow_shift=12.0, audio_flow_shift=3.0,
                 seed=1101, quality='lossless',
                 target=dict(short_edge=768, aspect_ratio='16:9')),
)
with Path(os.environ['H3_RGB_CONFIG']).open('x') as handle:
    json.dump(config, handle, indent=2)
PY
python3 test/manual/minimax_h3_realtime/research/h3_chunks.py \
 "$H3_RGB_CONFIG" --output "$H3_RGB_OUTPUT"
```

Receipts retain `config.json`, `windows.json`, `request-*.json`, `chunk-*.json`,
`raw-*.mp4`, `boundary-*.png`, `result.json` and final `output.mp4`. New chunk
fields expose committed RGB/global PCM/source PCM intervals. With raw stitching,
`committed` is null because no intermediate committed file exists. Compare this
three-chunk case against the matching native B0 complete-file client E2E, then
review all 362 frames, decoded audio coverage, both seams and AV sync.

Limits: historical Phase 7 failure logs are unavailable locally; this patch
repairs the source-visible timing defect, without attributing that unknown
failure. The existing route remains T2VA then FL2VA with one RGB boundary frame,
local native RoPE and seeds 1101/1102/1103. It does not condition subsequent
chunks on a PCM tail or latent state. FL2VA does not admit audio references;
adding them would require a different task/checkpoint contract. Playability,
seam/audio continuity, quality and latency remain pending device-agent review.
