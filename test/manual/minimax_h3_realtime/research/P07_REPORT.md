# P07 temporal compression and interpolation audit

Status: BLOCKED at the checkpoint/timebase compatibility gate. Investigation stopped as explicitly required by P07 when safe reduced temporal generation cannot be established. No native runtime changes, interpolation enablement, CPU tests, hardware runs or weight downloads. This is an investigation outcome, not an implemented compression feature.

Independent source R01 1982bffa19349da9235000bff830be42c5550c86, remote verified. No P01/P02 reopening or P03/P04/P05 runtime imports. Public upstream cookbook and constants checked during this audit also document canonical 24 FPS. Source: https://github.com/sgl-project/sglang/blob/main/docs/cookbook/diffusion/MiniMax/MiniMax-H3.mdx . The search was bounded; absence of a checkpoint-supported lower-FPS route is established for this inspected source, not every external H3 derivative.

Concrete source evidence:

- minimax_h3/constants.py fixes MINIMAX_H3_SUPPORTED_FPS=24. resolved_plan._resolve_shape uses that value, aligns round(duration*24) onto 17n+5 RGB frames, derives 5n+2 video latents and computes audio length from aligned duration. time_request.minimax_h3_audio_latent_t uses 40 Hz. Thus 362/24 seconds corresponds to 107 video temporal latents and 603 audio latent time positions before subsequent packing. Shortening target.duration_seconds reduces both video and audio, rather than implementing independent 12/16/18 FPS generation for original-duration AV.
- request_validation uses the canonical target contract. There is no checkpoint-supported independent temporal sampling control in this inspected path. Changing the output FPS field alone changes playback duration and AV sync, not DiT temporal workload. Changing packed position scaling or separate video/audio lengths would introduce unvalidated model semantics and conditioning-timebase changes.
- postprocess/rife_interpolator.py already loads its model onto current_platform.get_local_torch_device(), uses grid_sample warping and device tensor inference, and returns a 2**exp interpolation multiplier. It is not globally CUDA-hardcoded, so claiming an implementation-level NPU prohibition would be incorrect. Actual A3 operator/weights compatibility is nevertheless unverified here.
- entrypoints/utils.materialize_output_sample multiplies FPS by the interpolation multiplier. Interpolating the existing 24 FPS native result therefore produces a higher-FPS output, not reduced native token count with exact 362-frame/24-FPS delivery. The pairwise intermediate count also needs an explicit endpoint policy before a target-frame contract can be asserted.

Added p07_temporal_contract.py as a machine-readable, dependency-free geometry/blocker receipt for the inspected baseline. It reports proposed 12/16/18 FPS counts, legal native aligned counts and their actual native durations, explicitly marking every candidate unsupported. This tool is an audit artifact, not a synthetic benchmark or a new model control. It was not run, per the no-test instruction.

Prepared read-only audit command (no model generation):

```bash
python test/manual/minimax_h3_realtime/research/p07_temporal_contract.py
```

No hardware experiment command is supplied because the required model-timebase contract is absent. Do not enable RIFE and relabel the result temporal compression. Unblocking requires a specific compatible checkpoint/native implementation with independent video sampling, original-duration audio, reference/global-position mapping, a verified local interpolation weight/license and A3 runtime, and an exact final-frame/timebase policy. Only then can motion/camera/cut/speech/static paired review and complete client MP4 E2E be measured, including load, H2D/D2H, interpolation, encode and mux. CPU substitution or projected GPU speedups are not evidence. No speedup, equivalence, A3 acceptance or P10 default promotion is claimed. A5 is not the blocker.
