# Phase 4 research state — 2026-11-29

P01 published: R01 timing/replay `ecdeaf18178fcbb921286bc16a1ef7ccc566bdce`; R04 runtime `64d89bdb1dc0abf3c9fd5081a51b604c07eca99e`. Status IMPLEMENTED_DEVICE_PENDING. Raw profiler conversion and root-cause attribution are blocked on unavailable operator artifacts. Final late edits were not fully retested after the user stopped CPU testing.

Phase 3 fresh replacements published: R05 `3eb13eac909662f3ff9182e9340e5002c2b20b5b`; R06 `3c242fd96a3aefa03a3327eb8724d938e7410f33`; R09 `d2a56ae7456aea4f3e1410b0c3b3613ff70d070b`. Original local commits remain unrecovered; replacements are not presented as recovered originals.

P02 code: this branch HEAD, based only on the R06 replacement plus reviewed P01 latent interfaces. IMPLEMENTED_DEVICE_PENDING. Graph default off, every experimental output exact-compared with eager; failed buckets quarantined. Root cause and real device exactness remain unresolved. V3 graph+AV overlap and temporal window batch2 remain blocked. No P02 CPU tests or hardware campaign were run, per user instruction. P03 may proceed independently with eager decoding. P10 owns shared campaign integration.
