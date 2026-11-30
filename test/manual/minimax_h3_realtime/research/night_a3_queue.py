# SPDX-License-Identifier: Apache-2.0
"""Explicit serial queue; dry-run by default, bounded recovery on fresh engines."""

import argparse
import json
from pathlib import Path
import subprocess
import time


def bounded(argv, timeout):
    from night_a3_run import stop_launcher

    process = subprocess.Popen(argv, start_new_session=True)
    try:
        return process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        stop_launcher(process)
        raise RuntimeError(
            "Queue deadline expired; owned adapter cleanup ran; inspect health before resuming"
        )


def execute(plan, run=False):
    from contextlib import ExitStack
    from night_a3_run import lease

    with ExitStack() as stack:
        if run:
            lease(stack, "h3-night-a3-queue.lock")
        return _execute(plan, run)


def _execute(plan, run=False):
    if not 1 <= int(plan["deadline_seconds"]) <= 43200:
        raise ValueError("Queue deadline must be 1..43200 seconds")
    deadline = time.monotonic() + int(plan["deadline_seconds"])
    rows = []
    for item in plan["cases"]:
        argv = [
            "python3",
            str(
                Path(item["checkout"])
                / "test/manual/minimax_h3_realtime/research/night_a3_case.py"
            ),
            item["case"],
            "--context",
            item["context"],
            "--output",
            item["output"],
            "--run" if run else "--describe",
        ]
        if item.get("tile_batch") is not None:
            argv += ["--tile-batch", str(item["tile_batch"])]
        print(json.dumps(dict(argv=argv)), flush=True)
        if not run:
            continue
        remaining = int(deadline - time.monotonic())
        if remaining <= 0:
            break
        try:
            rc = bounded(argv, remaining)
        except subprocess.TimeoutExpired:
            # Adapter handles TERM; never start a second engine until its cleanup finishes.
            raise RuntimeError(
                "Queue deadline expired; inspect owned job cleanup before resuming"
            )
        rows.append(dict(case=item["case"], exit_code=rc))
        status_path = Path(item["output"]).with_suffix(".status.json")
        status = json.loads(status_path.read_text()) if status_path.exists() else {}
        if not status:
            if (
                rc == 0
                or Path(item["output"]).exists()
                or Path(item["output"]).with_suffix(".launch.json").exists()
            ):
                raise RuntimeError(
                    "Case lost its completion receipt; halt before starting another engine"
                )
            continue
        if rc == 0:
            if status.get("status") != "passed" or not status.get("recovery_healthy"):
                raise RuntimeError("Case completion/cleanup receipt invalid")
            continue
        log = Path(item["output"]) / "server.log"
        text = log.read_text(errors="replace").lower() if log.exists() else ""
        if (
            rc in (97, 124)
            or not status.get("recovery_healthy")
            or any(
                token in text
                for token in (
                    "out of memory",
                    "aicore error",
                    "aivec error",
                    "hccl error",
                    "collective timeout",
                    "timed out",
                    "err00100",
                )
            )
        ):
            raise RuntimeError(
                "Device/timeout/cleanup failure: queue stopped; no reset or unrelated process kill"
            )
        recovery = plan["recovery"]
        recovery_argv = [
            "python3",
            str(
                Path(recovery["checkout"])
                / "test/manual/minimax_h3_realtime/research/night_a3_case.py"
            ),
            recovery["case"],
            "--context",
            recovery["context"],
            "--output",
            str(Path(recovery["output_root"]) / f"recovery-{len(rows)}"),
            "--run",
        ]
        remaining = int(deadline - time.monotonic())
        if remaining <= 0 or bounded(recovery_argv, remaining):
            raise RuntimeError("Bounded known-good recovery failed; queue stopped")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    print(json.dumps(execute(json.loads(args.plan.read_text()), args.run), indent=2))
