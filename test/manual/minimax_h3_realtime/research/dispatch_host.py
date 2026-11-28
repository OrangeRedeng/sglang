# SPDX-License-Identifier: Apache-2.0
"""Bounded Linux host snapshots for a diagnostic server process tree."""

import json
import sys
from pathlib import Path


def read(path):
    try:
        return path.read_text()
    except OSError:
        return None


def snapshot(pid):
    pending = [pid]
    processes = {}
    while pending and len(processes) < 128:
        pid = pending.pop()
        if pid in processes:
            continue
        proc = Path("/proc") / str(pid)
        processes[pid] = {
            name: read(proc / name)
            for name in (
                "status",
                "smaps_rollup",
                "stat",
                "schedstat",
                "cgroup",
                "numa_maps",
            )
        }
        for children in (proc / "task").glob("*/children"):
            pending.extend(map(int, (read(children) or "").split()))
    cgroups = {}
    for process in processes.values():
        for line in (process["cgroup"] or "").splitlines():
            if line.startswith("0::"):
                relative = Path(line[3:].lstrip("/"))
                if ".." in relative.parts:
                    continue
                root = Path("/sys/fs/cgroup") / relative
                cgroups[str(relative)] = {
                    key: read(root / key)
                    for key in (
                        "memory.current",
                        "memory.max",
                        "memory.events",
                        "memory.swap.current",
                        "memory.numa_stat",
                        "cpu.stat",
                        "cpu.pressure",
                        "memory.pressure",
                    )
                }
    pss_kib = 0
    locked_kib = 0
    pss_missing = []
    for pid, process in processes.items():
        fields = {}
        for line in (process["smaps_rollup"] or "").splitlines():
            if line.startswith(("Pss:", "Locked:")):
                fields[line.split(":")[0]] = int(line.split()[1])
        if "Pss" not in fields:
            pss_missing.append(pid)
        pss_kib += fields.get("Pss", 0)
        locked_kib += fields.get("Locked", 0)
    return dict(
        pss_kib=pss_kib,
        locked_kib=locked_kib,
        pss_missing=pss_missing,
        pinned_memory_semantics="Locked is OS mlock evidence, not a complete TorchNPU pinned allocator measure",
        processes=processes,
        cgroups=cgroups,
        truncated=bool(pending),
        loadavg=read(Path("/proc/loadavg")),
        vmstat=read(Path("/proc/vmstat")),
    )


if __name__ == "__main__":
    print(json.dumps(snapshot(int(sys.argv[1])), indent=2))
