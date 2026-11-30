# SPDX-License-Identifier: Apache-2.0
"""Bound one owned eight-device job, preserve failures, and release its leases."""

from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time

from night_a3_contract import digest


def lease(stack, name):
    fd = os.open("/tmp/" + name, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    stream = stack.enter_context(os.fdopen(fd, "r+"))
    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return stream


def fresh_ports():
    for _ in range(32):
        with ExitStack() as stack:
            http = stack.enter_context(socket.socket())
            http.bind(("0.0.0.0", 0))
            port = http.getsockname()[1]
            if port >= 65534:
                continue
            broker = stack.enter_context(socket.socket())
            master = stack.enter_context(socket.socket())
            try:
                broker.bind(("0.0.0.0", port + 1))
                master.bind(("0.0.0.0", 0))
            except OSError:
                continue
            return port, master.getsockname()[1]
    raise ValueError("Cannot allocate fresh HTTP/broker/rendezvous ports")


def device_state(env):
    ranks = int(env["H3_NUM_GPUS"])
    code = f"""import json,torch,torch_npu
assert torch.npu.device_count()=={ranks}
rows=[]
for i in range({ranks}):
 assert torch.npu.get_device_name(i).startswith('Ascend910_93')
 free,total=torch.npu.mem_get_info(i)
 rows.append(dict(local_rank=i,free_bytes=free,total_bytes=total))
print(json.dumps(rows))
"""
    return json.loads(
        subprocess.check_output(["python3", "-c", code], env=env, text=True, timeout=60)
    )


def admit(result, context, state):
    recipe = result["contract"]
    if result["memory_probe"]:
        receipt = context["probe_admission"]
        if (
            receipt.get("contract_sha256") != digest(recipe)
            or receipt.get("devices") != recipe["devices"]
            or not receipt.get("approved_by")
        ):
            raise ValueError(
                "First memory probe needs explicit case-specific operator admission; no guessed budgets"
            )
        return
    receipt = context["memory_preflight"]
    if isinstance(receipt, str):
        receipt = json.loads(Path(receipt).read_text())
    review = receipt.get("budget_review") or {}
    if (
        receipt.get("contract") != recipe
        or receipt.get("contract_sha256") != digest(recipe)
        or receipt.get("basis") != "observed_full_request"
        or not review.get("reviewer")
        or receipt.get("ranks")
        != [
            dict(rank=i, physical_device=device)
            for i, device in enumerate(recipe["devices"])
        ]
    ):
        raise ValueError("Require reviewed exact-contract memory admission")
    observed = receipt["observed_required_free_bytes"]
    budgets = review["required_free_bytes"]
    ranks = len(recipe["devices"])
    if (
        len(budgets) != ranks
        or len(observed) != ranks
        or any(type(x) is not int or x <= 0 for x in observed + budgets)
        or any(b < a for a, b in zip(observed, budgets))
        or any(row["free_bytes"] <= b for row, b in zip(state, budgets))
    ):
        raise ValueError(
            "Reviewed memory budgets do not cover observed usage or exceed live free HBM"
        )


def stop_launcher(process):
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=35)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=5)


def cleanup_owned_server(output):
    receipt = Path(output) / "owned-server.json"
    if not receipt.exists():
        return not (Path(output) / "server-starting").exists()
    row = json.loads(receipt.read_text())
    pid = row["pid"]
    stat = Path(f"/proc/{pid}/stat")
    if stat.exists():
        current = stat.read_text().rsplit(")", 1)[1].split()[19]
        if (
            current != row["start_ticks"]
            or stat.stat().st_uid != os.getuid()
            or os.getpgid(pid) != pid
        ):
            return False
        for sig, seconds in ((signal.SIGTERM, 10), (signal.SIGKILL, 5)):
            try:
                os.killpg(pid, sig)
            except ProcessLookupError:
                return True
            deadline = time.monotonic() + seconds
            while time.monotonic() < deadline:
                try:
                    os.killpg(pid, 0)
                except ProcessLookupError:
                    return True
                time.sleep(0.1)
    try:
        os.killpg(pid, 0)
    except ProcessLookupError:
        return True
    return False


def append_ledger(path, row):
    with Path(path).open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.write(json.dumps(row, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def run(result, context, output):
    output = Path(output).resolve()
    if output.exists() or any(
        output.with_suffix(suffix).exists()
        for suffix in (
            ".launch.json",
            ".status.json",
            ".runner.log",
            ".prelaunch-memory.json",
            ".allowlist.json",
        )
    ):
        raise ValueError(
            "Output or receipt sidecar already exists; preserve the earlier attempt"
        )
    allocation = context["allocation"]
    if (
        allocation.get("devices") != result["contract"]["devices"]
        or allocation.get("exclusive") is not True
    ):
        raise ValueError(
            "Require an explicit exclusive lease for the assigned eight physical IDs"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        lease(stack, "h3-night-a3-server.lock")
        for device in sorted(allocation["devices"]):
            lease(stack, f"h3-night-a3-device-{device}.lock")

        def interrupted(_signal, _frame):
            raise KeyboardInterrupt("Owned case interrupted; bounded cleanup required")

        for signum in (signal.SIGTERM, signal.SIGINT):
            previous = signal.signal(signum, interrupted)
            stack.callback(signal.signal, signum, previous)
        env = result["runtime"].copy()
        state = device_state(env)
        admit(result, context, state)
        port, master = fresh_ports()
        env.update(H3_PORT=str(port), H3_MASTER_PORT=str(master))
        result["env"].update(H3_PORT=str(port), H3_MASTER_PORT=str(master))
        if result["allowlist"] is not None:
            with Path(env["H3_QUANT_ALLOWLIST"]).open("x") as stream:
                json.dump(result["allowlist"], stream)
        public = {key: value for key, value in result.items() if key != "runtime"}
        output.with_suffix(".launch.json").write_text(
            json.dumps(public, indent=2) + "\n"
        )
        output.with_suffix(".prelaunch-memory.json").write_text(
            json.dumps(state, indent=2) + "\n"
        )
        timeout = int(context.get("case_timeout_s", 3600))
        if not 1 <= timeout <= 14400:
            raise ValueError("Case timeout must be 1..14400 seconds")
        timed_out = False
        with output.with_suffix(".runner.log").open("x") as log:
            process = subprocess.Popen(
                result["argv"],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            cleanup_complete = [False]

            def emergency_cleanup():
                if not cleanup_complete[0]:
                    stop_launcher(process)
                    cleanup_owned_server(output)

            stack.callback(emergency_cleanup)
            try:
                code = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                stop_launcher(process)
                code = 124
            except BaseException:
                stop_launcher(process)
                cleanup_owned_server(output)
                raise
        healthy = cleanup_owned_server(output)
        cleanup_complete[0] = True
        if healthy:
            try:
                device_state(env)
            except (subprocess.SubprocessError, ValueError, OSError):
                healthy = False
        row = dict(
            case_id=result["case"],
            contract=result["contract"],
            status="failed",
            quality_status="pending",
            performance_candidate=False,
            diagnostic=result["memory_probe"] or env.get("H3_QUANT_CASE") == "Q0",
            output=str(output),
            exit_code=code,
            timed_out=timed_out,
            recovery_healthy=healthy,
        )
        if code == 0 and healthy:
            import night_a3_results

            try:
                row = night_a3_results.finalize(result, output, state)
            except (
                ValueError,
                KeyError,
                TypeError,
                OSError,
                subprocess.SubprocessError,
            ) as error:
                row["reason"] = str(error)
                code = 2
        output.with_suffix(".status.json").write_text(json.dumps(row, indent=2) + "\n")
        append_ledger(context["ledger"], row)
        return 97 if not healthy else code