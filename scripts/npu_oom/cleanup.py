"""Retire only this checkout's previous single-node 35B run containers."""

import json
import re
import socket
import subprocess
import sys
import time
from pathlib import Path


def owned(info, repo, home):
    name = info["Name"].lstrip("/")
    if not re.fullmatch(r"vime-35b_ep_[0-9a-f]{8}_run_[a-zA-Z0-9]{8}", name):
        return False
    if info["Config"]["Cmd"] != ["bash", "scripts/npu_oom/train.sh", "run"]:
        return False
    if info["HostConfig"]["PidMode"] not in ("", "private"):
        return False
    binds = {m["Destination"]: Path(m["Source"]) for m in info["Mounts"] if m["Type"] == "bind"}
    expected = home / "logs" / name[len("vime-") :]
    return binds.get("/root/vime") == repo and binds.get("/tmp/ray") == expected / "ray"


def active():
    return subprocess.check_output(
        ["docker", "ps", "--no-trunc", "--filter", "name=vime-35b_ep_", "--quiet"], text=True
    ).split()


def retire(repo, home):
    for cid in active():
        try:
            info = json.loads(subprocess.check_output(["docker", "inspect", cid]))[0]
            if not owned(info, repo, home):
                continue
            print("Stopping local Ray processes inside", info["Name"], flush=True)
            try:
                subprocess.run(["docker", "exec", cid, "ray", "stop", "--force"], timeout=25, check=False)
            except subprocess.TimeoutExpired:
                print("Ray stop timed out, stopping the container.", flush=True)
            # Stopping PID 1 also terminates remaining Python/vLLM children in
            # the private PID namespace. Ray exit may already have removed it.
            if cid in active():
                subprocess.run(["docker", "stop", "--time", "15", cid], check=True, timeout=45)
        except subprocess.CalledProcessError:
            if cid in active():
                raise


def busy_devices(report):
    return [line for line in report.splitlines() if re.match(r"^\s*\|\s*[0-7]\s+\d+\s*\|\s*\d+\s*\|", line)]


def wait_idle():
    for attempt in range(31):
        ports = []
        for port in (6379, 8265):
            with socket.socket() as sock:
                sock.settimeout(1)
                if sock.connect_ex(("127.0.0.1", port)) == 0:
                    ports.append(port)
        report = subprocess.check_output(["npu-smi", "info"], text=True, timeout=12)
        if "process id" not in report.lower():
            raise SystemExit("Cannot verify NPU process table. Check npu-smi info.")
        busy = busy_devices(report)
        if not busy and not ports:
            print("Ray ports and NPU process table are clear.")
            return
        if attempt < 30:
            time.sleep(2)
    print("Busy ports:", ports, *busy, sep="\n")
    raise SystemExit("Resources still in use. Unrelated processes were left running.")


if __name__ == "__main__":
    retire(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
    wait_idle()
