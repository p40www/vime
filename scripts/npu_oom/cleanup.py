"""Retire only this checkout's previous single-node 35B run containers."""

import json
import re
import socket
import subprocess
import sys
import time
from pathlib import Path


def run_directory(info, repo, home):
    name = info["Name"].lstrip("/")
    if info["Config"]["Cmd"] != ["bash", "scripts/npu_oom/train.sh", "run"]:
        return None
    if info["HostConfig"]["PidMode"] not in ("", "private"):
        return None
    binds = {m["Destination"]: Path(m["Source"]) for m in info["Mounts"] if m["Type"] == "bind"}
    ray = binds.get("/tmp/ray")
    if binds.get("/root/vime") != repo or not ray or ray.name != "ray":
        return None
    out = ray.parent
    if out.parent != home / "logs" or not re.fullmatch(r"35b_ep_[0-9a-f]{8}_run_[a-zA-Z0-9]{8}", out.name):
        return None
    if name not in ("vime-35b-ep-oom", "vime-" + out.name):
        return None
    return out


def candidates():
    return subprocess.check_output(["docker", "ps", "--all", "--no-trunc", "--filter", "name=vime-35b", "--quiet"], text=True).split()


def inspect_container(cid):
    return json.loads(subprocess.check_output(["docker", "inspect", cid]))[0]


def snapshot(cid, info, out, phase):
    # Preserve state without exporting the container's environment or secrets.
    record = {key: info[key] for key in ("Id", "Name", "Image", "State")}
    (out / f"docker-{phase}.json").write_text(json.dumps(record, indent=2))
    with (out / f"docker-{phase}.log").open("wb") as log:
        subprocess.run(["docker", "logs", "--timestamps", cid], stdout=log, stderr=subprocess.STDOUT, check=True)


def retire(repo, home):
    stopped = []
    for cid in candidates():
        try:
            info = inspect_container(cid)
            out = run_directory(info, repo, home)
            if out is None:
                if info["Name"].lstrip("/") == "vime-35b-ep-oom":
                    raise SystemExit("Container name belongs to a different checkout or job. Left untouched.")
                continue
            print("Archiving", info["Name"], "to", out, flush=True)
            if info["State"]["Running"]:
                snapshot(cid, info, out, "before-stop")
                print("Stopping Ray in", info["Name"], flush=True)
                try:
                    subprocess.run(["docker", "exec", cid, "ray", "stop", "--force"], timeout=25, check=False)
                except subprocess.TimeoutExpired:
                    print("Ray stop timed out, stopping the container.", flush=True)
                # Older launches used --rm and may have vanished during ray stop.
                if cid not in candidates():
                    continue
                if inspect_container(cid)["State"]["Running"]:
                    subprocess.run(["docker", "stop", "--time", "15", cid], check=True, timeout=45)
                info = inspect_container(cid)
            snapshot(cid, info, out, "exit")
            stopped.append(cid)
        except subprocess.CalledProcessError:
            if cid in candidates():
                raise
    wait_idle()
    for cid in stopped:
        subprocess.run(["docker", "rm", cid], check=True)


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
