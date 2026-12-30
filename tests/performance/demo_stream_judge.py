"""Demo: run the trainer, capture its stdout like CI does, then judge it.

The trainer prints the simulated training log; this step captures that stdout
into ``console/<case>_console.log`` (the same way Buildkite records a job log),
and the analyser is a separate process that reads only that captured file.

Environment:
    DEMO_CASE=qwen3_4B
    DEMO_MODE=PASS|FAIL
    DEMO_STEPS=100
    PERF_OUT_DIR=perf_output
"""

import os
import subprocess
import sys
from pathlib import Path

import perf_sim as ps

case = os.environ.get("DEMO_CASE", "qwen3_4B")
out_dir = Path(os.environ.get("PERF_OUT_DIR", ps.REPO_ROOT / "perf_output")) / "console"
out_dir.mkdir(parents=True, exist_ok=True)
console_log = out_dir / f"{case}_console.log"

here = Path(__file__).resolve().parent
env = dict(os.environ)

print(f"[demo] running trainer, capturing stdout -> {console_log}", flush=True)
trainer = [sys.executable, str(here / "demo_train.py")]
with open(console_log, "w", encoding="utf-8", buffering=1) as captured:
    proc = subprocess.Popen(
        trainer,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        cwd=str(ps.REPO_ROOT),
    )
    for line in proc.stdout:
        sys.stdout.write(line)  # keep the job log complete
        sys.stdout.flush()
        captured.write(line)  # this is the "downloaded" log
    returncode = proc.wait()
if returncode != 0:
    raise SystemExit(returncode)

print("[demo] trainer finished; analyzing the captured log", flush=True)
analyzer = [sys.executable, str(here / "demo_analyze.py"), str(console_log)]
raise SystemExit(subprocess.call(analyzer, env=env, cwd=str(ps.REPO_ROOT)))
