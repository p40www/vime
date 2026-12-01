"""Print a simulated training log to stdout.

Nothing is written to the console file here: the orchestrator captures stdout
the way Buildkite captures the job log, and the analyser reads that capture.

Environment:
    DEMO_CASE=qwen3_4B
    DEMO_MODE=PASS|FAIL
    DEMO_STEPS=100
    PERF_OUT_DIR=perf_output
"""

import os
import sys
from pathlib import Path

import perf_sim as ps

case = os.environ.get("DEMO_CASE", "qwen3_4B")
mode = os.environ.get("DEMO_MODE", "PASS").upper()
steps = int(os.environ.get("DEMO_STEPS", "100"))
out_dir = Path(os.environ.get("PERF_OUT_DIR", ps.REPO_ROOT / "perf_output")) / "console"
out_dir.mkdir(parents=True, exist_ok=True)

scale = 1.20 if mode == "FAIL" else 1.00
baseline_metrics = ps._generate(case, seed=1, steps=steps, scale=1.00)
run_metrics = ps._generate(case, seed=7, steps=steps, scale=scale)
ps._write_log(baseline_metrics, out_dir / f"{case}_baseline.log")

print(f"[train] case={case} mode={mode} steps={steps}", flush=True)
count = 0
for line in ps._iter_log_lines(run_metrics):
    sys.stdout.write(line)
    sys.stdout.flush()
    count += 1
print(f"[train] finished, {count} log lines", flush=True)
