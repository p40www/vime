"""Emit a simulated training log to stdout (and to disk).

The lines are printed one by one so they show up in the Buildkite job log the
way a real training run streams them. The same text is written to
``$PERF_OUT_DIR/console/<case>_console.log`` for the judge step to parse.

Environment:
    DEMO_CASE=qwen3_4B      case profile
    DEMO_MODE=PASS|FAIL     FAIL simulates a +20% slowdown
    DEMO_STEPS=100          number of steps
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

baseline_log = out_dir / f"{case}_baseline.log"
console_log = out_dir / f"{case}_console.log"
ps._write_log(baseline_metrics, baseline_log)
ps._write_log(run_metrics, console_log)

print(f"[emit] case={case} mode={mode} steps={steps}", flush=True)
print(f"[emit] baseline log: {baseline_log}", flush=True)
print(f"[emit] streaming console log: {console_log}", flush=True)

count = 0
with open(console_log, encoding="utf-8", errors="ignore") as f:
    for line in f:
        sys.stdout.write(line)
        sys.stdout.flush()
        count += 1

print(f"[emit] printed {count} log lines", flush=True)
